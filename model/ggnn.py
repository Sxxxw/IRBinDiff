import torch
import torch.nn as nn
from omegaconf import OmegaConf, DictConfig
from src.datautil import plugin
from dgl.nn.pytorch import GatedGraphConv, GlobalAttentionPooling
import torch.distributed as dist
import torch.nn.functional as F
import logging, os, sys

logging.basicConfig(
	format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
	datefmt="%Y-%m-%d %H:%M:%S",
	level=os.environ.get("LOGLEVEL", "INFO").upper(),
	stream=sys.stdout,
)
logger = logging.getLogger("model,ggnn")


def _copy_weights(m1, m2):
	for p1, p2 in zip(m1.parameters(), m2.parameters()):
		p2.data[:] = p1.data[:]


def _set_nograd(m):
	m.requires_grad_(False)


@plugin.register_plugin("model", "GGNN")
class GGNN(torch.nn.Module):
	def __init__(self, cfg: DictConfig):
		super(GGNN, self).__init__()
		self.ndata_dim = cfg.gnn.ndata_dim
		self.in_dim = cfg.gnn.in_dim
		self.out_dim = cfg.gnn.out_dim
		self.num_encoder_layer = cfg.gnn.num_encoder_layer
		assert self.in_dim == self.out_dim
		self.encoder = nn.ModuleList([])
		self.encoder.extend(
			[
				GatedGraphConv(
					in_feats=self.in_dim,
					out_feats=self.in_dim,
					n_steps=cfg.gnn.ggnn.n_steps,
					n_etypes=1
				)
				for _ in range(self.num_encoder_layer)
			]
		)
		pooling_gate_nn = nn.Linear(self.ndata_dim + self.out_dim, 1)
		self.pooling = GlobalAttentionPooling(pooling_gate_nn)
		self.output_layer = nn.Linear(self.ndata_dim + self.out_dim, self.out_dim)

	@classmethod
	def build(cls, cfg):
		return cls(cfg)

	def forward(self, graph):
		node_feats = graph.ndata.pop("x").float()
		node_num = graph.number_of_nodes()
		zero_pad = torch.zeros([node_num, self.out_dim - self.ndata_dim], dtype=torch.float, device=node_feats.device)
		h1 = torch.cat([node_feats, zero_pad], -1)
		for (ix, layer) in enumerate(self.encoder):
			if ix == 0:
				out = F.relu(layer(graph, h1, etypes= None))
			else:
				out = F.relu(layer(graph, out, etypes=None))
		out = torch.cat([out, node_feats], -1)
		out = F.relu(self.pooling(graph, out))
		out = F.sigmoid(self.output_layer(out))
		return out


@plugin.register_plugin("arch", "MoCo_GGNN")
class MoCo_GGNN(nn.Module):
	def __init__(self, cfg):
		super(MoCo_GGNN, self).__init__()
		self.encoder = GGNN(cfg)
		self.encoder_momentum = GGNN(cfg)
		_copy_weights(self.encoder, self.encoder_momentum)
		self.encoder_momentum.apply(_set_nograd)
		self.moco_head = MoCoHead(cfg, self.encoder, self.encoder_momentum)

	def get_moco_queue(self):
		return self.moco_head.queue

	def remove_momentum_encoder(self):
		self.moco_head = nn.Identity()
		self.encoder_momentum = nn.Identity()

	def update(self):
		self.moco_head.update()

	@classmethod
	def build(cls, cfg):
		return cls(cfg)

	def forward(self, q , k, moco_head=True, moco_head_only_proj=False, **unused):
		x = self.encoder(q)
		if moco_head and not moco_head_only_proj:
			x_m = self.encoder_momentum(k)
			logit, label = self.moco_head(x, x_m)
			return logit, label
		elif moco_head and moco_head_only_proj:
			x_m = None
			q = self.moco_head(x, x_m, moco_head_only_proj)
			return q, None
		else:
			return x, None


class MoCoHead(nn.Module):
	def __init__(self, cfg, encoder, encoder_momentum):
		super(MoCoHead, self).__init__()
		self.encoder_embed_dim = cfg.gnn.out_dim
		self.projection_dim = cfg.moco.projection_dim
		self.momentum = cfg.moco.momentum
		self.temperature = cfg.moco.temperature
		self.update_freq = cfg.moco.update_freq
		self.current_update = 0
		self.queue_length = cfg.moco.queue_length
		self.batch_size = cfg.batch_size
		self.total_batch_size = self.batch_size * self.update_freq
		self.activation_fn = F.relu
		self.projection_head_layer1 = nn.Linear(self.encoder_embed_dim, self.encoder_embed_dim)
		self.projection_head_layer2 = nn.Linear(self.encoder_embed_dim, self.projection_dim)
		self.projection_head_layer1_m = nn.Linear(self.encoder_embed_dim, self.encoder_embed_dim)
		self.projection_head_layer2_m = nn.Linear(self.encoder_embed_dim, self.projection_dim)
		self.projection_head_layer1_m.apply(_set_nograd)
		self.projection_head_layer2_m.apply(_set_nograd)
		_copy_weights(self.projection_head_layer1, self.projection_head_layer1_m)
		_copy_weights(self.projection_head_layer2, self.projection_head_layer2_m)
		self.encoders = (encoder, encoder_momentum)  # not submodules
		self.register_buffer('queue', F.normalize(torch.rand((self.queue_length, self.projection_dim))))
		self.register_buffer('queue_ptr', torch.zeros(1, dtype=torch.long))
		self.batch_embedding = torch.cuda.FloatTensor(self.update_freq, self.batch_size,
													  self.projection_dim).fill_(0)
		self.batch_has_data = torch.cuda.LongTensor(self.update_freq, self.batch_size).fill_(0)

	def update(self):
		total_batch_size = self.batch_has_data.sum().item()
		start = self.queue_ptr[0]
		end = (start + total_batch_size) % self.queue_length
		new_embedding = self.batch_embedding[self.batch_has_data.bool()]
		if end > start:
			self.queue[start:end] = new_embedding
		else:
			self.queue[start:] = new_embedding[:self.queue_length - start]
			self.queue[:total_batch_size - (self.queue_length - start)] = new_embedding[self.queue_length - start:]
		self.queue_ptr[0] = end
		self.batch_embedding[:] = 0
		self.batch_has_data[:] = 0

		def update_param(m1, m2):
			for p1, p2 in zip(m1.parameters(), m2.parameters()):
				p2.data.copy_(self.momentum * p2.data + (1.0 - self.momentum) * p1.data)

		encoder, encoder_momentum = self.encoders
		update_param(encoder, encoder_momentum)
		update_param(self.projection_head_layer1, self.projection_head_layer1_m)
		update_param(self.projection_head_layer2, self.projection_head_layer2_m)

	def forward(self, x, x_m, moco_head_only_proj=False):
		q = self.projection_head_layer1(x)
		q = self.activation_fn(q)
		q = self.projection_head_layer2(q)
		if moco_head_only_proj:
			return q
		k = self.projection_head_layer1_m(x_m)
		k = self.activation_fn(k)
		k = self.projection_head_layer2_m(k)
		self.batch_embedding[self.current_update, :k.size(0), :] = k
		self.batch_has_data[self.current_update, :k.size(0)] = 1
		q_float = q.float()
		logits_pos = F.cosine_similarity(q_float, k.float())
		new_shape = (q.shape[0], self.queue.shape[0], self.projection_dim)
		queue = self.queue.unsqueeze(0).expand(new_shape)
		q_float = q_float.unsqueeze(1).expand(new_shape)
		logits_neg = F.cosine_similarity(q_float, queue.float(), 2)
		logits = torch.cat((logits_pos.unsqueeze(1), logits_neg), 1) / self.temperature
		self.current_update = (self.current_update + 1) % self.update_freq
		labels = torch.zeros(x.shape[0], dtype=torch.long,device=logits.device)
		return logits, labels


if __name__ == '__main__':
	cfg = OmegaConf.load("../../conf/example.yml")
	model = plugin.get_plugin("arch", "MoCo_GGNN")
	gnn = model(cfg)
	import dgl

	g = dgl.graph(([0, 1, 2, 3, 2, 5], [1, 2, 3, 4, 0, 3]))
	k = dgl.graph(([0, 1, 2, 3, 2, 5], [1, 2, 3, 4, 0, 0]))
	g.ndata["x"] = torch.rand(g.number_of_nodes(), cfg.gnn.ndata_dim)
	k.ndata["x"] = torch.rand(k.number_of_nodes(), cfg.gnn.ndata_dim)
	x, y = gnn(g, k, moco_head=True, moco_head_only_proj=False)
	gnn.update()
	logger.info(y)
	gnn.update()
