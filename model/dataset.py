# import torch
# from torch.utils.data import Dataset, IterableDataset
# import dgl
# from torch.utils.data.dataset import T_co
#
# from src.datautil.datautil import read_train_csv, read_all_function
# import logging
# import os
# import sys
# from itertools import cycle, islice
# import math
# import torch.multiprocessing
#
# torch.multiprocessing.set_sharing_strategy('file_system')
#
# logging.basicConfig(
# 	format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
# 	datefmt="%Y-%m-%d %H:%M:%S",
# 	level=os.environ.get("LOGLEVEL", "DEBUG").upper(),
# 	stream=sys.stdout,
# )
#
# logger = logging.getLogger("dataset")
#
#
# class GraphDataset(IterableDataset):
# 	def __getitem__(self, index) -> T_co:
# 		pass
#
# 	def __init__(self, cfg, is_train, groups, datas):
# 		super(GraphDataset, self).__init__()
# 		# self.datas = datas
# 		self.groups = groups
# 		self.pos = 0
# 		self.k = 1
# 		self.line = 0
# 		self.len_group = len(groups)
# 		logger.debug(self.len_group)
# 		self.group_id = groups[self.line][0]
# 		self.len_line = len(groups[self.line]) - 1
# 		self.update = False
# 		self.start = 0
# 		self.end = self.__get_end__()
#
# 	def __get_end__(self):
# 		length = 0
# 		for group in self.groups:
# 			group_len = len(group)
# 			if group_len <= 1:
# 				raise ValueError("Group {} Error".format(group[0]))
# 			length += (len(group) - 1) * (len(group) - 2) / 2
# 		return int(length - 1)
#
# 	def __iter__(self):
# 		return self
#
# 	def __next__(self):
# 		if self.k == self.len_line:
# 			if self.pos == self.len_line - 2:
# 				if self.line == self.len_group - 1:
# 					logger.info("dataset iterator finished")
# 					raise StopIteration
# 				else:
# 					self.update = True
# 					self.line += 1
# 					self.group_id = self.groups[self.line][0]
# 					self.len_line = len(self.groups[self.line]) - 1
# 					self.pos = 0
# 					self.k = 1
# 			else:
# 				self.pos += 1
# 				self.k = self.pos + 1
# 		# pos_instance = self.datas[self.groups[self.line][self.pos + 1]]["cfg"]
# 		# k_instance = self.datas[self.groups[self.line][self.k + 1]]["cfg"]
# 		self.k += 1
# 		if self.update:
# 			self.update = False
# 			return self.pos, self.k, True
# 		else:
# 			return self.pos, self.k, self.update
#
#
# def get_dataset(cfg):
# 	# datas = read_all_function(cfg.dataset.train_json_path)
# 	datas = None
# 	if cfg.dataset.is_split:
# 		train_groups, valid_groups = read_train_csv(cfg.dataset.train_csv_path, cfg)
# 		train_dataset = GraphDataset(cfg, is_train=True, groups=train_groups, datas=datas)
# 		valid_dataset = GraphDataset(cfg, is_train=False, groups=valid_groups, datas=datas)
# 	else:
# 		train_groups, valid_groups = read_train_csv(cfg.dataset.train_csv_path, cfg)
# 		train_dataset = GraphDataset(cfg, is_train=True, groups=train_groups, datas=datas)
# 		valid_dataset = None
# 	return train_dataset, valid_dataset
#
#
# def worker_init_fn(worker_id):
# 	worker_info = torch.utils.data.get_worker_info()
# 	dataset = worker_info.dataset  # the dataset copy in this worker process
# 	overall_start = dataset.start
# 	overall_end = dataset.end
# 	per_worker = int(math.ceil((overall_end - overall_start) / float(worker_info.num_workers)))
# 	worker_id = worker_info.id
# 	dataset.start = overall_start + worker_id * per_worker
# 	dataset.end = min(dataset.start + per_worker, overall_end)
#
#
# class GraphDataloader(dgl.dataloading.GraphDataLoader
# 					  ):
#
# 	def __init__(self, *args, **kwargs):
# 		super(GraphDataloader, self).__init__(worker_init_fn=worker_init_fn, *args, **kwargs)
#
#
# if __name__ == '__main__':
# 	from omegaconf import OmegaConf
#
# 	cfg = OmegaConf.load("../../conf/example.yml")
# 	train_dataset, valid_dataset = get_dataset(cfg)
# 	for i, (pos, k, update) in enumerate(valid_dataset):
# 		pass
# 	print(i)
#
# 	dataloader = GraphDataloader(dataset=train_dataset, batch_size=cfg.common.batch_size,
# 								 shuffle=False, num_workers=cfg.common.num_works)
