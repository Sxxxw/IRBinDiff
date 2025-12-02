import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
import torch.multiprocessing
import logging
from omegaconf import DictConfig, OmegaConf
import csv
from datautil.plugin import get_plugin
import numpy as np
import torch.linalg as LA
from model import ggnn
from model import loss
from tqdm import tqdm
import torch.nn.functional as F
from datautil.datautil import read_all_function, read_train_csv, build_CFG
from datetime import datetime
import dgl

torch.multiprocessing.set_sharing_strategy('file_system')
import jsonlines

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=os.environ.get("LOGLEVEL", "DEBUG").upper(),
    stream=sys.stdout,
)

logger = logging.getLogger("train")
logger.setLevel(logging.DEBUG)

test_file_list = [
    "../dataset/test/test_question/balanced_XA.csv",
    "../dataset/test/test_question/balanced_XO.csv",
    "../dataset/test/test_question/balanced_XC.csv",
    "../dataset/test/test_question/balanced_XA_XO.csv",
    "../dataset/test/test_question/balanced_XC_XO.csv",
    "../dataset/test/test_question/balanced_XC_XA.csv",
    "../dataset/test/test_question/balanced_XC_XA_XO.csv",
    "../dataset/test/test_question/unbalanced_XA.csv",
    "../dataset/test/test_question/unbalanced_XO.csv",
    "../dataset/test/test_question/unbalanced_XC.csv",
    "../dataset/test/test_question/unbalanced_XA_XO.csv",
    "../dataset/test/test_question/unbalanced_XC_XO.csv",
    "../dataset/test/test_question/unbalanced_XC_XA.csv",
    "../dataset/test/test_question/unbalanced_XC_XA_XO.csv",
]


def write_csv(csv_path, sub_text, len):
    with open(csv_path, 'w+', newline='') as csvfile:
        writer = csv.writer(csvfile, delimiter=',')
        #writer.writerow(headerList)
        for line in sub_text:
            sub_line_str = [str(line[0])]
            for i in range(1, len):
                fid = line[i][0]
                score = line[i][1]
                sim_str = "{}:{:.2f}".format(fid, score)
                sub_line_str.append(sim_str)
            writer.writerow(sub_line_str)


def read_test_csv(csv_path):
    groups = []
    with open(csv_path, "r") as csv_file:
        reader = csv.reader(csv_file, delimiter=',')
        for row in reader:
            groups.append(list(map(int, row)))
    return groups


def single_main(cfg):
    device = torch.device("cuda:{}".format(cfg.gpu_id))
    g_vec = []
    model = torch.load(cfg.model_path).to(device)
    model.eval()
    datas = read_all_function(cfg.dataset.test_json_path, cfg.gnn.has_node_feat, False, cfg.gnn.ndata_dim)
    for test_file in test_file_list:
        print("Test file:",test_file)
        test_group = read_test_csv(test_file)
        if "unbalanced" in test_file:
            test_group = test_group[:2000]
        else:
            test_group = test_group[:10000]
        sub_txt = []
        for ix, group in tqdm(enumerate(test_group)):
            sub_line = []
            with torch.no_grad():
                anchor, _ = model(datas[group[0]].to(device), None, moco_head=True, moco_head_only_proj=True)
                anchor = anchor.float() / LA.norm(anchor.float(), ord=2, dim=0)
            g_bank = list(datas[g] for g in group)[1:]
            with torch.no_grad():
                g_batch = dgl.batch(g_bank).to(device)
                batch, _ = model(g_batch, None, moco_head=True, moco_head_only_proj=True)
                batch = batch.float() / LA.norm(batch.float(), ord=2, dim=0)
            sim_scores = F.cosine_similarity(anchor, batch, dim=1)
            sim_weight, sim_indices = sim_scores.topk(k=len(g_bank), dim=-1)
            sim_weight, sim_indices = sim_weight.tolist(), sim_indices.tolist()
            sub_line.append(group[0])
            for i in range(len(g_bank)):
                score = sim_weight[i]
                fid = group[sim_indices[i] + 1]
                sub_line.append([fid, score])
            sub_txt.append(sub_line)
        
        output_name = test_file +".csv"
        logger.info("all test case finished, saved in {}".format(output_name))
        
        write_csv(output_name, sub_txt,len(g_bank)+1)


if __name__ == "__main__":
    cli_conf = OmegaConf.from_cli()
    if not OmegaConf.is_none(cli_conf, "omega_file"):
        yaml_cfg = OmegaConf.load(cli_conf.omega_file)
    else:
        yaml_cfg = OmegaConf.load("../conf/example.yml")
    cfg = OmegaConf.merge(yaml_cfg, cli_conf)

    cfg.model_path = r"./Record/checkpoint/2024-10-07__08:18:19/best_ckpt.pt"
    single_main(cfg)
