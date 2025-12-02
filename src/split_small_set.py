import torch.multiprocessing
import logging
import os
import sys
import wandb
from omegaconf import DictConfig, OmegaConf
import jsonlines
from tqdm import tqdm
from typing import Dict
from datautil.datautil import read_train_csv
import numpy as np
torch.multiprocessing.set_sharing_strategy('file_system')
import json
import csv
from typing import Set

'''
USAGE: cd src &&  python split_small_set.py train_node_feat_path=<original_json_path> 
json_path=<new_json_path> csv_path=<new_csv_path>
'''

logging.basicConfig(
	format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
	datefmt="%Y-%m-%d %H:%M:%S",
	level=os.environ.get("LOGLEVEL", "DEBUG").upper(),
	stream=sys.stdout,
)

logger = logging.getLogger("debug")


def read_all_function(json_path, set):
	data = []
	with open(json_path, "r") as f:
		for item in tqdm(jsonlines.Reader(f).iter()):
			if item["fid"] in set:
				data.append(item)
				set.remove(item["fid"])
				if not bool(set):
					break
			else:
				continue
		logger.info(f"load {json_path} finished, {len(data)} loaded")
	return data


if __name__ == "__main__":
	cli_conf = OmegaConf.from_cli()
	if not OmegaConf.is_none(cli_conf, "omega_file"):
		yaml_cfg = OmegaConf.load(cli_conf.omega_file)
	else:
		yaml_cfg = OmegaConf.load("../conf/example.yml")
	cfg = OmegaConf.merge(yaml_cfg, cli_conf)
	train_group, valiad_group = read_train_csv(cfg)
	fids = set()
	for ix, group in enumerate(train_group):
		if ix == 10000:
			break
		else:
			fids.update(list(map(int, group))[1:])
	datas = read_all_function(cfg.train_node_feat_path, fids)
	if os.path.exists(cfg.json_path):
		os.remove(cfg.json_path)
	if os.path.exists(cfg.new_csv_path):
		os.remove(cfg.new_csv_path)
	with jsonlines.open(cfg.json_path, 'w') as writer:
		writer.write_all(datas)
	with open(cfg.new_csv_path, "w+") as f:
		csv_writer = csv.writer(f, delimiter=',')
		csv_writer.writerows(train_group[0:10000])



