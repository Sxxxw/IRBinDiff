from torch.nn import CrossEntropyLoss
from src.datautil import plugin
import torch.nn.functional as F
from torch import nn
import logging, os, sys

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=os.environ.get("LOGLEVEL", "INFO").upper(),
    stream=sys.stdout,
)
logger = logging.getLogger("loss")


@plugin.register_plugin("loss", "InfoNCE")
class InfoNCE(nn.Module):
    def __init__(self):
        super(InfoNCE, self).__init__()
        self.loss = F.cross_entropy

    @staticmethod
    def criterion():
        return F.cross_entropy

    @classmethod
    def build(cls):
        return cls()
