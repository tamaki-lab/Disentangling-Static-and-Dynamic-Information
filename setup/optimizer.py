from typing import Literal
from torch.optim.adam import Adam
from torch.optim.adamw import AdamW
from torch.optim.optimizer import Optimizer
from torch.optim.sgd import SGD

from model import BaseModel

SupportedOptimizers = Literal["SGD", "Adam", "AdamW"]


def configure_optimizer(
    config_file,
    model: BaseModel,
    dataset_name: str,
) -> Optimizer:

    dataset_cfg = config_file["datasets"][dataset_name]

    optimizer = dataset_cfg["optimizer"]
    if optimizer == "SGD":
        return SGD(
            model.parameters(),
            lr=float(dataset_cfg["lr"]),
            momentum=0.9,
            weight_decay=float(dataset_cfg["weight_decay"]),
        )

    elif optimizer == "Adam":
        return Adam(
            model.parameters(),
            lr=float(dataset_cfg["lr"]),
            weight_decay=float(dataset_cfg["weight_decay"]),
        )

    elif optimizer == "AdamW":
        return AdamW(
            model.parameters(),
            lr=float(dataset_cfg["lr"]),
            weight_decay=float(dataset_cfg["weight_decay"]),
        )

    else:
        raise ValueError("invalid optimizer_name")
