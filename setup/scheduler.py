from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    LRScheduler,
    MultiStepLR,
    ConstantLR,
    CosineAnnealingLR,
)


def configure_scheduler(
    config_file,
    dataset_name: str,
    optimizer: Optimizer,
    use_scheduler: bool,
    num_steps: int,
) -> LRScheduler:

    if use_scheduler:

        dataset_cfg = config_file["datasets"][dataset_name]
        sche_name = dataset_cfg["scheduler"]

        if sche_name == "MultiStepLR":
            return MultiStepLR(optimizer, [2000, 10000], 0.1)
        elif sche_name == "CosineAnnealingLR":
            return CosineAnnealingLR(optimizer, num_steps, 0.1)

    else:
        return dummy_scheduler(optimizer)


def dummy_scheduler(optimizer) -> LRScheduler:
    """A dummy scheduler that doesn't change lr because of factor=1.0"""
    return ConstantLR(
        optimizer,
        factor=1.0,
        total_iters=65535,  # dummy max
    )
