import os
from pathlib import Path

import lightning.pytorch as pl
import torch
import yaml
from lightning.pytorch.plugins import TorchSyncBatchNorm


from args import ArgParse
from logger import configure_logger_pl
from callback import configure_callbacks
from dataset import TrainValDataModule
from model import TrainValLightningModel


def main():
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # for 145
    assert torch.cuda.is_available()

    args = ArgParse.get()
    config_path = Path(args.root).joinpath("cfg", "config.yaml")
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as config_stream:
        config_file = yaml.safe_load(config_stream)

    os.environ["TORCH_HOME"] = args.torch_home

    exp_name = args.exp_name

    loggers = configure_logger_pl(
        exp_name=exp_name,
        model_name=args.model_name,
        add_tag=args.add_tag,
        disable_logging=args.disable_comet,
        save_dir=args.comet_log_dir,
    )
    data_module = TrainValDataModule(
        command_line_args=args,
        config_file=config_file,
    )

    model_lightning = TrainValLightningModel(
        command_line_args=args,
        config_file=config_file,
        exp_name=exp_name,
        n_classes=data_module.n_classes,
    )

    strategy = pl.strategies.DDPStrategy(find_unused_parameters=True)

    callbacks = configure_callbacks()

    # https://lightning.ai/docs/pytorch/stable/common/trainer.html
    # https://lightning.ai/docs/pytorch/stable/common/trainer.html#trainer-flags
    trainer = pl.Trainer(
        devices=args.devices,
        accelerator="gpu",
        strategy=strategy,
        max_epochs=args.num_epochs,
        logger=loggers,
        log_every_n_steps=args.log_interval_steps,
        accumulate_grad_batches=args.grad_accum,
        num_sanity_val_steps=1,
        val_check_interval=args.val_interval_steps,
        # precision="16-mixed",  # for FP16 training, use with caution for nan/inf
        # fast_dev_run=True, # only for debug
        # fast_dev_run=5,  # only for debug
        # limit_train_batches=15,  # only for debug
        # limit_val_batches=15,  # only for debug
        callbacks=callbacks,
        plugins=[TorchSyncBatchNorm()],
        # profiler="simple",
    )

    if args.loop_mode == "train":
        trainer.fit(
            model=model_lightning,
            datamodule=data_module,
            ckpt_path=args.checkpoint_to_resume,
        )
    elif args.loop_mode == "val_only":
        trainer.validate(
            model=model_lightning,
            datamodule=data_module,
            ckpt_path=args.checkpoint_to_resume,
        )


if __name__ == "__main__":
    main()
