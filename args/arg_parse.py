import argparse


class CustomFormatter(
    argparse.ArgumentDefaultsHelpFormatter, argparse.MetavarTypeHelpFormatter
):
    """show default values of argparse.
    see
    https://stackoverflow.com/questions/18462610/argumentparser-epilog-and-description-formatting-in-conjunction-with-argumentdef
    for details.
    """


class ArgParse:

    @staticmethod
    def get() -> argparse.Namespace:
        """generate argparse object

        Returns:
            args (argparse.Namespace): object of command line arguments
        """
        parser = argparse.ArgumentParser(
            description="simple image/video classification",
            formatter_class=CustomFormatter,
        )

        parser.add_argument(
            "-r",
            "--root",
            type=str,
            default="./",
            help="root path of repository.",
        )

        # dataset
        parser.add_argument(
            "-d",
            "--dataset_name",
            type=str,
            choices=[
                "Temporal32",
                "Temporal32_hat",
                "UCF101",
                "UCF101_hat",
            ],
            default="Temporal32",
            help="set dataset.",
        )

        # model
        parser.add_argument(
            "--torch_home",
            type=str,
            default="./pretrained_models",
            help="TORCH_HOME environment variable "
            "where pre-trained model weights are stored.",
        )
        parser.add_argument(
            "-m",
            "--model_name",
            type=str,
            default="TimeSformer",
            choices=[
                "TimeSformer",
                "AdvDiffArch",
                "AdvDiffInput",
                "AdvDiffArchBgLoss",
                "AdvDiffInputBgLoss",
            ],
            help="name of the model",
        )

        # video
        parser.add_argument(
            "-shuffle",
            "--shuffle_buffer_size",
            type=int,
            default=100,
            help="shuffle buffer size.",
        )

        # training
        parser.add_argument(
            "-bs",
            "--batch_size",
            type=int,
            default=4,
            help="set batch size",
        )
        parser.add_argument(
            "-w",
            "--num_workers",
            type=int,
            default=2,
            help="number of workers.",
        )
        parser.add_argument(
            "-e", "--num_epochs", type=int, default=25, help="number of epochs."
        )

        parser.add_argument(
            "-vis",
            "--val_interval_steps",
            type=int,
            default=None,
            help="validation interval in steps.",
        )
        parser.add_argument(
            "-li",
            "--log_interval_steps",
            type=int,
            default=1,
            help="logging interval in steps.",
        )

        parser.add_argument(
            "-lm",
            "--loop_mode",
            type=str,
            default="train",
            choices=["train", "val_only"],
            help="set loop mode training or validation only",
        )

        parser.add_argument(
            "--load_ckpt_path",
            type=str,
            default=None,
            help="ロードする.ckptのパス",
        )

        # optimizer

        parser.add_argument(
            "--grad_accum",
            type=int,
            default=1,
            help="steps to accumlate gradients.",
        )
        parser.add_argument(
            "--use_scheduler",
            dest="use_scheduler",
            action="store_true",
            help="use scheduler (not default)",
        )
        parser.add_argument(
            "--no_scheduler",
            dest="use_scheduler",
            action="store_false",
            help="do not use scheduler (default)",
        )
        parser.set_defaults(use_scheduler=False)

        # multi-GPU strategy
        parser.add_argument(
            "--devices",
            "--gpu_ids",
            type=str,
            default="-1",
            help="GPU ID used for ddp strategy (only for lightning)."
            '"--devices=[0,1]" for 0 and 1, "--devices=-1" for all gpus (default).',
            # https://lightning.ai/docs/pytorch/stable/accelerators/gpu_basic.html#choosing-gpu-devices
        )

        # log dirs
        parser.add_argument(
            "--comet_log_dir",
            type=str,
            default="./comet_logs/",
            help="dir to comet log files.",
        )
        parser.add_argument(
            "--tf_log_dir",
            type=str,
            default="./tf_logs/",
            help="dir to TensorBoard log files.",
        )

        # comet logging
        parser.add_argument(
            "--exp_name",
            type=str,
            default="tmp_exp",
            help="set comet experiment name.",
        )
        parser.add_argument(
            "--add_tag",
            type=str,
            default="tmp",
            help="add tag to comet experiment",
        )

        # checkpoint files
        parser.add_argument(
            "--save_checkpoint_dir",
            type=str,
            default="./log",
            help="dir to save checkpoint files.",
        )
        parser.add_argument(
            "--checkpoint_to_resume",
            type=str,
            default=None,
            help="path to the checkpoint file to resume from.",
        )

        # disabling comet for debugging
        parser.add_argument(
            "--disable_comet",
            "--no_comet",
            dest="disable_comet",
            action="store_true",
            help="do not use comet.ml (default: use comet)",
        )
        parser.set_defaults(disable_comet=False)

        args = parser.parse_args()

        print(args)

        return args
