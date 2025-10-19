import itertools

import torch
from torch import distributed
from pytorch_lightning.callbacks import Callback
from lightning.pytorch.callbacks import ModelSummary

# import numpy as np

# import umap
# import matplotlib.pyplot as plt
# from matplotlib.lines import Line2D


def configure_callbacks():
    """callback factory

    Returns:
        List[pl.callbacks]: callbacks
    """

    callbacks = [ModelSummary(max_depth=4)]

    return callbacks


class ValidationProcessingCallback(Callback):

    def on_validation_epoch_start(self, trainer, pl_module):
        pl_module.val_features_dict = {}

    def on_validation_epoch_end(self, trainer, pl_module):
        """エポック終了時に特徴量を集約し、メインプロセスで HSIC を計算"""
        if len(pl_module.val_features_dict) > 1:
            local_features_dict = pl_module.val_features_dict

            # 各プロセスの特徴量を CPU 上に統合するためのリスト
            all_features_list = [None for _ in range(distributed.get_world_size())]
            distributed.all_gather_object(all_features_list, local_features_dict)

            # メインプロセスで統合処理（CPU上で処理）
            if trainer.global_rank == 0:
                merged_features_dict = {}

                # 各プロセスのデータを統合（すべてCPU上）
                for feature_dict in all_features_list:
                    for key, feature_list in feature_dict.items():
                        if key not in merged_features_dict:
                            merged_features_dict[key] = []
                        merged_features_dict[key].extend(feature_list)

                # `torch.stack` してテンソル化（CPU上で実行）
                for key in merged_features_dict:
                    merged_features_dict[key] = torch.stack(
                        merged_features_dict[key], dim=0
                    ).cpu()  # GPU に載せない

                # 各特徴量間の HSIC を計算（CPU上で処理）
                for (key1, value1), (key2, value2) in itertools.combinations(
                    merged_features_dict.items(), 2
                ):
                    hsic = pl_module.compute_hsic(value1, value2)  # GPUに載せずに計算

                    # メインプロセスでのみログを記録
                    pl_module.log(
                        f"val_HSIC_{key1}-{key2}",
                        hsic.item(),
                        prog_bar=False,
                        on_step=False,
                        on_epoch=True,
                        rank_zero_only=True,  # メインプロセスのみ
                        sync_dist=False,  # すでに統合しているので同期不要
                        add_dataloader_idx=False,
                    )
