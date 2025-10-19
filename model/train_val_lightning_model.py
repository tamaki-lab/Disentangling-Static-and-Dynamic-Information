import argparse
import os

import lightning.pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint

import torch
from torch.nn import CrossEntropyLoss

from utils import compute_topk_accuracy, compute_hsic
from model import configure_model, ModelConfig
from setup import configure_optimizer, configure_scheduler
from callback import ValidationProcessingCallback

from dataset.wds_folder.actionswap_type import ActionSwapType


class TrainValLightningModel(pl.LightningModule):
    """A simple lightning module

    see
    https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#methods
    https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#properties
    https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#hooks

    https://lightning.ai/docs/pytorch/stable/starter/style_guide.html#method-order
    """

    def __init__(
        self,
        command_line_args: argparse.Namespace,
        config_file,
        exp_name: str,
        n_classes: int,
    ):
        super().__init__()
        self.args = command_line_args
        self.config_file = config_file
        self.exp_name = exp_name
        try:
            self.dataset_cfg = self.config_file["datasets"][self.args.dataset_name]
        except KeyError as exc:
            raise KeyError(
                f"Dataset configuration for {self.args.dataset_name} not found."
            ) from exc
        try:
            self.model_cfg = self.config_file["models"][self.args.model_name]
        except KeyError as exc:
            raise KeyError(
                f"Model configuration for {self.args.model_name} not found."
            ) from exc

        self.automatic_optimization = False
        self.cross_entropy = CrossEntropyLoss()
        self.compute_hsic = compute_hsic

        self.model = configure_model(
            ModelConfig(
                load_ckpt_path=self.args.load_ckpt_path,
                model_name=self.args.model_name,
                n_classes=n_classes,
            ),
            self.config_file,
        )

        # https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#save-hyperparameters
        self.save_hyperparameters()

        # val用の変数
        self.val_features_dict = {}

    def configure_optimizers(self):
        """see
        https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#configure-optimizers
        """

        optimizer = configure_optimizer(
            config_file=self.config_file,
            model=self.model,
            dataset_name=self.args.dataset_name,
        )
        scheduler = configure_scheduler(
            config_file=self.config_file,
            dataset_name=self.args.dataset_name,
            optimizer=optimizer,
            use_scheduler=self.args.use_scheduler,
            num_steps=int(self.trainer.estimated_stepping_batches),
        )

        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def configure_callbacks(self):
        """see
        https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#configure-callbacks
        """

        save_checkpoint_dir = os.path.join(self.args.save_checkpoint_dir, self.exp_name)
        if self.global_rank == 0:
            os.makedirs(save_checkpoint_dir, exist_ok=True)

        checkpoint_callbacks = [
            ModelCheckpoint(
                dirpath=save_checkpoint_dir,
                monitor=f"{self.model_cfg['monitor_metric']}_{self.args.dataset_name}",
                mode="max",  # larger is better
                save_top_k=2,
                filename="epoch{epoch}_step{step}",
                auto_insert_metric_name=False,
            ),
            ModelCheckpoint(
                dirpath=save_checkpoint_dir,
                monitor=None,  # モニターしない
                every_n_epochs=5,  # 5エポックごとに保存
                save_top_k=-1,  # すべて保存（または必要な件数に応じて調整）
                filename="epoch{epoch}_step{step}",
                auto_insert_metric_name=False,
            ),
            ValidationProcessingCallback(),
        ]

        return checkpoint_callbacks

    def log_train_metric(self, metric, batch_size, dataset_name, name):
        if isinstance(metric, torch.Tensor):
            metric = metric.item()
        self.log(
            f"train_{name}_{dataset_name}",
            metric,
            prog_bar=True,  # show on the progress bar
            on_step=True,
            on_epoch=True,
            rank_zero_only=False,
            sync_dist=True,
            batch_size=batch_size,
        )

    def training_step(self, batch, batch_idx):
        """
        Note:
            DO NOT USE .to() or model.train() here
                (automatically send to multi-GPUs)
            DO NOT USE loss.backward() here
                (automatically performed by lightning)
            see
                https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#training-loop
                https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.core.LightningModule.html#lightning.pytorch.core.LightningModule.training_step
        """

        optimizer = self.optimizers()
        scheduler = self.lr_schedulers()

        # batch : videos, labels, filenames
        data, labels, *_ = batch
        batch_size = len(labels)

        outputs = self.model(data, labels, self.current_epoch)
        logits = outputs.logits
        loss = outputs.loss

        for key, value in logits.items():
            top1, top5, *_ = compute_topk_accuracy(value, labels, topk=(1, 5))
            top1_name = "top1_" + key
            top5_name = "top5_" + key
            self.log_train_metric(top1, batch_size, self.args.dataset_name, top1_name)
            self.log_train_metric(top5, batch_size, self.args.dataset_name, top5_name)
        for key, value in loss.items():
            self.log_train_metric(value, batch_size, self.args.dataset_name, key)

        optimizer.zero_grad()
        # loss のみをbackwardする
        self.manual_backward(loss["loss"])

        optimizer.step()
        scheduler.step()

    def log_val_metric(self, metric, batch_size, dataset_name, name):
        if isinstance(metric, torch.Tensor):
            metric = metric.item()
        self.log(
            f"val_{name}_{dataset_name}",
            metric,
            prog_bar=False,  # show on the progress bar
            on_step=True,
            on_epoch=True,
            rank_zero_only=False,
            sync_dist=True,
            batch_size=batch_size,
            add_dataloader_idx=False,
        )

    def store_val_features(self, features):
        # epock単位での特徴量（エンコーダ出力のclsトークン部分）をリストに保持
        if not self.val_features_dict:
            for key in features.keys():
                self.val_features_dict[key] = []

        for key in features.keys():
            new_features = features[key].detach().cpu()
            new_features_list = [v for v in new_features]
            self.val_features_dict[key] += new_features_list

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        """
        Note:
            DO NOT USE .to() or model.eval() here
                (automatically send to multi-GPUs)
            DO NOT USE with torch.no_grad() here
                (automatically handled by lightning)
            see
                https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#validation
                https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.core.LightningModule.html#lightning.pytorch.core.LightningModule.validation_step
        """
        if "hat" in self.args.dataset_name:
            return self.log_hat_metrics(batch)

        else:
            data, labels, *_ = batch

            batch_size = len(labels)

            outputs = self.model(data, labels)
            features = outputs.features
            logits = outputs.logits
            loss = outputs.loss

            for key, value in logits.items():
                top1, top5, *_ = compute_topk_accuracy(value, labels, topk=(1, 5))
                top1_name = "top1_" + key
                top5_name = "top5_" + key
                self.log_val_metric(top1, batch_size, self.args.dataset_name, top1_name)
                self.log_val_metric(top5, batch_size, self.args.dataset_name, top5_name)
            for key, value in loss.items():
                self.log_val_metric(value, batch_size, self.args.dataset_name, key)

            # epock単位での特徴量（エンコーダ出力のclsトークン部分）をリストに保持
            self.store_val_features(features)

    def log_hat_metrics(self, batch):
        data = batch[ActionSwapType.Original.value]
        swap_video = batch[ActionSwapType.ActionSwap.value]
        bg_video = batch[ActionSwapType.PersonInpainting.value]
        person_only_video = batch[ActionSwapType.PersonOnly.value]

        labels = torch.tensor(batch["label"]).to(data.device)
        bg_labels = torch.tensor(batch["bg_label"]).to(data.device)
        # swap video　の背景 と bg_only に用いた動画のラベル

        batch_size = data.shape[0]

        # 各種計算
        outputs = self.model(data, labels)
        features = outputs.features
        loss = outputs.loss
        logits = outputs.logits

        swap_video_logits = self.model(swap_video, labels).logits
        bg_video_logits = self.model(bg_video, labels).logits
        po_video_logits = self.model(person_only_video, labels).logits

        # logitsをログ
        for key in logits.keys():
            # 各指標を計算
            top1, top5, *_ = compute_topk_accuracy(logits[key], labels, topk=(1, 5))
            shacc_top1, *_ = compute_topk_accuracy(
                swap_video_logits[key], labels, topk=(1,)
            )
            sberr_top1, *_ = compute_topk_accuracy(
                swap_video_logits[key], bg_labels, topk=(1,)
            )
            bg_top1, *_ = compute_topk_accuracy(
                bg_video_logits[key], bg_labels, topk=(1,)
            )
            po_top1, *_ = compute_topk_accuracy(po_video_logits[key], labels, topk=(1,))

            # hat metrics
            # BOR Background only accuracy: Bg / Original
            bor_top1 = (bg_top1 / top1) * 100.0 if top1 > 0.0 else 0.0
            # HOR Human only accuracy: Person / Original
            hor_top1 = (po_top1 / top1) * 100 if top1 > 0.0 else 0.0
            # SHAcc Swap Human Accuracy: Aciton swap
            shacc = shacc_top1
            # SBErr Swap Background Error: Action swapの背景ラベルが予測になった割合
            sberr = sberr_top1

            self.log_dict(
                {
                    f"val_top1_{key}_{self.args.dataset_name}": top1,
                    f"val_top5_{key}_{self.args.dataset_name}": top5,
                    f"BO_{key}_{self.args.dataset_name}": bg_top1,
                    f"HO_{key}_{self.args.dataset_name}": po_top1,
                    f"BOR_{key}_{self.args.dataset_name}": bor_top1,
                    f"HOR_{key}_{self.args.dataset_name}": hor_top1,
                    f"SHAcc_{key}_{self.args.dataset_name}": shacc,
                    f"SBErr_{key}_{self.args.dataset_name}": sberr,
                },
                prog_bar=False,
                on_step=False,
                on_epoch=True,
                rank_zero_only=False,
                sync_dist=True,  # sync log metrics for validation
                batch_size=batch_size,
                add_dataloader_idx=False,
            )

        # epock単位での特徴量（エンコーダ出力のclsトークン部分）をリストに保持
        self.store_val_features(features)

        # lossをログ
        for key, value in loss.items():
            self.log_val_metric(value, batch_size, self.args.dataset_name, key)
