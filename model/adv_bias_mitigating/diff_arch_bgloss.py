from typing import Optional
import torch
from torch import nn
from torch.nn import functional as F

from transformers import TimesformerModel, ViTModel, ViTForImageClassification

from model import (
    BaseModel,
    BaseOutput,
    ModelConfig,
)
from model.model_utils import grad_reverse
from utils import compute_hsic, compute_cosine_similarity


class AdvDiffArchBgLoss(BaseModel):

    def __init__(self, model_config: ModelConfig, config_file):
        super().__init__(model_config, config_file)
        self.prepare_model()
        self._alpha = float(self.model_cfg["alpha"])
        self._beta_init = float(self.model_cfg["beta"])
        self._beta_sche = float(self.model_cfg["beta_sche"])
        self._lambda = float(self.model_cfg["lambda"])

        # alpha:各ネットワークの重み付け
        # beta:KL divergenceの重み付け
        # lambda:metricの重み付け

    def prepare_model(self):
        # エンコーダの初期化
        self.temporal_encoder = TimesformerModel.from_pretrained(
            "facebook/timesformer-base-finetuned-k400",
            ignore_mismatched_sizes=True,
        )
        self.spatial_encoder = ViTModel.from_pretrained(
            "google/vit-base-patch16-224-in21k",
            ignore_mismatched_sizes=True,
        )

        self.teacher_scene_classifier = ViTForImageClassification.from_pretrained(
            "google/vit-base-patch16-224", ignore_mismatched_sizes=True, num_labels=365
        )  # 背景ソフトラベル製造機

        # ヘッドの初期化
        self.temporal_classifier = nn.Linear(
            self.temporal_encoder.config.hidden_size, self.model_config.n_classes
        )

        self.spatial_classifier = nn.Linear(
            self.spatial_encoder.config.hidden_size, self.model_config.n_classes
        )

        self.scene_classifier = nn.Linear(
            self.temporal_encoder.config.hidden_size, 365
        )  # 背景予測器

        # 事前重みをロード
        self.spatial_encoder.load_state_dict(
            torch.load(
                "pretrain_weights/IV-ViTb_K400_pretrained.pth", map_location="cpu"
            ),
            strict=False,
        )

        self.teacher_scene_classifier.load_state_dict(
            torch.load(
                "pretrain_weights/ViTb_Place365_acc=55.69.pth", map_location="cpu"
            )
        )
        for param in self.teacher_scene_classifier.parameters():
            param.requires_grad = False

        self.scene_classifier.load_state_dict(
            torch.load(
                "pretrain_weights/ViTb_Place365_acc=55.69_classifier_only.pth",
                map_location="cpu",
            )
        )

        # metricの選択
        metric_name = self.model_cfg["metric"]
        if metric_name == "hsic":
            self.metric = compute_hsic
        elif metric_name == "cosine":
            self.metric = compute_cosine_similarity
        else:
            raise ValueError(f"Unsupported metric: {metric_name}")

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor,
        current_epoch: Optional[int] = None,
    ) -> BaseOutput:

        b, c, t, h, w = pixel_values.shape
        # pixel_values : [B,C,T,H,W] -> [B,T,C,H,W], [B*T,C,H,W]
        pixel_values = pixel_values.transpose(1, 2)
        first_frame = pixel_values[:, 0, :, :, :]
        image_pixel_values = pixel_values.reshape(-1, c, h, w)

        # temporal path
        temporal_features = self.temporal_encoder(pixel_values=pixel_values)
        temporal_cls_token_features = temporal_features.last_hidden_state[:, 0, :]
        temporal_logits = self.temporal_classifier(temporal_cls_token_features)

        temporal_cls_token_features_grl = grad_reverse(temporal_cls_token_features)
        temporal_scene_logits = self.scene_classifier(temporal_cls_token_features_grl)

        # spatial path
        spatial_features = self.spatial_encoder(pixel_values=image_pixel_values)
        spatial_cls_token_features = (
            spatial_features.last_hidden_state[:, 0, :]  # クラストークンを取得
            .view(b, t, -1)  # フレーム (t) を元の形に戻す
            .mean(dim=1)  # 時間軸で平均
        )
        spatial_logits = self.spatial_classifier(spatial_cls_token_features)

        spatial_scene_logits = self.scene_classifier(spatial_cls_token_features)

        # teather scene classification path
        teacher_scene_output = self.teacher_scene_classifier(pixel_values=first_frame)
        teacher_scene_logits = teacher_scene_output.logits

        # compute metric
        temporal_metric = self.metric(
            temporal_cls_token_features, spatial_cls_token_features.detach()
        )
        spatial_metric = self.metric(
            temporal_cls_token_features.detach(), spatial_cls_token_features
        )

        # compute scene classification KL divergence
        temporal_scene_soft_labels = F.softmax(temporal_scene_logits, dim=-1)
        spatial_scene_soft_labels = F.softmax(spatial_scene_logits, dim=-1)
        teacher_scene_soft_labels = F.softmax(teacher_scene_logits, dim=-1)

        temporal_kl_div = F.kl_div(
            input=temporal_scene_soft_labels.log(),  # 対象となる確率分布
            target=teacher_scene_soft_labels,  # 基準とする確率分布
            reduction="batchmean",  # バッチ全体の平均
        )

        spatial_kl_div = F.kl_div(
            input=spatial_scene_soft_labels.log(),  # 対象となる確率分布
            target=teacher_scene_soft_labels,  # 基準とする確率分布
            reduction="batchmean",  # バッチ全体の平均
        )

        # compute loss
        temporal_logits_loss = self.criterion(temporal_logits, labels)
        spatial_logits_loss = self.criterion(spatial_logits, labels)

        # betaのschedule
        if current_epoch is not None:
            if current_epoch < self._beta_sche:
                _beta = 0
            else:
                _beta = self._beta_init
        else:
            _beta = self._beta_init

        temporal_loss = (
            temporal_logits_loss
            + temporal_metric * self._lambda
            + temporal_kl_div * _beta
        )
        spatial_loss = (
            spatial_logits_loss - spatial_metric * self._lambda + spatial_kl_div * _beta
        )
        total_loss = self._alpha * temporal_loss + (1 - self._alpha) * spatial_loss

        # return
        features_dict = {
            "temporal_features": temporal_cls_token_features,
            "spatial_features": spatial_cls_token_features,
        }

        logits_dict = {
            "temporal_logits": temporal_logits,
            "spatial_logits": spatial_logits,
        }

        loss_dict = {
            "temporal_kl_div": temporal_kl_div,
            "spatial_kl_div": spatial_kl_div,
            "temporal_metric": temporal_metric,
            "spatial_metric": spatial_metric,
            "temporal_logits_loss": temporal_logits_loss,
            "spatial_logits_loss": spatial_logits_loss,
            "temporal_loss": temporal_loss,
            "spatial_loss": spatial_loss,
            "loss": total_loss,
        }

        return BaseOutput(features=features_dict, logits=logits_dict, loss=loss_dict)
