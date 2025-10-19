from typing import Optional

import torch
from torch import nn

from transformers import TimesformerModel, ViTModel

from model import (
    BaseModel,
    BaseOutput,
    ModelConfig,
)

from utils import compute_hsic, compute_cosine_similarity


class AdvDiffArch(BaseModel):

    def __init__(self, model_config: ModelConfig, config_file):
        super().__init__(model_config, config_file)
        self.prepare_model()
        self._alpha = float(self.model_cfg["alpha"])
        self._lambda = float(self.model_cfg["lambda"])
        self.step_counter = 0

    def prepare_model(self):
        self.temporal_encoder = TimesformerModel.from_pretrained(
            "facebook/timesformer-base-finetuned-k400",
            ignore_mismatched_sizes=True,
        )
        self.spatial_encoder = ViTModel.from_pretrained(
            "google/vit-base-patch16-224-in21k",
            ignore_mismatched_sizes=True,
        )
        self.spatial_encoder.load_state_dict(
            torch.load(
                "pretrain_weights/IV-ViTb_K400_pretrained.pth", map_location="cpu"
            ),
            strict=False,
        )

        self.temporal_classifier = nn.Linear(
            self.temporal_encoder.config.hidden_size, self.model_config.n_classes
        )

        self.spatial_classifier = nn.Linear(
            self.spatial_encoder.config.hidden_size, self.model_config.n_classes
        )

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
        image_pixel_values = pixel_values.reshape(-1, c, h, w)

        # temporal path
        temporal_features = self.temporal_encoder(pixel_values=pixel_values)
        temporal_cls_token_features = temporal_features.last_hidden_state[:, 0, :]
        temporal_logits = self.temporal_classifier(temporal_cls_token_features)

        # spatial path
        spatial_features = self.spatial_encoder(pixel_values=image_pixel_values)
        spatial_cls_token_features = (
            spatial_features.last_hidden_state[:, 0, :]  # クラストークンを取得
            .view(b, t, -1)  # フレーム (t) を元の形に戻す
            .mean(dim=1)  # 時間軸で平均
        )
        spatial_logits = self.spatial_classifier(spatial_cls_token_features)

        # compute metric
        temporal_metric = self.metric(
            temporal_cls_token_features, spatial_cls_token_features.detach()
        )
        spatial_metric = self.metric(
            temporal_cls_token_features.detach(), spatial_cls_token_features
        )

        # compute loss
        temporal_loss = (
            self.criterion(temporal_logits, labels) + temporal_metric * self._lambda
        )
        spatial_loss = (
            self.criterion(spatial_logits, labels) - spatial_metric * self._lambda
        )

        # 交互更新か否か
        if self.model_cfg.get("alternative"):
            if self.step_counter % 2 == 0:
                total_loss = temporal_loss
            else:
                total_loss = spatial_loss

        else:
            total_loss = self._alpha * temporal_loss + (1 - self._alpha) * spatial_loss

        features_dict = {
            "temporal_features": temporal_cls_token_features,
            "spatial_features": spatial_cls_token_features,
        }

        logits_dict = {
            "temporal_logits": temporal_logits,
            "spatial_logits": spatial_logits,
        }

        loss_dict = {
            "temporal_metric": temporal_metric,
            "spatial_metric": spatial_metric,
            "temporal_loss": temporal_loss,
            "spatial_loss": spatial_loss,
            "loss": total_loss,
        }

        self.step_counter += 1
        return BaseOutput(features=features_dict, logits=logits_dict, loss=loss_dict)
