from typing import Optional
import torch
from torch import nn

from transformers import TimesformerModel

from model import (
    BaseModel,
    BaseOutput,
    ModelConfig,
)

from model.model_utils import PixelProcessor


class TimeSformer(BaseModel):

    def __init__(self, model_config: ModelConfig, config_file):
        super().__init__(model_config, config_file)
        self.model_cfg = config_file["models"][self.model_config.model_name]
        self.prepare_model()
        self.processor = PixelProcessor()

    def prepare_model(self):
        self.encoder = TimesformerModel.from_pretrained(
            "facebook/timesformer-base-finetuned-k400",
            ignore_mismatched_sizes=True,
        )

        self.classifier = nn.Linear(
            self.encoder.config.hidden_size, self.model_config.n_classes
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor,
        current_epoch: Optional[int] = None,
    ) -> BaseOutput:
        features = {}
        logits = {}
        loss = {}

        # pixel_values : [B,C,T,H,W] -> [B,T,C,H,W]
        pixel_values = pixel_values.transpose(1, 2)

        # 静的バイアス入力の場合
        if self.model_cfg.get("biasedInput"):
            pixel_values = self.processor.make_static_pixel_values(pixel_values)

        outputs = self.encoder(pixel_values=pixel_values)
        cls_token_features = outputs.last_hidden_state[:, 0, :]

        features["features"] = cls_token_features
        logits["logits"] = self.classifier(cls_token_features)
        loss["loss"] = self.criterion(logits["logits"], labels)

        return BaseOutput(features=features, logits=logits, loss=loss)
