from typing import Any, Dict, Optional

import torch
from torch import nn

from model import ModelConfig

from dataclasses import dataclass


@dataclass
class BaseOutput:
    features: Dict[str, torch.Tensor]
    logits: Dict[str, torch.Tensor]
    loss: Dict[str, torch.Tensor]


class BaseModel(nn.Module):
    def __init__(self, model_config: ModelConfig, config_file):
        super().__init__()
        self.model_config = model_config
        self.config_file = config_file
        try:
            self.model_cfg = config_file["models"][self.model_config.model_name]
        except KeyError as exc:
            raise KeyError(
                f"Model configuration for {self.model_config.model_name} not found."
            ) from exc

        self.criterion = nn.CrossEntropyLoss()

        self.model = self.__create_dummy_model()
        self.encoder = self.__create_dummy_model()
        self.classifier = self.__create_dummy_model()

    def __create_dummy_model(self) -> nn.Module:
        return nn.Module()

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor,
        current_epoch: Optional[int] = None,
    ) -> BaseOutput:

        encoder_output = self.encoder(pixel_values)
        cls_features = encoder_output.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_features)
        loss = self.criterion(logits, labels)

        features = {"features": cls_features}
        logits = {"logits": logits}
        loss = {"loss": loss}

        return BaseOutput(features=features, logits=logits, loss=loss)


def get_device(
    model: BaseModel | nn.DataParallel | nn.Module,
) -> torch.device | Any:
    """get acutual device
    taken from https://github.com/pytorch/pytorch/issues/7460

    Returns:
        torch.device: device on which the model is loaded
    """

    if isinstance(model, nn.DataParallel):
        return next(model.module.parameters()).device

    return next(model.parameters()).device
