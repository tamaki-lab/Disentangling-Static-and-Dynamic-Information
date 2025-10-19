from typing import Literal
from dataclasses import dataclass
from typing import Optional


SupportedModels = Literal[
    "TimeSformer",
    "AdvDiffArch",
    "AdvDiffInput",
    "AdvDiffArchBgLoss",
    "AdvDiffInputBgloss",
]


@dataclass
class ModelConfig:
    load_ckpt_path: Optional[str] = None
    model_name: SupportedModels = "TimeSformer"
    n_classes: int = 400
