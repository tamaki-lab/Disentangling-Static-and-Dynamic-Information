from model import (
    ModelConfig,
    BaseModel,
    TimeSformer,
    AdvDiffArch,
    AdvDiffInput,
    AdvDiffArchBgLoss,
    AdvDiffInputBgLoss,
)


def configure_model(model_config: ModelConfig, config_file) -> BaseModel:
    if model_config.model_name == "TimeSformer":
        model = TimeSformer(model_config, config_file)

    elif model_config.model_name == "AdvDiffArch":
        model = AdvDiffArch(model_config, config_file)

    elif model_config.model_name == "AdvDiffInput":
        model = AdvDiffInput(model_config, config_file)

    elif model_config.model_name == "AdvDiffArchBgLoss":
        model = AdvDiffArchBgLoss(model_config, config_file)

    elif model_config.model_name == "AdvDiffInputBgLoss":
        model = AdvDiffInputBgLoss(model_config, config_file)

    else:
        raise ValueError(f"Unsupported model name: {model_config.model_name}")

    return model
