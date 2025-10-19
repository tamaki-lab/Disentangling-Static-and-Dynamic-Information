from datetime import datetime
from lightning.pytorch.loggers import CometLogger


def configure_logger_pl(
    exp_name: str,
    model_name: str,
    add_tag: str,
    disable_logging: bool,
    save_dir: str,
) -> CometLogger:
    """comet logger factory

    Args:
        model_name (str): modelname to be added as a tag of comet experiment
        disable_logging (bool): disable comet Experiment object
        save_dir (str): dir to save comet log

    Returns:
        comet_ml.Experiment: logger
    """

    exp_name = datetime.now().strftime(exp_name)
    exp_name = exp_name.replace(" ", "_")

    # Use ./.comet.config and ~/.comet.config
    # to specify API key, workspace and project name.
    # DO NOT put API key in the code!
    comet_logger = CometLogger(
        save_dir=save_dir,
        experiment_name=exp_name,
        parse_args=True,
        disabled=disable_logging,
    )
    comet_logger.experiment.add_tag(model_name)
    comet_logger.experiment.add_tag(add_tag)
    return comet_logger
