from typing import Union
from torch.utils.data import DataLoader

from dataclasses import dataclass

from webdataset import WebLoader

from dataset import image_folder, ImageFolderInfo, transform_image, TransformImageInfo
from dataset.wds_folder import wds_video_folder


@dataclass
class DataloadersInfo:
    """DataloadersInfo

    train_loader (torch.utils.data.DataLoader): training set loader
    val_loader (torch.utils.data.DataLoader): validation set loader
    n_classes (int): number of classes
    """

    train_loader: Union[WebLoader, DataLoader]
    val_loader: Union[WebLoader, DataLoader]
    n_classes: int


def _resolve_clip_duration(duration_value):
    if isinstance(duration_value, str):
        parts = duration_value.split("/")
        if len(parts) == 2:
            numerator, denominator = (part.strip() for part in parts)
            return float(float(numerator) / float(denominator))
        return float(duration_value)
    return float(duration_value)


def configure_dataloader(
    command_line_args,
    config_file,
):

    args = command_line_args
    model_cfg = config_file["models"][args.model_name]
    dataset_cfg = config_file["datasets"][args.dataset_name]

    frames_per_clip = int(model_cfg["frames_per_clip"])
    dataset_folder = dataset_cfg["dataset_folder"]

    if dataset_folder == "WdsVideo":
        train_loader, val_loader, n_classes = wds_video_folder(
            train_dir=dataset_cfg["train_dir"],
            val_dir=dataset_cfg["val_dir"],
            clip_frames=frames_per_clip,
            clip_duration=_resolve_clip_duration(dataset_cfg["clip_duration"]),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            gpus=args.devices,
        )

    elif dataset_folder == "ImageFolder":
        train_transform, val_transform = transform_image(TransformImageInfo())
        train_loader, val_loader, n_classes = image_folder(
            ImageFolderInfo(
                root=dataset_cfg["root"],
                train_dir=dataset_cfg["train_dir"],
                val_dir=dataset_cfg["val_dir"],
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                train_transform=train_transform,
                val_transform=val_transform,
            )
        )

    else:
        raise ValueError("invalid dataset_name")

    return DataloadersInfo(
        train_loader=train_loader, val_loader=val_loader, n_classes=n_classes
    )
