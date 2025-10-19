from dataclasses import dataclass
from typing import Tuple

import torch
import torchvision.transforms.v2 as image_transform
from torchvision import ops
from dataset.transforms import TransformImageInfo


def transform_video(
        trans_image_info: TransformImageInfo
) -> Tuple[image_transform.Compose, image_transform.Compose]:
    """transform for images

    Args:
        trans_image_info (TransformImageInfo): information for image transform

    Returns:
        Tuple[torchvision.transforms]: train and val transforms
    """

    train_transform = image_transform.Compose([
        image_transform.ToImage(),  # HWC ndarray --> CHW tensor (Image)
        image_transform.ToDtype(torch.float32, scale=True),  # [0,255] --> [0,1]
        image_transform.RandomResizedCrop(trans_image_info.crop_size, antialias=True),
        image_transform.RandomHorizontalFlip(),
        image_transform.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        ),
    ])

    val_transform = image_transform.Compose([
        image_transform.ToImage(),
        image_transform.ToDtype(torch.float32, scale=True),
        image_transform.Resize(trans_image_info.resize_size, antialias=True),
        image_transform.CenterCrop(trans_image_info.crop_size),
        image_transform.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        ),
    ])

    return train_transform, val_transform
