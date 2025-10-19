import torch
from torch import Tensor
from typing import Union


def compute_hsic(
    x: torch.Tensor, y: torch.Tensor, sigma_x: float = -1.0, sigma_y: float = -1.0
):
    b = x.shape[0]
    random_indices = torch.randperm(b)[
        :2000
    ]  # 中央値計算には2000サンプルまでしか使わない

    if b <= 3:
        raise ValueError(
            f"A batch must contain more than four samples, got only {b} samples."
        )

    # 対角マスク．自己相関を無視するための対角成分が0で他は1の行列
    mask = 1.0 - torch.eye(b, device=x.device)

    # x用のガウスカーネルのバンド幅を決める
    xx = x @ x.T
    rx = xx.diag().unsqueeze(0).expand_as(xx)
    dxx = rx.T + rx - xx * 2

    vx: Union[Tensor, float]
    if sigma_x < 0:
        if b > 2000:
            # サンプルが多すぎる場合はランダムに2000サンプルを選択
            vx = torch.quantile(dxx[random_indices][:, random_indices], 0.5)
        else:
            vx = torch.quantile(dxx, 0.5)
    else:
        vx = sigma_x**2
    # x用のガウスカーネル
    K = torch.exp(-0.5 * dxx / vx) * mask  # noqa: N806

    # y用のガウスカーネルのバンド幅を決める
    yy = y @ y.T
    ry = yy.diag().unsqueeze(0).expand_as(yy)
    dyy = ry.T + ry - yy * 2

    vy: Union[Tensor, float]
    if sigma_y < 0:
        if b > 2000:
            # サンプルが多すぎる場合はランダムに2000サンプルを選択
            vy = torch.quantile(dyy[random_indices][:, random_indices], 0.5)
        else:
            vy = torch.quantile(dyy, 0.5)
    else:
        vy = sigma_y**2
    # y用のガウスカーネル
    L = torch.exp(-0.5 * dyy / vy) * mask  # noqa: N806

    KL = K @ L  # noqa: N806
    trace = KL.trace()
    second_term = K.sum() * L.sum() / ((b - 1) * (b - 2))
    third_term = KL.sum() / (b - 2) * 2.0

    hsic = trace + second_term - third_term
    hsic /= b * (b - 3)
    # HSICの推定量は負になる可能性があるが0とする
    hsic = torch.clamp(hsic, min=0.0)

    return hsic


def compute_cosine_similarity(x: torch.Tensor, y: torch.Tensor):
    cosine_sim = torch.cosine_similarity(x, y, dim=1)
    return cosine_sim.mean().item()
