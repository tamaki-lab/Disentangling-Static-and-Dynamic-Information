import torch
import math
import itertools


class PixelProcessor:
    # # 使用例
    # processor = PixelProcessor()
    # pixel_values = torch.randn(4, 10, 3, 64, 64)  # (B=4, T=10, C=3, H=64, W=64)

    # output1 = processor.make_static_pixel_values(pixel_values)  # シャッフル
    # output2 = processor.make_static_pixel_values(pixel_values)  # 1フレーム複製
    # output3 = processor.make_static_pixel_values(pixel_values)  # シャッフル
    def __init__(self):
        self.toggle = itertools.cycle([True, False])  # 交互に処理を切り替えるフラグ

    def make_static_pixel_values(self, pixel_values):
        b, t, c, h, w = pixel_values.shape
        if next(self.toggle):  # 交互にTrue, Falseが切り替わる
            # フレームをシャッフルした動画を作成
            shuffled_indices = torch.randperm(t)  # Tフレームをランダムシャッフル
            shuffled_pixel_values = pixel_values[:, shuffled_indices, :, :, :]
            return shuffled_pixel_values
        else:
            # 1フレームをランダムに選択してT回複製
            random_frame_indices = torch.randint(0, t, (b,))
            duplicated_pixel_values = torch.stack(
                [
                    pixel_values[i, random_frame_indices[i], :, :, :]
                    .unsqueeze(0)
                    .repeat(t, 1, 1, 1)
                    for i in range(b)
                ],
                dim=0,
            )
            return duplicated_pixel_values


class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        # ctx.lambda_ = torch.tensor(lambda_, dtype=x.dtype, device=x.device)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


def grad_reverse(x, lambda_=1.0):
    return GradientReversalLayer.apply(x, lambda_)


def lambda_schedule(p, gamma=10):
    return 2 / (1 + math.exp(-gamma * p)) - 1
