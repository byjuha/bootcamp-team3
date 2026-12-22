"""CAMUS 좌심실 내강 이진 분할. 입력과 출력은 모두 [B, 1, H, W]이다."""
import torch
from torch import nn
from torch.nn import functional as F


def double_conv(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """4단계 인코더와 디코더. 출력은 sigmoid 적용 전의 logit이다."""

    def __init__(self, base=32):
        super().__init__()
        channels = [base * 2**i for i in range(5)]
        self.enc = nn.ModuleList()
        prev = 1
        for c in channels[:-1]:
            self.enc.append(double_conv(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)
        self.bridge = double_conv(channels[-2], channels[-1])
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for c in reversed(channels[:-1]):
            self.up.append(nn.ConvTranspose2d(2*c, c, kernel_size=2, stride=2))
            self.dec.append(double_conv(2*c, c))
        self.out = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x):
        skips = []
        for encoder in self.enc:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, decoder, skip in zip(self.up, self.dec, reversed(skips)):
            x = decoder(torch.cat((up(x), skip), dim=1))
        return self.out(x)


def dice_per_frame(pred, target):
    """프레임별 Dice. 두 마스크가 모두 비었을 때만 1로 정의한다."""
    dims = (1, 2, 3)
    overlap = (pred * target).sum(dims)
    size = pred.sum(dims) + target.sum(dims)
    return torch.where(size > 0, 2 * overlap / size.clamp_min(1e-7), torch.ones_like(size))


def segmentation_loss(logits, target):
    # 혼합 정밀도에서도 256x256 픽셀의 합과 손실은 float32로 계산한다.
    z, y = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(z, y)
    soft_loss = 1 - dice_per_frame(z.sigmoid(), y).mean()
    return 0.5 * bce + 0.5 * soft_loss


@torch.no_grad()
def hard_dice(logits, target, threshold=0.5):
    pred = (logits.float().sigmoid() >= threshold).float()
    return dice_per_frame(pred, target.float())


def load_model(path, device="cpu"):
    """train_unet.py가 저장한 model.pt를 불러온다."""
    model = UNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()
