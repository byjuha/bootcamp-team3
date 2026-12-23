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
    """4단계 인코더와 디코더. 출력은 softmax 적용 전의 4채널 logit이다."""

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
        self.out = nn.Conv2d(base, 4, kernel_size=1)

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


def load(path):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=AttentionUNet() if path.parent.name=="attention" else UNet()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.to(device).eval()

@torch.inference_mode()
def infer(model,x):
    return torch.cat([model(batch.to(next(model.parameters()).device)).argmax(1).byte().cpu()
                      for batch in torch.from_numpy(x[:,None]).split(8)]).numpy()
class AttentionGate(nn.Module):
    """같은 해상도의 인코더 특징과 업샘플링 결과로 위치별 가중치를 계산한다."""
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 1)
        def project():
            return nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False),
                                 nn.BatchNorm2d(hidden))
        self.skip_proj = project()
        self.gate_proj = project()
        self.alpha = nn.Sequential(nn.ReLU(), nn.Conv2d(hidden, 1, 1), nn.Sigmoid())

    def forward(self, skip, gate):
        weights = self.alpha(self.skip_proj(skip) + self.gate_proj(gate))
        return skip * weights


class AttentionUNet(UNet):
    """기존 4단계 U-Net의 각 스킵 연결에 additive spatial attention을 적용한 변형."""
    def __init__(self, base=32):
        super().__init__(base=base)
        self.gates = nn.ModuleList(AttentionGate(layer.out_channels) for layer in self.up)

    def forward(self, x):
        skips = []
        for encoder in self.enc:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, gate, decoder, skip in zip(self.up, self.gates, self.dec, reversed(skips)):
            x = up(x)
            x = decoder(torch.cat((x, gate(skip, x)), dim=1))
        return self.out(x)
