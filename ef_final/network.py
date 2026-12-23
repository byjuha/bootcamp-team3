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
    model=UNet()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.to(device).eval()

@torch.inference_mode()
def infer(model,x):
    return torch.cat([model(batch.to(next(model.parameters()).device)).argmax(1).byte().cpu()
                      for batch in torch.from_numpy(x[:,None]).split(8)]).numpy()
