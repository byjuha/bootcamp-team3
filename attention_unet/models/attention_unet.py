
import torch
import torch.nn as nn


# ==========================================
# 1. Attention Gate
# ==========================================

class AttentionGate(nn.Module):

    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()

        # Decoder 특징 맵 변환
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1),
            nn.BatchNorm2d(F_int)
        )

        # Encoder 특징 맵 변환
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1),
            nn.BatchNorm2d(F_int)
        )

        # Attention Map 생성
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):

        # Decoder와 Encoder 특징 변환
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        # 두 특징 맵 결합
        combined = self.relu(g1 + x1)

        # Attention Map 계산
        attention = self.psi(combined)

        # Encoder 특징에 Attention 적용
        output = x * attention

        return output


# ==========================================
# 2. ConvBlock
# ==========================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()

        self.conv = nn.Sequential(

            # 첫 번째 합성곱
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            # 두 번째 합성곱
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.conv(x)


# ==========================================
# 3. 테스트
# ==========================================

if __name__ == "__main__":

    print("Attention Gate 테스트")

    gate = AttentionGate(
        F_g=256,
        F_l=256,
        F_int=128
    )

    g = torch.randn(1, 256, 32, 32)
    x = torch.randn(1, 256, 32, 32)

    output = gate(g, x)

    print("Encoder:", x.shape)
    print("Decoder:", g.shape)
    print("Attention Output:", output.shape)


    print("\nConvBlock 테스트")

    block = ConvBlock(
        in_channels=1,
        out_channels=32
    )

    image = torch.randn(1, 1, 256, 256)

    feature = block(image)

    print("Input:", image.shape)
    print("Output:", feature.shape)

    print("\n모든 테스트 완료!")

# ==================================
# 4. 인코더
# ==================================

class Encoder(nn.Module):

    def __init__(self, in_channels=1):
        super(Encoder, self).__init__()

        # Encoder 각 단계
        self.enc1 = ConvBlock(in_channels, 32)
        self.enc2 = ConvBlock(32, 64)
        self.enc3 = ConvBlock(64, 128)
        self.enc4 = ConvBlock(128, 256)

        # 공간 크기 축소
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):

        # Encoder 1
        e1 = self.enc1(x)
        p1 = self.pool(e1)

        # Encoder 2
        e2 = self.enc2(p1)
        p2 = self.pool(e2)

        # Encoder 3
        e3 = self.enc3(p2)
        p3 = self.pool(e3)

        # Encoder 4
        e4 = self.enc4(p3)
        p4 = self.pool(e4)

        # Skip Connection에 사용할 특징 맵 반환
        return e1, e2, e3, e4, p4

# ==================================
# 4. Bottlenect
# ==================================

class Bottleneck(nn.Module):

    def __init__(self):
        super(Bottleneck, self).__init__()

        self.conv = ConvBlock(256, 512)

    def forward(self, x):

        return self.conv(x)


class Decoder(nn.Module):

    def __init__(self):
        super(Decoder, self).__init__()

        # 16x16 -> 32x32
        self.up4 = nn.ConvTranspose2d(
            512, 256, kernel_size=2, stride=2
        )
        self.att4 = AttentionGate(256, 256, 128)
        self.conv4 = ConvBlock(512, 256)

        # 32x32 -> 64x64
        self.up3 = nn.ConvTranspose2d(
            256, 128, kernel_size=2, stride=2
        )
        self.att3 = AttentionGate(128, 128, 64)
        self.conv3 = ConvBlock(256, 128)

        # 64x64 -> 128x128
        self.up2 = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )
        self.att2 = AttentionGate(64, 64, 32)
        self.conv2 = ConvBlock(128, 64)

        # 128x128 -> 256x256
        self.up1 = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )
        self.att1 = AttentionGate(32, 32, 16)
        self.conv1 = ConvBlock(64, 32)

    def forward(self, bottleneck, e1, e2, e3, e4):

        # Decoder 4
        d4 = self.up4(bottleneck)
        x4 = self.att4(d4, e4)
        d4 = torch.cat([d4, x4], dim=1)
        d4 = self.conv4(d4)

        # Decoder 3
        d3 = self.up3(d4)
        x3 = self.att3(d3, e3)
        d3 = torch.cat([d3, x3], dim=1)
        d3 = self.conv3(d3)

        # Decoder 2
        d2 = self.up2(d3)
        x2 = self.att2(d2, e2)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.conv2(d2)

        # Decoder 1
        d1 = self.up1(d2)
        x1 = self.att1(d1, e1)
        d1 = torch.cat([d1, x1], dim=1)
        d1 = self.conv1(d1)

        return d1


class Decoder(nn.Module):

    def __init__(self):
        super(Decoder, self).__init__()

        # Decoder 4: 16x16 -> 32x32
        self.up4 = nn.ConvTranspose2d(
            512, 256, kernel_size=2, stride=2
        )
        self.att4 = AttentionGate(256, 256, 128)
        self.conv4 = ConvBlock(512, 256)

        # Decoder 3: 32x32 -> 64x64
        self.up3 = nn.ConvTranspose2d(
            256, 128, kernel_size=2, stride=2
        )
        self.att3 = AttentionGate(128, 128, 64)
        self.conv3 = ConvBlock(256, 128)

        # Decoder 2: 64x64 -> 128x128
        self.up2 = nn.ConvTranspose2d(
            128, 64, kernel_size=2, stride=2
        )
        self.att2 = AttentionGate(64, 64, 32)
        self.conv2 = ConvBlock(128, 64)

        # Decoder 1: 128x128 -> 256x256
        self.up1 = nn.ConvTranspose2d(
            64, 32, kernel_size=2, stride=2
        )
        self.att1 = AttentionGate(32, 32, 16)
        self.conv1 = ConvBlock(64, 32)

    def forward(self, bottleneck, e1, e2, e3, e4):

        # Decoder 4
        d4 = self.up4(bottleneck)
        x4 = self.att4(d4, e4)
        d4 = torch.cat([d4, x4], dim=1)
        d4 = self.conv4(d4)

        # Decoder 3
        d3 = self.up3(d4)
        x3 = self.att3(d3, e3)
        d3 = torch.cat([d3, x3], dim=1)
        d3 = self.conv3(d3)

        # Decoder 2
        d2 = self.up2(d3)
        x2 = self.att2(d2, e2)
        d2 = torch.cat([d2, x2], dim=1)
        d2 = self.conv2(d2)

        # Decoder 1
        d1 = self.up1(d2)
        x1 = self.att1(d1, e1)
        d1 = torch.cat([d1, x1], dim=1)
        d1 = self.conv1(d1)

        return d1
    
class AttentionUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1):
        super(AttentionUNet, self).__init__()

        # Encoder
        self.encoder = Encoder(in_channels)

        # Bottleneck
        self.bottleneck = Bottleneck()

        # Decoder
        self.decoder = Decoder()

        # Output Layer
        self.out_conv = nn.Conv2d(
            in_channels=32,
            out_channels=out_channels,
            kernel_size=1
        )

    def forward(self, x):

        # Encoder
        e1, e2, e3, e4, p4 = self.encoder(x)

        # Bottleneck
        b = self.bottleneck(p4)

        # Decoder
        d = self.decoder(b, e1, e2, e3, e4)

        # Output Layer
        out = self.out_conv(d)

        return out

if __name__ == "__main__":

    model = AttentionUNet()

    # 임의의 입력 이미지 생성
    x = torch.randn(1, 1, 256, 256)

    # 모델 실행
    output = model(x)

    print("Input:", x.shape)
    print("Output:", output.shape)

    # 파라미터 수 확인
    total_params = sum(p.numel() for p in model.parameters())

    print("Total Parameters:", total_params)