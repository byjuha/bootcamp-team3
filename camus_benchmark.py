"""CAMUS 5-fold 소요 시간 측정. 첫 분할의 1 epoch만 실행하며 학습 결과를 저장하지 않는다."""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, Subset


def split_indices(rows):
    patients = {}
    for i, row in enumerate(rows):
        if int(row["index"]) != i:
            raise ValueError("manifest.csv와 배열의 순서가 다릅니다.")
        patients.setdefault(row["patient_id"], []).append(i)
    expected = {("2CH","ED"), ("2CH","ES"), ("4CH","ED"), ("4CH","ES")}
    if len(patients) != 450 or any(
        len(ids) != 4 or {(rows[i]["view"], rows[i]["phase"]) for i in ids} != expected
        for ids in patients.values()
    ):
        raise ValueError("훈련 환자 450명의 2CH/4CH, ED/ES 영상이 필요합니다.")
    pids = sorted(patients)
    random.Random(42).shuffle(pids)
    def frames(group):
        return [i for p in group for i in patients[p]]
    return frames(pids[90:]), frames(pids[:90])


def load_data(root):
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]
    train, valid = split_indices(rows)
    x = np.load(root / "train_images.npy", allow_pickle=False)
    y = np.load(root / "train_masks.npy", allow_pickle=False)
    if x.shape != (1800,1,256,256) or y.shape != (1800,256,256) or x.dtype != np.float32:
        raise ValueError("camus_preprocessed 영상과 마스크 크기 또는 자료형을 확인하세요.")
    if y.min() < 0 or y.max() > 1 or y.dtype != np.uint8:
        raise ValueError("0, 1로 저장한 좌심실 이진 마스크가 필요합니다.")
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y).unsqueeze(1))
    return Subset(ds, train), Subset(ds, valid)


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True)
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [1,32,64,128,256]
        self.enc = nn.ModuleList(block(a,b) for a,b in zip(widths, widths[1:]))
        self.pool = nn.MaxPool2d(2)
        self.bridge = block(256,512)
        self.up = nn.ModuleList(nn.ConvTranspose2d(2*c,c,2,2) for c in [256,128,64,32])
        self.dec = nn.ModuleList(block(2*c,c) for c in [256,128,64,32])
        self.out = nn.Conv2d(32,1,1)

    def forward(self,x):
        skips = []
        for layer in self.enc:
            x = layer(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, layer, skip in zip(self.up,self.dec,reversed(skips)):
            x = layer(torch.cat((up(x),skip),dim=1))
        return self.out(x)


def dice(p,y):
    dims = (1,2,3)
    return (2*(p*y).sum(dims)+1e-6)/(p.sum(dims)+y.sum(dims)+1e-6)


def run(train, valid, batch, device):
    torch.manual_seed(42)
    gpu = device.type == "cuda"
    kwargs = dict(batch_size=batch, pin_memory=gpu, num_workers=0)
    tr = DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(42), **kwargs)
    va = DataLoader(valid, shuffle=False, **kwargs)
    net = UNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=gpu)
    bce = nn.BCEWithLogitsLoss()
    def clock():
        if gpu:
            torch.cuda.synchronize()
        return time.perf_counter()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    print(f"Train {len(train)} ({len(tr)} batches), validation {len(valid)} ({len(va)} batches), AMP={gpu}", flush=True)
    start = clock()
    net.train()
    for i,(x,y) in enumerate(tr,1):
        x,y = x.to(device,non_blocking=True), y.to(device,dtype=torch.float32,non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=gpu):
            logits = net(x)
        z = logits.float()
        loss = 0.5*bce(z,y) + 0.5*(1-dice(z.sigmoid(),y).mean())
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if i % 45 == 0:
            print(f"Train {i}/{len(tr)}",flush=True)
    if not torch.isfinite(loss).item():
        raise RuntimeError("비정상적인 loss가 발생했습니다.")
    mid = clock()
    net.eval()
    scores = []
    with torch.inference_mode():
        for x,y in va:
            x,y = x.to(device,non_blocking=True), y.to(device,dtype=torch.float32,non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=gpu):
                logits = net(x)
            scores.append(dice((logits.float().sigmoid() >= 0.5).float(),y))
        if not torch.isfinite(torch.cat(scores).mean()).item():
            raise RuntimeError("비정상적인 Dice가 발생했습니다.")
    end = clock()
    print(f"Train {mid-start:.2f}s | Val {end-mid:.2f}s | Epoch {end-start:.2f}s")
    if gpu:
        print(f"GPU peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB | reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB")
    return end-start


def duration(seconds):
    h, m = divmod(round(seconds / 60),60)
    return f"{h}h {m:02d}m"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent/"camus_preprocessed")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA를 사용할 수 없습니다. WSL 가상환경과 PyTorch GPU 설치를 확인하세요.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | batch {args.batch}")
    if not (args.root/"manifest.csv").exists():
        raise SystemExit("camus_preprocessed 옆에 스크립트를 두거나 --root 경로를 지정하세요.")
    train, valid = load_data(args.root)
    try:
        t = run(train,valid,args.batch,torch.device("cuda"))
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(f"GPU 메모리 부족. --batch {max(1,args.batch//2)} 옵션으로 재시도하세요.")
    print("Estimates from first epoch (excludes data loading, checkpoints, test and final retraining)")
    for n,label in [(1,"1 fold"),(5,"5 folds / 1 dataset"),(20,"5 folds x 4 datasets")]:
        print(f"{label} @ 40 epochs: {duration(t*40*n)}")
