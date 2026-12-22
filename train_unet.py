"""CAMUS 전처리 4종을 동일 조건에서 독립 학습한다. 실행 예시는 UNET.md 참고."""
import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from unet import UNet, hard_dice, load_model, segmentation_loss

ROOT = Path(__file__).resolve().parent
FOLDERS = {
    "baseline": "camus_preprocessed",
    "aug1": "camus_aug1",
    "aug2": "camus_aug2_balanced",
    "aug3": "camus_aug3_balanced_sigma05",
}
GROUPS = ("2CH_ED", "2CH_ES", "4CH_ED", "4CH_ES")
PATIENTS = {"train": 450, "test": 50}
SIZE = 256
EPOCHS = 30
BATCH = 8
SEED = 42
LR = 3e-4
MIN_LR = 1e-5
THRESHOLD = 0.5


def require(ok, message):
    if not ok:
        raise ValueError(message)


def csv_write(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save(obj, path):
    temp = path.with_suffix(".pt.tmp")
    torch.save(obj, temp)
    temp.replace(path)


def arrays(folder, part, mmap=False):
    return tuple(np.load(folder/f"{part}_{k}.npy", allow_pickle=False,
                         mmap_mode="r" if mmap else None) for k in ("images", "masks"))


def audit(folder, name):
    """실험 전 분할, 환자별 4개 프레임, 배열, 증강 조합을 검사한다."""
    print(f"Checking {folder} ...", flush=True)
    with (folder/"manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        table = list(csv.DictReader(f))
    require(len(table) == 4*sum(PATIENTS.values()), f"{name}: manifest 행 수 오류")
    keys, digests, patients = {}, {}, {}
    for part, count in PATIENTS.items():
        rows = sorted((r for r in table if r["split"] == part), key=lambda r: int(r["index"]))
        n = 4*count
        require([int(r["index"]) for r in rows] == list(range(n)), f"{name}/{part}: index 오류")
        keys[part] = [(r["patient_id"], r["view"]+"_"+r["phase"]) for r in rows]
        patients[part] = {p for p,g in keys[part]}
        require(len(patients[part]) == count and "" not in patients[part] and
                set(keys[part]) == {(p,g) for p in patients[part] for g in GROUPS},
                f"{name}/{part}: 환자 중복 또는 단면·시점 누락")
        x, y = arrays(folder, part, mmap=True)
        require(x.shape == (n,1,SIZE,SIZE) and x.dtype == np.float32 and
                y.shape == (n,SIZE,SIZE) and y.dtype == np.uint8, f"{name}/{part}: shape/dtype 오류")
        require(0 <= x.min() <= x.max() <= 1 and y.max() == 1, f"{name}/{part}: 값 범위 오류")
        areas = y.sum(axis=(1,2))
        require((areas > 0).all() and (areas < SIZE*SIZE).all() and
                np.array_equal(areas, [int(r["lv_pixels"]) for r in rows]),
                f"{name}/{part}: 마스크와 manifest 불일치")
        # 재개할 때 입력 변경을 감지하고 실험 간 테스트셋이 같은지 확인한다.
        digests[part] = [hashlib.sha256(memoryview(a)).hexdigest() for a in (x,y)]
        flags = Counter()
        for r in rows:
            angle = float(r.get("rotation_deg",0))
            bc, blur = int(r.get("bc_applied",0)), int(r.get("blur_applied",0))
            require(abs(angle) <= 15 and bc in (0,1) and blur in (0,1), "증강 범위 오류")
            if blur:
                require(0.5 <= float(r["blur_sigma"]) <= 1.0, "개선 3은 sigma05 버전이 필요합니다.")
            flags[(int(angle != 0),bc,blur)] += 1
        stage = list(FOLDERS).index(name) if part == "train" else 0
        require(len(flags) == 2**stage and all(not any(k[stage:]) for k in flags)
                and all(c*2**stage == n for c in flags.values()), f"{name}/{part}: 증강 분포 오류")
    require(patients["train"].isdisjoint(patients["test"]), f"{name}: 환자 분할 중복")
    digests["manifest"] = hashlib.sha256((folder/"manifest.csv").read_bytes()).hexdigest()
    print(f"{name}: train {len(keys['train'])}, test {len(keys['test'])}, overlap 0")
    return keys, digests


def preflight(root, selected):
    hashes = {}
    # 단독 증강 실험도 원본 분할 및 테스트 배열과 대조한다.
    reference, hashes["baseline"] = audit(root/FOLDERS["baseline"], "baseline")
    for name in selected:
        if name == "baseline":
            continue
        keys, hashes[name] = audit(root/FOLDERS[name], name)
        require(keys == reference, f"{name}: 환자 또는 영상 순서가 baseline과 다릅니다.")
        require(hashes[name]["test"] == hashes["baseline"]["test"], f"{name}: 테스트셋 변경 감지")
        if "aug1" in hashes:
            require(hashes[name]["train"][1] == hashes["aug1"]["train"][1],
                    f"{name}: 개선 1과 훈련 마스크가 다릅니다.")
    return reference["test"], hashes


def dataset(folder, part):
    # 한 실험씩 RAM에 올려 WSL에서 작은 파일을 반복해서 읽지 않는다.
    x, y = arrays(folder, part)
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y).unsqueeze(1))


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def train_one(name, folder, out, initial, device, amp):
    set_seed()
    out.mkdir(exist_ok=True)
    final, last = out/"model.pt", out/"last.pt"
    if final.exists():
        print(f"{name}: 이미 완료된 모델 사용")
        return
    net = UNet()
    net.load_state_dict(initial)
    net.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=MIN_LR)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    if last.exists():
        ckpt = torch.load(last, map_location="cpu", weights_only=True)
        net.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        schedule.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        history = ckpt["history"]
        del ckpt
        print(f"{name}: 완료된 {len(history)} 에폭까지 복원")
    train = dataset(folder, "train")
    net.train()
    for epoch in range(len(history)+1, EPOCHS+1):
        start = time.perf_counter()
        # 각 실험에서 같은 에폭의 프레임 순서가 같고, 중단 후에도 그대로 재현된다.
        loader = DataLoader(train, batch_size=BATCH, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(SEED+epoch-1),
                            pin_memory=device.type == "cuda")
        lr = opt.param_groups[0]["lr"]
        sums = torch.zeros(2, device=device)
        for x,y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, dtype=torch.float32, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = net(x)
            loss = segmentation_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sums[0] += loss.detach()*len(x)
            sums[1] += hard_dice(logits, y, THRESHOLD).sum()
        mean_loss, mean_dice = (sums/len(train)).tolist()
        require(np.isfinite(mean_loss), f"{name} epoch {epoch}: 비정상 손실, 학습 중단")
        schedule.step()
        seconds = time.perf_counter()-start
        history.append(dict(epoch=epoch, lr=lr, train_loss=mean_loss, train_dice=mean_dice,
                            seconds=round(seconds,2)))
        save(dict(model=net.state_dict(), optimizer=opt.state_dict(),
                  scheduler=schedule.state_dict(), scaler=scaler.state_dict(),
                  history=history), last)
        csv_write(out/"history.csv", history)
        print(f"{name} {epoch:02}/{EPOCHS} | lr {lr:.7f} | loss {mean_loss:.5f} | "
              f"train Dice {mean_dice:.4f} | {seconds:.1f}s", flush=True)
    csv_write(out/"history.csv", history)
    save(net.state_dict(), final)


@torch.inference_mode()
def evaluate(out, test, keys, device):
    """최종 모델만 평가한다. 프레임마다 Dice를 구한 뒤 산술평균한다."""
    net = load_model(out/"model.pt", device)
    scores = []
    for x,y in DataLoader(test, batch_size=BATCH, shuffle=False):
        logits = net(x.to(device))
        require(torch.isfinite(logits).all().item(), "평가 중 비정상 logit 발견")
        scores.extend(hard_dice(logits, y.to(device), THRESHOLD).cpu().tolist())
    require(len(scores) == len(keys), "평가 영상 수 불일치")
    rows = [dict(index=i, view_phase=g, dice=d) for i,((_,g),d) in enumerate(zip(keys,scores))]
    csv_write(out/"test_dice.csv", rows)
    stats = {g:float(np.mean([r["dice"] for r in rows if r["view_phase"] == g])) for g in GROUPS}
    stats["mean_dice"] = float(np.mean(scores))
    return stats


def run(args):
    selected = list(FOLDERS) if args.experiment == "all" else [args.experiment]
    device = torch.device("cuda" if not args.cpu and torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    print("Device:", torch.cuda.get_device_name(0) if amp else "CPU", "| AMP:", amp, flush=True)
    test_keys, data_hashes = preflight(args.root, selected)
    set_seed()
    init = UNet().state_dict()
    if args.check:
        # 빠른 실행 검사. 실제 훈련/테스트 결과와 모델을 저장하지 않는다.
        batch = BATCH if amp else 2
        model = UNet().to(device)
        model.load_state_dict(init)
        x,y = next(iter(DataLoader(dataset(args.root/FOLDERS["baseline"], "train"), batch_size=batch)))
        opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        with torch.autocast(device.type, enabled=amp):
            z = model(x.to(device))
        require(z.shape == y.shape, "출력과 마스크 크기가 다릅니다.")
        loss = segmentation_loss(z, y.to(device))
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        require(torch.isfinite(loss).item(), "학습 검사 실패")
        print(f"Check OK | logits {tuple(z.shape)} | loss {loss.item():.5f}")
        if amp:
            print(f"Peak allocated: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
        return
    require(amp or args.cpu, "CUDA가 감지되지 않았습니다. WSL 가상환경을 확인하세요. CPU 실행은 --cpu 옵션을 사용하세요.")
    out = args.out or args.root / "unet_runs" / args.experiment
    config = dict(epochs=EPOCHS, batch_size=BATCH, seed=SEED, optimizer="Adam", weight_decay=0,
                  scheduler="CosineAnnealingLR", lr=LR, eta_min=MIN_LR, T_max=EPOCHS,
                  loss="0.5 BCEWithLogits + 0.5 soft Dice", threshold=THRESHOLD,
                  base_channels=32, size=SIZE, train_amp=amp, shuffle=True, early_stopping=False,
                  experiments=selected, dataset_hashes=data_hashes, torch_version=str(torch.__version__))
    config_path = out/"config.json"
    if args.resume:
        require(config_path.is_file(), f"재개할 작업이 없습니다. {config_path}")
        require(json.loads(config_path.read_text(encoding="utf-8")) == config,
                "저장된 설정 또는 데이터가 바뀌었습니다. 새 --out 폴더를 사용하세요.")
        init = torch.load(out/"initial.pt", map_location="cpu", weights_only=True)
    else:
        require(not out.exists(), f"{out} 경로가 있습니다. 재개하려면 --resume, 새 실험은 --out 새폴더를 사용하세요.")
        out.mkdir(parents=True)
        (out/".gitignore").write_text("*\n", encoding="utf-8")
        save(init, out/"initial.pt")
        config_path.write_text(json.dumps(config,indent=2), encoding="utf-8")
    print(f"Output: {out}", flush=True)
    for name in selected:
        train_one(name, args.root/FOLDERS[name], out/name, init, device, amp)

    # 테스트 점수가 훈련의 종료 시점이나 모델 선택에 관여하지 않도록 분리한다.
    test = dataset(args.root/FOLDERS["baseline"], "test")
    records = []
    for name in selected:
        scores = evaluate(out/name, test, test_keys, device)
        delta = scores["mean_dice"]-records[-1]["mean_dice"] if records else ""
        records.append(dict(experiment=name, **scores, delta_vs_previous=delta))
        print(f"{name} test Dice", " | ".join(f"{k} {v:.5f}" for k,v in scores.items()))
    csv_write(out/"comparison.csv", records)
    print("Done:", out/"comparison.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="전처리 폴더들의 상위 경로")
    parser.add_argument("--experiment", choices=["all",*FOLDERS], default="all")
    parser.add_argument("--out", type=Path, help="새 결과 폴더 또는 재개할 폴더")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="데이터와 훈련 한 배치만 검사")
    mode.add_argument("--resume", action="store_true", help="마지막으로 저장한 에폭부터 이어서 실행")
    parser.add_argument("--cpu", action="store_true", help="CPU 전용 실행")
    try:
        run(parser.parse_args())
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("GPU 메모리 부족. 다른 GPU 작업을 종료하고 다시 실행하세요.")
    except (OSError, ValueError, KeyError) as e:
        raise SystemExit(f"실행 오류: {e}")


if __name__ == "__main__":
    main()
