"""CAMUS 좌심실 내강 분할용 베이스라인. 이 파일만으로 실행할 수 있다.

WSL에서 python baseline.py 실행. 원본은 변경하지 않는다.
이미 만든 폴더는 덮어쓰지 않으므로 새 실험에는 --out 다른이름 을 지정한다.
공식 테스트 ID 50개가 있으면 --test-ids test_ids.txt 사용 (한 줄에 patient0001 형식).
학습 코드에서: from baseline import get_dataloaders
train_loader, val_loader, test_loader = get_dataloaders(batch_size=8)
"""
import argparse
import csv
import json
import random
import tempfile
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk
import torch
from torch.utils.data import DataLoader, Dataset

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data/CAMUS/database_nifti"
OUT = BASE / "baseline_data"
SPLITS = ("train", "val", "test")
SEED = 42
SIZE = 256
VIEWS = (("2CH", "ED"), ("2CH", "ES"), ("4CH", "ED"), ("4CH", "ES"))


def split_patients(root, test_file=None):
    """환자 ID부터 나눈 후 각 그룹 안에서만 4개 프레임을 사용한다."""
    if not root.is_dir():
        raise FileNotFoundError(f"원본 폴더를 확인하세요: {root}")
    ids = sorted(p.name for p in root.glob("patient[0-9]*") if p.is_dir())
    if len(ids) != 500:
        raise ValueError(f"환자 500명이 필요합니다. 현재 {len(ids)}명: {root}")
    rng = random.Random(SEED)
    if test_file is None:
        rng.shuffle(ids)
        groups = dict(train=ids[:400], val=ids[400:450], test=ids[450:])
    else:
        lines = Path(test_file).read_text(encoding="utf-8-sig").splitlines()
        test = [s.strip() for s in lines if s.strip()]
        chosen = set(test)
        if len(test) != 50 or len(chosen) != 50 or not chosen.issubset(ids):
            raise ValueError("테스트 환자 ID는 중복 없이 50개여야 하며 실제 폴더명과 같아야 합니다.")
        rest = [pid for pid in ids if pid not in chosen]
        rng.shuffle(rest)
        groups = dict(train=rest[:400], val=rest[400:], test=test)
    if sorted(sum(groups.values(), [])) != sorted(ids):
        raise RuntimeError("분할에 환자 중복 또는 누락이 있습니다.")
    return groups


def read_frame(path):
    obj = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(obj)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or obj.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"단일 채널 2D 프레임이 필요합니다: {path}, {arr.shape}")
    return arr


def preprocess(image_path, mask_path):
    """모든 그룹에 동일한 처리만 적용한다. 회전, 명암 변경, 블러, 반전 없음."""
    image = read_frame(image_path).astype(np.float32)
    mask = read_frame(mask_path)
    if image.shape != mask.shape or not np.isfinite(image).all():
        raise ValueError(f"크기 불일치 또는 비정상 픽셀: {image_path}")
    if not np.isin(mask, [0, 1, 2, 3]).all():
        raise ValueError(f"레이블 오류: {mask_path}, {np.unique(mask)}")
    size = (SIZE, SIZE)
    image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    image -= image.min()
    peak = float(image.max())
    if peak <= 0:
        raise ValueError(f"픽셀값이 모두 같은 영상: {image_path}")
    image /= max(peak, 1e-8)
    mask = (mask == 1).astype(np.uint8)
    if not 0 < mask.sum() < mask.size:
        raise ValueError(f"좌심실 또는 배경이 없는 마스크: {mask_path}")
    return image, mask


def preview(folder, pid, images, masks):
    """첫 학습 환자의 네 프레임. 원본 마스크를 육안으로 점검한다."""
    def label(canvas, text, x, y):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
                    (237, 238, 240), 1, cv2.LINE_AA)

    canvas = np.full((48 + 4 * 264, 928, 3), 24, np.uint8)
    for x, name in zip([10, 140, 404, 668], [pid, "Input", "LV mask", "Overlay"]):
        label(canvas, name, x, 30)
    for i, (view, phase) in enumerate(VIEWS):
        top = 48 + 264 * i
        label(canvas, f"{view} / {phase}", 10, top + 132)
        gray = np.rint(images[i, 0] * 255).astype(np.uint8)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        mask = masks[i]
        overlay = img.copy()
        overlay[mask == 1] = 0.65 * img[mask == 1] + 0.35 * np.array([160, 244, 10])
        contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (160, 255, 20), 1, cv2.LINE_AA)
        for x, panel in zip([140, 404, 668], [img, mask[..., None] * 255, overlay]):
            canvas[top:top + SIZE, x:x + SIZE] = panel
    if not cv2.imwrite(str(folder / "preview.png"), canvas):
        raise OSError("미리보기 저장 실패")


def save_split(root, folder, split, ids, table):
    """큰 배열을 디스크에 직접 기록한다. CSV의 index는 해당 그룹의 배열 인덱스다."""
    n = len(ids) * len(VIEWS)
    xs = np.lib.format.open_memmap(folder / f"{split}_images.npy", mode="w+",
                                  dtype=np.float32, shape=(n, 1, SIZE, SIZE))
    ys = np.lib.format.open_memmap(folder / f"{split}_masks.npy", mode="w+",
                                  dtype=np.uint8, shape=(n, SIZE, SIZE))
    for p, pid in enumerate(ids):
        for j, (view, phase) in enumerate(VIEWS):
            index = p * len(VIEWS) + j
            stem = f"{pid}_{view}_{phase}"
            image = root / pid / f"{stem}.nii.gz"
            mask = root / pid / f"{stem}_gt.nii.gz"
            if not image.is_file() or not mask.is_file():
                raise FileNotFoundError(f"영상 또는 마스크 누락: {root / pid / stem}")
            x, y = preprocess(image, mask)
            xs[index, 0] = x
            ys[index] = y
            table.writerow([split, index, pid, view, phase, image.name, mask.name, int(y.sum())])
        if (p + 1) % 25 == 0 or p + 1 == len(ids):
            print(f"{split}: {p + 1}/{len(ids)} patients", flush=True)
    xs.flush()
    ys.flush()
    if split == "train":
        preview(folder, ids[0], xs[:4], ys[:4])


class BaselineDataset(Dataset):
    """2채널 U-Net + CrossEntropyLoss용. 마스크는 0 또는 1인 정수 클래스."""
    def __init__(self, split, folder=OUT):
        folder = Path(folder)
        self.x = np.load(folder / f"{split}_images.npy", mmap_mode="r", allow_pickle=False)
        self.y = np.load(folder / f"{split}_masks.npy", mmap_mode="r", allow_pickle=False)
        n = len(self.x)
        if (self.x.shape != (n, 1, SIZE, SIZE) or self.y.shape != (n, SIZE, SIZE)
                or self.x.dtype != np.float32 or self.y.dtype != np.uint8):
            raise ValueError(f"{split}: 저장된 배열의 크기 또는 자료형 오류")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return torch.from_numpy(self.x[idx].copy()), torch.from_numpy(self.y[idx].astype(np.int64))


def get_dataloaders(batch_size=8, folder=OUT, num_workers=0):
    # shuffle은 샘플 순서만 바꾼다. 픽셀이나 마스크를 바꾸지 않는다.
    return tuple(
        DataLoader(BaselineDataset(name, folder), batch_size=batch_size,
                   shuffle=(name == "train"), num_workers=num_workers,
                   generator=torch.Generator().manual_seed(SEED))
        for name in SPLITS
    )


def verify(folder, groups):
    """저장된 파일을 다시 열어 전체 범위와 배치 형태를 확인한다."""
    for name in SPLITS:
        ds = BaselineDataset(name, folder)
        if len(ds) != len(groups[name]) * 4:
            raise ValueError(f"{name}: 개수 오류")
        for i in range(0, len(ds), 32):
            x, y = ds.x[i:i + 32], ds.y[i:i + 32]
            if not (np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 and y.max() <= 1):
                raise ValueError(f"{name}: 저장값 오류, index {i}부터 확인")
        xb, yb = next(iter(DataLoader(ds, batch_size=8)))
        print(f"{name} OK: {len(ds)} frames, X {tuple(xb.shape)} {xb.dtype}, Y {tuple(yb.shape)} {yb.dtype}")


def build(data_dir=DATA_DIR, out=OUT, test_ids_file=None):
    root, out = Path(data_dir).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError(f"기존 폴더는 보존합니다: {out}. 새로 만들려면 --out baseline_v2 를 지정하세요.")
    groups = split_patients(root, test_ids_file)
    mode = "provided_test_ids" if test_ids_file is not None else "random_patient_split"
    print(f"Split: {mode}, seed={SEED}. Patient overlap: 0. Augmentation: OFF.", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 검사를 통과한 폴더만 최종 이름으로 이동한다.
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".camus-") as temp:
        folder = Path(temp)
        with (folder / "patients.csv").open("w", encoding="utf-8", newline="") as f:
            rows = csv.writer(f)
            rows.writerow(["patient_id", "split"])
            for split, ids in groups.items():
                rows.writerows((pid, split) for pid in ids)
        with (folder / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
            table = csv.writer(f)
            table.writerow(["split", "index", "patient_id", "view", "phase", "image", "mask", "lv_pixels_256"])
            for split, ids in groups.items():
                save_split(root, folder, split, ids, table)
        verify(folder, groups)
        info = dict(split_mode=mode, seed=SEED, augmentation=False, target_label=1,
                    image_size=SIZE, normalization="per-frame min-max after resize",
                    image_interpolation="linear", mask_interpolation="nearest",
                    patient_overlap=0, patients={k: len(v) for k, v in groups.items()},
                    frames={k: 4 * len(v) for k, v in groups.items()})
        (folder / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        folder.rename(out)
    print(f"Baseline ready: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAMUS 베이스라인 생성 및 전체 검사")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--test-ids", type=Path, help="환자 ID 50개가 적힌 텍스트 파일")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    build(args.data_dir, args.out, args.test_ids)
