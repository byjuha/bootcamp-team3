"""CAMUS 좌심실 내강 이진 분할. 실행: python dataset.py [--check-all]"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import SimpleITK as sitk
import torch
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path(__file__).resolve().parent / "data" / "CAMUS" / "database_nifti"
IMAGE_SIZE = 256
SEED = 42


def split_dataset(data_dir=DATA_DIR, test_ids_file=None, seed=SEED):
    """공식 테스트 ID가 없으면 이전과 같은 환자 단위 80/10/10 분할을 사용한다."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"CAMUS 폴더를 찾을 수 없습니다: {root}")

    patients = {}
    for folder in sorted(root.glob("patient[0-9]*")):
        if not folder.is_dir():
            continue
        pid = folder.name
        samples = []
        # 연속 영상(half_sequence)은 제외하고 ED와 ES의 정지 영상만 읽는다.
        for view in ("2CH", "4CH"):
            for phase in ("ED", "ES"):
                stem = f"{pid}_{view}_{phase}"
                image = folder / f"{stem}.nii.gz"
                mask = folder / f"{stem}_gt.nii.gz"
                for path in (image, mask):
                    if not path.is_file():
                        raise FileNotFoundError(f"영상 또는 정답 마스크 누락: {path}")
                samples.append((image, mask))
        patients[pid] = samples

    ids = sorted(patients)
    n = len(ids)
    if n < 3:
        raise ValueError(f"환자 폴더가 {n}개입니다. 데이터 경로를 확인하세요: {root}")

    rng = random.Random(seed)
    if test_ids_file is None:
        rng.shuffle(ids)
        # 환자 500명이면 400/50/50명. 기존 코드와 동일한 순서로 분할한다.
        a = min(int(n * 0.8), n - 2)
        b = max(a + 1, int(n * 0.9))
        train_ids, val_ids, test_ids = ids[:a], ids[a:b], ids[b:]
    else:
        # 선택 사항: 공식 테스트 환자 ID를 한 줄에 하나씩 적은 파일 (예: patient0001)
        lines = Path(test_ids_file).read_text(encoding="utf-8-sig").splitlines()
        test_ids = [line.strip() for line in lines if line.strip()]
        test_set = set(test_ids)
        if n != 500 or len(test_ids) != 50 or len(test_set) != 50 or not test_set.issubset(ids):
            raise ValueError("환자 500명과 중복 없는 유효한 테스트 환자 ID 50개가 필요합니다.")
        remaining = [pid for pid in ids if pid not in test_set]
        rng.shuffle(remaining)
        train_ids, val_ids = remaining[:400], remaining[400:]

    groups = (train_ids, val_ids, test_ids)
    if len(set(train_ids + val_ids + test_ids)) != n or sum(map(len, groups)) != n:
        raise RuntimeError("환자 분할에 중복 또는 누락이 있습니다.")
    return tuple([pair for pid in group for pair in patients[pid]] for group in groups)


def read_frame(path):
    """2D 또는 깊이가 1인 NIfTI 영상을 (H, W) 배열로 읽는다."""
    array = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"2D 프레임이 아닙니다: {path}, shape={array.shape}")
    return array


def augment(image, mask):
    """학습용 증강. 회전은 양쪽에, 명암과 블러는 영상에만 적용한다."""
    h, w = image.shape
    if random.random() < 0.5:
        angle = random.uniform(-15, 15)
        center = ((w - 1) / 2, (h - 1) / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST)

    if random.random() < 0.5:
        alpha = random.uniform(0.8, 1.2)
        beta = random.uniform(-0.1, 0.1)
        background = image == 0
        image = np.clip(image * alpha + beta, 0.0, 1.0)
        image[background] = 0

    if random.random() < 0.3:
        image = cv2.GaussianBlur(image, (3, 3), sigmaX=random.uniform(0.3, 1.0))
    return image, mask


def to_tensor(array):
    """채널 차원을 이 함수에서 한 번만 추가한다. (H,W) -> (1,H,W)"""
    if array.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Tensor 변환 직전 크기가 잘못되었습니다: {array.shape}")
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).unsqueeze(0)


class CAMUSDataset(Dataset):
    def __init__(self, samples, train=False):
        self.samples = samples
        self.train = train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, mask_path = self.samples[idx]
        image = read_frame(image_path).astype(np.float32)
        mask = read_frame(mask_path)
        if image.shape != mask.shape:
            raise ValueError(f"영상과 마스크 크기 불일치: {image_path}, {image.shape}, {mask.shape}")
        if not np.isfinite(image).all():
            raise ValueError(f"영상에 NaN 또는 무한대가 있습니다: {image_path}")
        if not np.isin(mask, (0, 1, 2, 3)).all():
            raise ValueError(f"마스크에 허용되지 않은 레이블이 있습니다: {mask_path}")

        size = (IMAGE_SIZE, IMAGE_SIZE)
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        image = image - image.min()
        image /= max(float(image.max()), 1e-8)

        if self.train:
            image, mask = augment(image, mask)

        # 모든 분할과 모든 증강 조합에서 반드시 이 경로로 반환한다.
        # 원본 레이블 1(좌심실 내강)만 1로 두고 나머지를 0으로 바꾼다.
        return to_tensor(image), to_tensor(mask == 1)


def get_dataloaders(batch_size=8, data_dir=DATA_DIR, test_ids_file=None, num_workers=0):
    train, val, test = split_dataset(data_dir, test_ids_file)
    options = dict(batch_size=batch_size, num_workers=num_workers)
    return (
        DataLoader(CAMUSDataset(train, train=True), shuffle=True, **options),
        DataLoader(CAMUSDataset(val), shuffle=False, **options),
        DataLoader(CAMUSDataset(test), shuffle=False, **options),
    )


def check_loader(name, loader, check_all=False):
    checked = 0
    for images, masks in loader:
        shape = (images.shape[0], 1, IMAGE_SIZE, IMAGE_SIZE)
        if tuple(images.shape) != shape or tuple(masks.shape) != shape:
            raise ValueError(f"{name} 크기 오류: {images.shape}, {masks.shape}")
        if images.dtype != torch.float32 or masks.dtype != torch.float32:
            raise TypeError(f"{name} 영상과 마스크는 float32여야 합니다.")
        if not ((images >= 0) & (images <= 1)).all().item():
            raise ValueError(f"{name} 영상 범위 오류")
        if not ((masks == 0) | (masks == 1)).all().item():
            raise ValueError(f"{name} 이진 마스크 오류")
        if checked == 0:
            print(f"\n{name}: {len(loader.dataset)} samples")
            print("Image shape:", images.shape)
            print("Mask shape:", masks.shape)
            print("Mask classes:", torch.unique(masks))
        checked += images.shape[0]
        if not check_all:
            break
    print(f"Checked: {checked}/{len(loader.dataset)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAMUS 좌심실 내강 전처리 확인")
    parser.add_argument("--check-all", action="store_true", help="모든 배치를 한 번씩 검사")
    parser.add_argument("--test-ids", type=Path, help="테스트 환자 ID 목록 파일")
    args = parser.parse_args()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)  # 이 파일을 직접 실행하는 검사에서만 사용
    print("Split:", args.test_ids or "patient-level random 80/10/10 (seed=42)")
    loaders = get_dataloaders(test_ids_file=args.test_ids)
    for name, loader in zip(("Train", "Validation", "Test"), loaders):
        check_loader(name, loader, args.check_all)
    print("\nGPU available:", torch.cuda.is_available())
