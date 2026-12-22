"""CAMUS 2D 좌심실 내강 전처리. 기존 전처리 코드와 캐시를 사용하지 않는다.

python prepare_camus.py
python prepare_camus.py --test-ids test_ids.txt   # 분할 전 지정, 한 줄에 patient0001 형식
python prepare_camus.py --check                  # 저장된 데이터 다시 검사
python prepare_camus.py --preview patient0165     # 저장된 환자별 화면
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

BASE = Path(__file__).resolve().parent
ROOT = BASE / "data/CAMUS/database_nifti"
OUT = BASE / "camus_preprocessed"
VIEWS = (("2CH", "ED"), ("2CH", "ES"), ("4CH", "ED"), ("4CH", "ES"))
COUNTS = {"train": 450, "test": 50}
SIZE = 256
SEED = 42


def split_patients(root, test_file=None):
    if not root.is_dir():
        raise FileNotFoundError(f"CAMUS 원본 경로를 확인하세요: {root}")
    ids = sorted(p.name for p in root.glob("patient[0-9]*") if p.is_dir())
    if len(ids) != 500:
        raise ValueError(f"원본 환자 폴더가 500개여야 합니다. 현재 {len(ids)}개: {root}")
    rng = random.Random(SEED)
    if test_file is None:
        rng.shuffle(ids)
        return {"train": ids[:450], "test": ids[450:]}
    lines = Path(test_file).read_text(encoding="utf-8-sig").splitlines()
    test = [line.strip() for line in lines if line.strip()]
    held = set(test)
    if len(test) != 50 or len(held) != 50 or not held.issubset(ids):
        raise ValueError("테스트 ID는 원본 폴더명과 일치하는 서로 다른 50개여야 합니다.")
    train = [p for p in ids if p not in held]
    rng.shuffle(train)
    return {"train": train, "test": test}


def paths(root, pid, view, phase):
    stem = f"{pid}_{view}_{phase}"
    return root / pid / (stem + ".nii.gz"), root / pid / (stem + "_gt.nii.gz")


def frame(path):
    obj = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(obj)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or obj.GetNumberOfComponentsPerPixel() != 1 or not np.isfinite(arr).all():
        raise ValueError(f"유효한 단일 채널 2D 영상이 아닙니다: {path} {arr.shape}")
    return arr, obj.GetSpacing()[:2]


def geometry(h, w):
    scale = SIZE / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    top, left = (SIZE - nh) // 2, (SIZE - nw) // 2
    return nh, nw, top, left


def letterbox(array, geom, mask=False):
    nh, nw, top, left = geom
    if mask:
        resized = cv2.resize(array.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST)
        resized = (resized == 1).astype(np.uint8)
    else:
        resized = cv2.resize(array.astype(np.float32), (nw, nh), interpolation=cv2.INTER_LINEAR)
        resized -= resized.min()
        high = float(resized.max())
        if not np.isfinite(high) or high <= 0:
            raise ValueError("영상 명암 범위가 없습니다.")
        resized /= max(high, 1e-8)
    result = np.zeros((SIZE, SIZE), dtype=resized.dtype)
    result[top:top+nh, left:left+nw] = resized
    return result


def preprocess_image(image):
    """추론 시 동일하게 사용할 함수. 2D 흑백 배열을 받아 (1,256,256)을 반환."""
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("유효한 2D 흑백 배열이 필요합니다.")
    return letterbox(image, geometry(*image.shape))[None]


def save_arrays(root, out, part, patients, writer):
    n = len(patients) * 4
    X = np.lib.format.open_memmap(out/f"{part}_images.npy", mode="w+",
                                  dtype=np.float32, shape=(n, 1, SIZE, SIZE))
    Y = np.lib.format.open_memmap(out/f"{part}_masks.npy", mode="w+",
                                  dtype=np.uint8, shape=(n, SIZE, SIZE))
    for num, pid in enumerate(patients):
        for j, (view, phase) in enumerate(VIEWS):
            i = 4 * num + j
            ip, mp = paths(root, pid, view, phase)
            try:
                x, spacing = frame(ip)
                y, _ = frame(mp)
                if x.shape != y.shape or not np.isin(y, (0, 1, 2, 3)).all():
                    raise ValueError("영상과 마스크 크기 또는 원본 레이블 오류")
                geom = geometry(*x.shape)
                X[i, 0] = letterbox(x, geom)
                Y[i] = letterbox(y, geom, mask=True)
                area = int(Y[i].sum())
                if not 0 < area < SIZE * SIZE:
                    raise ValueError("좌심실 내강 또는 배경이 없습니다.")
            except Exception as exc:
                raise ValueError(f"{ip.name} / {mp.name} 처리 중 오류: {exc}") from exc
            writer.writerow([part, i, pid, view, phase, ip.name, mp.name, *x.shape,
                             *spacing, *geom, area])
        if (num + 1) % 25 == 0:
            print(f"{part}: {num + 1}/{len(patients)} patients", flush=True)
    X.flush()
    Y.flush()


def rows(folder, name):
    with (folder/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def arrays(folder, part):
    return tuple(np.load(folder/f"{part}_{kind}.npy", mmap_mode="r", allow_pickle=False)
                 for kind in ("images", "masks"))


def check(folder):
    people = rows(folder, "patients.csv")
    table = rows(folder, "manifest.csv")
    if len(people) != 500 or len({r["patient_id"] for r in people}) != 500 or len(table) != 2000:
        raise ValueError("환자 또는 프레임 수 오류. 환자 중복 여부를 확인하세요.")
    for part, count in COUNTS.items():
        ids = [r["patient_id"] for r in people if r["split"] == part]
        records = [r for r in table if r["split"] == part]
        n = 4 * count
        if len(ids) != count or len(records) != n:
            raise ValueError(f"{part} 분할 크기 오류")
        X, Y = arrays(folder, part)
        if (X.shape != (n, 1, SIZE, SIZE) or Y.shape != (n, SIZE, SIZE)
                or X.dtype != np.float32 or Y.dtype != np.uint8):
            raise ValueError(f"{part} 배열 크기 또는 자료형 오류")
        for i, r in enumerate(records):
            if (int(r["index"]) != i or r["patient_id"] != ids[i//4]
                    or (r["view"], r["phase"]) != VIEWS[i%4]):
                raise ValueError(f"{part} 환자 또는 프레임 연결 오류: {i}")
            x, y = X[i, 0], Y[i]
            if not (0 <= x.min() <= x.max() <= 1 and y.max() == 1 and y.min() == 0
                    and int(y.sum()) == int(r["lv_pixels"])):
                raise ValueError(f"{part} 영상 범위 또는 마스크 오류: {r['image']}")
            h, w, top, left = geometry(int(r["height"]), int(r["width"]))
            for a in (x, y):
                if (a[:top].any() or a[top+h:].any() or a[:, :left].any() or a[:, left+w:].any()):
                    raise ValueError(f"패딩 오류: {r['image']}")
        print(f"{part} OK: {count} patients, {n} images, X {X.shape}, Y {Y.shape}")
    print("Patient overlap: 0 | Augmentation: OFF")


def preview(folder, pid):
    selected = [r for r in rows(folder, "manifest.csv") if r["patient_id"] == pid]
    if len(selected) != 4 or not pid.startswith("patient") or not pid[7:].isdigit():
        raise ValueError(f"환자 ID를 확인하세요: {pid}")
    part = selected[0]["split"]
    xs, ys = arrays(folder, part)
    canvas = np.full((48 + 4*264, 936, 3), 24, np.uint8)
    def label(text, x, y):
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (232, 238, 244), 1, cv2.LINE_AA)
    for pos, name in zip((10, 140, 404, 668), (pid, "Input + padding", "LV mask", "Ground truth overlay")):
        label(name, pos, 30)
    for j, r in enumerate(selected):
        i = int(r["index"])
        top = 48 + 264*j
        label(r["view"] + " / " + r["phase"], 10, top + 130)
        img = cv2.cvtColor(np.rint(xs[i, 0]*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        y = ys[i]
        overlay = img.copy()
        overlay[y==1] = 0.65 * img[y==1] + 0.35 * np.array([160, 244, 10])
        edges, _ = cv2.findContours(y.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, edges, -1, (150, 255, 30), 1, cv2.LINE_AA)
        for x, panel in zip((140, 404, 668), (img, y[...,None]*255, overlay)):
            canvas[top:top+256, x:x+256] = panel
    target = folder / f"preview_{pid}.png"
    if not cv2.imwrite(str(target), canvas):
        raise OSError(f"미리보기를 저장하지 못했습니다: {target}")
    return target.name


def build(root, out, test_file=None):
    if out.exists():
        raise FileExistsError(f"기존 결과를 보존합니다: {out}. 검사하려면 --check, 새로 만들려면 --out 새폴더")
    groups = split_patients(root, test_file)
    mode = "provided_test_ids" if test_file is not None else "random_patient_split"
    print(f"Split: {mode}, seed={SEED} | train 450, test 50 | no validation", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".camus-work-") as tmp:
        folder = Path(tmp)
        with (folder/"patients.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["patient_id", "split"])
            for part, people in groups.items():
                writer.writerows((pid, part) for pid in people)
        with (folder/"manifest.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["split", "index", "patient_id", "view", "phase", "image", "mask",
                             "height", "width", "spacing_x", "spacing_y", "resized_h", "resized_w",
                             "pad_top", "pad_left", "lv_pixels"])
            for part, people in groups.items():
                save_arrays(root, folder, part, people, writer)
        check(folder)
        name = preview(folder, groups["train"][0])
        info = dict(split_mode=mode, seed=SEED, patients=COUNTS, frames={"train":1800,"test":200},
                    patient_overlap=0, size=SIZE, mask_label=1, augmentation=False,
                    resize="preserve pixel aspect ratio, centered zero padding",
                    image="linear, per-frame min-max before padding, float32",
                    mask="nearest, LV cavity=1, other=0, uint8", preview=name)
        (folder/"summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        folder.rename(out)
    print(f"Done: {out}")
    print(f"Preview: {out / name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAMUS 원본 전체 전처리 및 검사")
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--test-ids", type=Path, help="환자 ID 50개, 한 줄에 하나")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--preview", metavar="PATIENT_ID")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    cv2.setNumThreads(1)
    if args.check:
        check(args.out)
    elif args.preview:
        print(args.out / preview(args.out, args.preview))
    else:
        build(args.data_dir, args.out, args.test_ids)
