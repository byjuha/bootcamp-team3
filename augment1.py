"""CAMUS 개선 1: 오프라인 회전 증강. python augment1.py [--check]
입력 camus_preprocessed, 출력 camus_aug1. NumPy와 OpenCV만 필요하다.
이미 저장된 이미지에 학습 중 추가 랜덤 회전을 적용하지 않는다.
"""
import argparse
import csv
import filecmp
import json
import random
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
SRC = BASE / "camus_preprocessed"
OUT = BASE / "camus_aug1"
GROUPS = (("2CH", "ED"), ("2CH", "ES"), ("4CH", "ED"), ("4CH", "ES"))
N = 256
COUNTS = {"train": 1800, "test": 200}
SEED = 42
COPIED = ("test_images.npy", "test_masks.npy", "patients.csv")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def metadata(folder):
    people = read_csv(folder / "patients.csv")
    ids = {r["patient_id"]: r["split"] for r in people}
    require(len(people) == len(ids) == 500, "환자 중복 또는 누락")
    table = read_csv(folder / "manifest.csv")
    require(len(table) == 2000, "프레임 수 오류")
    parts = {}
    for part, count in COUNTS.items():
        subset = sorted((r for r in table if r["split"] == part), key=lambda r: int(r["index"]))
        pids = [pid for pid, split in ids.items() if split == part]
        expected = {(pid, view, phase) for pid in pids for view, phase in GROUPS}
        keys = {(r["patient_id"], r["view"], r["phase"]) for r in subset}
        require(len(expected) == count == len(subset) and keys == expected,
                f"{part}: 환자, 단면 또는 시점 불일치")
        require(all(int(r["index"]) == i for i, r in enumerate(subset)), f"{part}: 배열 인덱스 오류")
        parts[part] = subset
    return parts


def arrays(folder, part):
    x, y = (np.load(folder / f"{part}_{key}.npy", mmap_mode="r", allow_pickle=False)
            for key in ("images", "masks"))
    n = COUNTS[part]
    require(x.shape == (n, 1, N, N) and x.dtype == np.float32, f"{part} 영상 형식 오류")
    require(y.shape == (n, N, N) and y.dtype == np.uint8, f"{part} 마스크 형식 오류")
    return x, y


def matrix(angle):
    return cv2.getRotationMatrix2D(((N-1)/2, (N-1)/2), angle, 1.0)


def rotate(x, y, angle):
    if angle == 0:
        return x, y
    m = matrix(angle)
    args = dict(dsize=(N, N), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (cv2.warpAffine(x, m, flags=cv2.INTER_LINEAR, **args),
            cv2.warpAffine(y, m, flags=cv2.INTER_NEAREST, **args))


def fits(mask, angle):
    # 좌심실 픽셀의 외곽까지 캔버스 안에 남는지 확인한다.
    hull = cv2.convexHull(cv2.findNonZero(mask))
    m = matrix(angle)
    pts = cv2.transform(hull.astype(np.float64), m)
    margin = (abs(m[0, 0]) + abs(m[0, 1]) - 1) / 2
    return pts.min() >= margin and pts.max() <= N - 1 - margin


def angles_for(rows, masks):
    # 각 단면/시점에서 450장 중 225장을 고정 추출한다.
    rng = random.Random(SEED)
    angles = [0.0] * len(rows)
    skipped = 0
    for group in GROUPS:
        candidates = [i for i, r in enumerate(rows) if (r["view"], r["phase"]) == group]
        rng.shuffle(candidates)
        selected = 0
        for i in candidates:
            if selected == 225:
                break
            mask = masks[i]
            require(mask.max() == 1, f"유효하지 않은 마스크: {i}")
            for _ in range(32):
                angle = round(rng.uniform(-15, 15), 6)
                if angle and fits(mask, angle):
                    angles[i] = angle
                    selected += 1
                    break
            else:
                skipped += 1
        require(selected == 225, f"{group}: 좌심실 잘림 없이 회전 가능한 영상이 부족합니다.")
    return angles, skipped


def make_training(src, folder, parts):
    x, y = arrays(src, "train")
    rows = parts["train"]
    angles, skipped = angles_for(rows, y)
    xx = np.lib.format.open_memmap(folder / "train_images.npy", mode="w+", dtype=x.dtype, shape=x.shape)
    yy = np.lib.format.open_memmap(folder / "train_masks.npy", mode="w+", dtype=y.dtype, shape=y.shape)
    with (folder / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        fields = list(rows[0]) + ["rotation_deg", "source_lv_pixels"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, r in enumerate(rows):
            xx[i, 0], yy[i] = rotate(x[i, 0], y[i], angles[i])
            writer.writerow(dict(r, rotation_deg=angles[i], source_lv_pixels=r["lv_pixels"],
                                 lv_pixels=int(yy[i].sum())))
            if (i+1) % 300 == 0:
                print(f"Train: {i+1}/1800", flush=True)
        for r in parts["test"]:
            writer.writerow(dict(r, rotation_deg=0.0, source_lv_pixels=r["lv_pixels"]))
    xx.flush()
    yy.flush()
    return skipped


def overlay(x, y):
    img = cv2.cvtColor(np.rint(255*x).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(y.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, (160, 250, 30), 1, cv2.LINE_AA)
    return img


def preview(src, folder):
    rows = metadata(folder)["train"]
    x, y = arrays(src, "train")
    xx, yy = arrays(folder, "train")
    canvas = np.full((1152, 1000, 3), (27, 24, 20), np.uint8)
    def label(text, a, b, color=(239, 233, 225)):
        cv2.putText(canvas, text, (a,b), cv2.FONT_HERSHEY_SIMPLEX, .56, color, 1, cv2.LINE_AA)
    for a, title in zip((18, 190, 458, 726), ("Frame", "Baseline + LV", "Rotated", "Rotated + LV")):
        label(title, a, 34)
    for j, key in enumerate(GROUPS):
        indices = [i for i, r in enumerate(rows) if (r["view"], r["phase"]) == key]
        i = max(indices, key=lambda k: (-1 if j%2 else 1)*float(rows[k]["rotation_deg"]))
        if float(rows[i]["rotation_deg"]) == 0:
            i = max(indices, key=lambda k: abs(float(rows[k]["rotation_deg"])))
        top = 54 + 274*j
        label(rows[i]["patient_id"], 18, top+97)
        label(" / ".join(key), 18, top+124)
        label(f"{float(rows[i]['rotation_deg']):+.2f} deg", 18, top+154, (160, 250, 30))
        panels = (overlay(x[i,0],y[i]), np.rint(255*xx[i,0,...,None]).astype(np.uint8),
                  overlay(xx[i,0], yy[i]))
        for a, img in zip((190,458,726), panels):
            canvas[top:top+N,a:a+N] = img
    require(cv2.imwrite(str(folder/"preview_rotation.png"), canvas), "미리보기 저장 실패")


def check(src, folder):
    old, new = metadata(src), metadata(folder)
    for name in COPIED:
        require(filecmp.cmp(src/name, folder/name, shallow=False), f"원본과 다름: {name}")
    for part in COUNTS:
        for r, q in zip(old[part], new[part]):
            require(all(q[k] == r[k] for k in r if k != "lv_pixels"), f"{part} 순서/정보 오류")
            if part == "test":
                require(float(q["rotation_deg"]) == 0, "테스트 회전 오류")
    x,y = arrays(src, "train")
    xx,yy = arrays(folder, "train")
    arrays(folder, "test")
    count = dict.fromkeys(GROUPS, 0)
    for i, r in enumerate(new["train"]):
        angle = float(r["rotation_deg"])
        require(-15 <= angle <= 15, f"각도 오류: {i}")
        if angle:
            count[r["view"],r["phase"]] += 1
            require(fits(y[i], angle), f"좌심실 경계 잘림: {i}")
        im, mask = rotate(x[i,0], y[i], angle)
        require(np.allclose(im, xx[i,0], atol=1e-6, rtol=1e-5) and np.array_equal(mask, yy[i]),
                f"영상/마스크 변환 불일치: {i}")
        require(0 <= xx[i].min() and xx[i].max() <= 1.000001 and yy[i].max() == 1
                and yy[i].min() == 0 and int(yy[i].sum()) == int(r["lv_pixels"]),
                f"저장 범위 오류: {i}")
    require(set(count.values()) == {225}, f"단면별 증강 장수 오류: {count}")
    print("Train OK: 450 patients | 900 unchanged + 900 rotated = 1800")
    print("Test OK: 50 patients | 200 unchanged | overlap 0")


def build(src, out):
    if out.exists():
        raise FileExistsError(f"기존 결과를 보존합니다: {out}. 재검사는 --check 옵션을 사용하세요.")
    if not (src / "manifest.csv").is_file():
        raise FileNotFoundError(f"베이스라인을 찾지 못했습니다: {src}")
    info = json.loads((src / "summary.json").read_text(encoding="utf-8-sig"))
    require(info.get("augmentation") is False, "증강 전 베이스라인 폴더를 지정하세요.")
    parts = metadata(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".aug1-") as tmp:
        folder = Path(tmp)
        for name in COPIED:
            shutil.copyfile(src/name, folder/name)
        skipped = make_training(src, folder, parts)
        check(src, folder)
        preview(src, folder)
        info.update(augmentation=True, experiment="aug1", preview="preview_rotation.png",
                    train_rotation=dict(seed=SEED, degrees=[-15,15], selected_per_view_phase=225,
                    rotated=900, unchanged=900, fixed_across_epochs=True, border_value=0,
                    image_interpolation="linear", mask_interpolation="nearest",
                    skipped_candidates=skipped, protect_lv=True),
                    test_augmentation=False, padding_metadata="before rotation")
        (folder/"summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        folder.rename(out)
    print("Done:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAMUS 개선 1: 훈련 영상 50% 고정 회전")
    parser.add_argument("--src", type=Path, default=SRC)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.check:
        check(args.src.resolve(), args.out.resolve())
    else:
        build(args.src.resolve(), args.out.resolve())
