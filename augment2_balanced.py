"""CAMUS 균등 할당 개선 2. python augment2_balanced.py [--check]
camus_aug1의 회전 결과를 보존하고 훈련 영상에만 밝기와 대비를 추가한다.
NumPy와 OpenCV가 필요하다. 생성된 데이터에 회전이나 명암 증강을 다시 적용하지 않는다.
"""
import argparse
import csv
import filecmp
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

# 실험 설정. 바꿔서 다시 실험할 때는 --out 다른폴더 로 지정한다.
BRIGHTNESS_RANGE = (-0.1, 0.1)
CONTRAST_RANGE = (0.8, 1.2)
AUGMENT_RATIO = 0.5
SEED = 42

BASE = Path(__file__).resolve().parent
SRC = BASE / "camus_aug1"
OUT = BASE / "camus_aug2_balanced"
GROUPS = (("2CH", "ED"), ("2CH", "ES"), ("4CH", "ED"), ("4CH", "ES"))
N = 256
COUNTS = {"train": 1800, "test": 200}
COPIED = ("patients.csv", "train_masks.npy", "test_images.npy", "test_masks.npy")
EXTRA = ["bc_applied", "contrast_alpha", "brightness_beta"]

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



def rotation(r):
    return int(float(r["rotation_deg"]) != 0)


def balance_table(rows, stage, save_to=None):
    """실제 배정된 플래그를 집계한다. 픽셀 변화 크기를 세는 값은 아니다."""
    from itertools import product
    keys = list(product((0,1), repeat=stage))
    matrix = {k: [0]*4 for k in keys}
    for row in rows:
        key = (rotation(row), int(row["bc_applied"]))
        if stage == 3:
            key += (int(row["blur_applied"]),)
        matrix[key][GROUPS.index((row["view"],row["phase"]))] += 1
    target = 1800 // len(keys)
    for key, cells in matrix.items():
        require(sum(cells)==target and max(cells)-min(cells)<=1,
                f"조합 할당 오류: {key}, {cells}. 기대 합계 {target}")
    for j in range(4):
        for factor in range(stage):
            require(sum(cells[j] for k,cells in matrix.items() if k[factor]) == 225,
                    f"단면/시점별 증강 비율 오류: {GROUPS[j]}")
    if save_to is not None:
        flags = ["rotation", "brightness_contrast", "gaussian_blur"][:stage]
        with (save_to/"balance.csv").open("w",encoding="utf-8",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(flags+[v+"_"+p for v,p in GROUPS]+["total"])
            for key,cells in matrix.items():
                writer.writerow([*key,*cells,sum(cells)])
    if save_to is None:
        print(f"Balanced: {len(keys)} combinations x {target} frames | per view/phase: {target//4} or {target//4+1}")


def plan(rows):
    """회전 때 사용한 Python random과 별도의 NumPy 난수열 사용."""
    require(AUGMENT_RATIO == 0.5, "균등 할당은 적용 비율 0.5로 고정됩니다.")
    require(0 < CONTRAST_RANGE[0] <= CONTRAST_RANGE[1], "대비 범위를 확인하세요.")
    require(BRIGHTNESS_RANGE[0] <= BRIGHTNESS_RANGE[1], "밝기 범위를 확인하세요.")
    selection_seed, parameter_seed = np.random.SeedSequence(SEED).spawn(2)
    selector = np.random.default_rng(selection_seed)
    params = np.random.default_rng(parameter_seed)
    chosen = np.zeros(len(rows), dtype=bool)
    # 225장씩인 회전·비회전 그룹 내부에서 각각 112장 또는 113장을 추출한다.
    # 단면/시점 4개 중 앞 2개와 뒤 2개에서 여분 한 장의 위치를 바꾼다.
    for j, key in enumerate(GROUPS):
        for rot in (0,1):
            pool = [i for i,r in enumerate(rows)
                    if (r["view"],r["phase"]) == key and rotation(r) == rot]
            require(len(pool)==225, f"개선 1의 {key}, 회전={rot} 그룹이 225장이 아닙니다.")
            k = 112 + int(rot != j//2)
            chosen[selector.choice(pool, size=k, replace=False)] = True
    result = []
    for selected in chosen:
        if selected:
            alpha = round(float(params.uniform(*CONTRAST_RANGE)), 7)
            beta = round(float(params.uniform(*BRIGHTNESS_RANGE)), 7)
            result.append((1, alpha, beta))
        else:
            result.append((0, 1.0, 0.0))
    return result


def adjust(image, alpha, beta):
    # 배경과 패딩 등 입력이 정확히 0인 픽셀은 그대로 둔다.
    result = np.clip(np.float32(alpha) * image + np.float32(beta), 0.0, 1.0)
    result[image == 0] = 0
    return result


def generate(src, folder, parts):
    x, _ = arrays(src, "train")
    target = np.lib.format.open_memmap(folder/"train_images.npy", mode="w+",
                                      dtype=np.float32, shape=x.shape)
    settings = plan(parts["train"])
    with (folder/"manifest.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(parts["train"][0]) + EXTRA
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for part, rows in parts.items():
            for i, row in enumerate(rows):
                on, a, b = settings[i] if part == "train" else (0, 1.0, 0.0)
                if part == "train":
                    target[i,0] = adjust(x[i,0], a, b) if on else x[i,0]
                    if (i+1) % 300 == 0:
                        print(f"Train: {i+1}/1800", flush=True)
                writer.writerow(dict(row, bc_applied=on, contrast_alpha=a, brightness_beta=b))
    target.flush()


def check(src, folder):
    old, new = metadata(src), metadata(folder)
    for name in COPIED:
        require(filecmp.cmp(src/name, folder/name, shallow=False), f"원본과 다름: {name}")
    arrays(folder, "test")
    x,_ = arrays(src, "train")
    z,_ = arrays(folder, "train")
    counts = {"original":0, "rotation_only":0, "brightness_contrast_only":0, "both":0}
    settings = plan(old["train"])
    for part, rows in new.items():
        for i, r in enumerate(rows):
            require(all(r[k] == v for k,v in old[part][i].items()), f"{part} {i} 기존 정보 변경")
            on, a, b = int(r["bc_applied"]), float(r["contrast_alpha"]), float(r["brightness_beta"])
            if part == "test":
                require((on,a,b)==(0,1.,0.) and float(r["rotation_deg"])==0, "테스트 증강 오류")
                continue
            require((on,a,b) == settings[i], f"증강 설정 불일치: {i}")
            im, out = x[i,0], z[i,0]
            expected = adjust(im,a,b) if on else im
            require(np.array_equal(expected,out) and 0 <= out.min() and out.max() <= 1.000001,
                    f"픽셀 검사 실패: {i}")
            require(not out[im == 0].any(), f"검은 배경 변경: {i}")
            angle = float(r["rotation_deg"])
            require(-15 <= angle <= 15, f"회전 각도 오류: {i}")
            if angle:
                key = "both" if on else "rotation_only"
            else:
                key = "brightness_contrast_only" if on else "original"
            counts[key] += 1
    require(counts["rotation_only"] + counts["both"] == 900, "개선 1의 회전 장수 확인 필요")
    total = counts["brightness_contrast_only"] + counts["both"]
    balance_table(new["train"], 2)
    print(f"Train OK: 1800 | brightness + contrast: {total} | rotation retained: 900")
    print("Test OK: 200 unchanged | masks unchanged | patient overlap: 0")
    print("Train groups:", counts)
    return counts


def preview(src, folder):
    rows = metadata(folder)["train"]
    x, _ = arrays(src,"train")
    z, y = arrays(folder,"train")
    canvas = np.full((1152, 1020, 3), (27,24,20), dtype=np.uint8)
    def text(label, col, top, color=(240,235,230)):
        cv2.putText(canvas, label, (col,top), cv2.FONT_HERSHEY_SIMPLEX, .56, color, 1, cv2.LINE_AA)
    def color(img):
        return cv2.cvtColor(np.rint(255 * np.clip(img,0,1)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for col,title in zip((18,210,478,746), ("Frame","Aug 1","Aug 2","Aug 2 + LV mask")):
        text(title,col,34)
    for j,key in enumerate(GROUPS):
        pool = [i for i,r in enumerate(rows) if (r["view"],r["phase"]) == key and int(r["bc_applied"])]
        # 각 조합에서 밝아지는 사례와 어두워지는 사례를 번갈아 선택한다.
        i = max(pool, key=lambda k: (1 if j%2==0 else -1) *
                (float(rows[k]["brightness_beta"]) + 0.35*(float(rows[k]["contrast_alpha"])-1)))
        r = rows[i]
        top=54+j*274
        text(r["patient_id"],18,top+65)
        text(" / ".join(key),18,top+93)
        text(f"rot: {float(r['rotation_deg']):+.2f} deg",18,top+127)
        text(f"alpha: {float(r['contrast_alpha']):.3f}",18,top+155,(160,250,30))
        text(f"beta: {float(r['brightness_beta']):+.3f}",18,top+183,(160,250,30))
        after=color(z[i,0])
        overlay=after.copy()
        edges,_=cv2.findContours(y[i].copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay,edges,-1,(160,250,30),1,cv2.LINE_AA)
        for col,img in zip((210,478,746),(color(x[i,0]),after,overlay)):
            canvas[top:top+N,col:col+N] = img
    require(cv2.imwrite(str(folder/"preview_aug2.png"),canvas),"미리보기 저장 실패")


def build(src, out):
    require(not out.exists(), f"기존 결과를 보존합니다: {out}. 확인하려면 --check 를 사용하세요.")
    require((src/"summary.json").is_file(), f"{src} 폴더가 없습니다. 먼저 python augment1.py 를 실행하세요.")
    info = json.loads((src/"summary.json").read_text(encoding="utf-8-sig"))
    require(info.get("experiment")=="aug1", "camus_aug1 폴더를 입력으로 지정하세요.")
    parts = metadata(src)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".aug2-") as tmp:
        folder = Path(tmp)
        for name in COPIED:
            shutil.copyfile(src/name, folder/name)
        generate(src, folder, parts)
        counts = check(src,folder)
        balance_table(metadata(folder)["train"], 2, folder)
        preview(src,folder)
        info.update(experiment="aug2", balanced=True, allocation="4 combinations x 450", source=src.name, preview="preview_aug2.png",
                    augmentation=True, test_augmentation=False, train_groups=counts,
                    train_brightness_contrast=dict(seed=SEED, ratio=AUGMENT_RATIO,
                    contrast_alpha=CONTRAST_RANGE, brightness_beta=BRIGHTNESS_RANGE,
                    formula="clip(alpha * x + beta, 0, 1) where x > 0; zero stays zero",
                    selection="balanced by rotation status, view and phase; random selection within strata",
                    fixed_across_epochs=True))
        (folder/"summary.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        folder.rename(out)
    print("Done:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAMUS 균등 할당 개선 2: 밝기와 대비")
    parser.add_argument("--src",type=Path,default=SRC)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.check:
        check(args.src.resolve(),args.out.resolve())
    else:
        build(args.src.resolve(),args.out.resolve())
