"""CAMUS 개선 3. 사용법: python augment3_sigma05.py  /  python augment3_sigma05.py --check
기존 데이터에서 3열 프리뷰만 만들기: python augment3_sigma05.py --preview
camus_aug2_balanced에서 훈련 이미지만 선택해 고정 가우시안 블러를 적용한다.
의존성: NumPy, OpenCV. 원본 영상이나 이전 단계 파이썬 파일은 필요하지 않다.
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


KERNEL_SIZE = (3, 3)
SIGMA_RANGE = (0.5, 1.0)
BLUR_RATIO = 0.50
SEED = 42

BASE = Path(__file__).resolve().parent
SRC = BASE / "camus_aug2_balanced"
OUT = BASE / "camus_aug3_balanced_sigma05"
GROUPS = (("2CH", "ED"), ("2CH", "ES"), ("4CH", "ED"), ("4CH", "ES"))
N = 256
COUNTS = {"train": 1800, "test": 200}
COPIED = ("patients.csv", "train_masks.npy", "test_images.npy", "test_masks.npy")
EXTRA = ["blur_applied", "blur_sigma", "blur_kernel"]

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
    """개선 2가 사용한 하위 난수열 0, 1을 피하고 2, 3을 사용한다."""
    require(BLUR_RATIO == 0.5 and 0 < SIGMA_RANGE[0] <= SIGMA_RANGE[1], "비율/시그마 설정 오류")
    require(len(KERNEL_SIZE)==2 and all(k > 0 and k%2 for k in KERNEL_SIZE), "커널은 양의 홀수")
    pick, strength = np.random.SeedSequence(SEED).spawn(4)[2:]
    select = np.random.default_rng(pick)
    rng = np.random.default_rng(strength)
    sigmas = np.zeros(len(rows), dtype=np.float64)
    # 각 조합에서 112장은 56/56으로 나눈다. 113장이면 여분 한 장을
    # 서로 보완하는 두 조합에 교대로 할당해 8개 조합 모두 225장을 맞춘다.
    for j,key in enumerate(GROUPS):
        for rot in (0,1):
            for bc in (0,1):
                pool = [i for i,r in enumerate(rows)
                        if (r["view"],r["phase"]) == key and rotation(r) == rot
                        and int(r["bc_applied"]) == bc]
                large = int(bc == (rot ^ (j//2)))
                require(len(pool)==112 + large,
                        f"{key} 개선 2의 조합 수가 다릅니다. 먼저 augment2_balanced.py를 실행하세요.")
                n = 56 + large * (rot ^ (j%2))
                chosen = select.choice(pool, size=n, replace=False)
                sigmas[chosen] = np.round(rng.uniform(*SIGMA_RANGE,size=n),7)
    return sigmas


def padding_mask(row):
    # 전처리 단계의 사각형에 개선 1의 회전을 재현해 패딩 위치만 구한다.
    # 실제 입력 영상에는 회전을 다시 적용하지 않는다.
    h,w,t,l = (int(row[k]) for k in ("resized_h","resized_w","pad_top","pad_left"))
    require(0 < h <= N and 0 < w <= N and t == (N-h)//2 and l == (N-w)//2,
            f"패딩 정보 오류: {row['image']}")
    valid = np.zeros((N,N), np.float32)
    valid[t:t+h,l:l+w] = 1
    angle = float(row["rotation_deg"])
    if angle:
        mat = cv2.getRotationMatrix2D(((N-1)/2,(N-1)/2),angle,1.0)
        valid = cv2.warpAffine(valid,mat,(N,N),flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return valid == 0


def blur(image, row, sigma):
    if sigma == 0:
        return image
    result = cv2.GaussianBlur(image, KERNEL_SIZE, sigmaX=float(sigma), sigmaY=float(sigma),
                              borderType=cv2.BORDER_REFLECT_101)
    result[padding_mask(row)] = 0
    return np.clip(result,0,1)


def generate(src, folder, parts):
    x, _ = arrays(src,"train")
    out = np.lib.format.open_memmap(folder/"train_images.npy", mode="w+",
                                    dtype=x.dtype, shape=x.shape)
    sigmas = plan(parts["train"])
    with (folder/"manifest.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(parts["train"][0])+EXTRA)
        writer.writeheader()
        for part, rows in parts.items():
            for i,r in enumerate(rows):
                sigma = float(sigmas[i]) if part == "train" else 0.0
                if part == "train":
                    out[i,0] = blur(x[i,0],r,sigma)
                    if (i+1)%300==0:
                        print(f"Train: {i+1}/1800",flush=True)
                kernel = f"{KERNEL_SIZE[0]}x{KERNEL_SIZE[1]}" if sigma else ""
                writer.writerow(dict(r, blur_applied=int(sigma>0), blur_sigma=sigma, blur_kernel=kernel))
    out.flush()


def check(src,folder):
    before, after = metadata(src), metadata(folder)
    for name in COPIED:
        require(filecmp.cmp(src/name, folder/name, shallow=False), f"복사본 불일치: {name}")
    arrays(folder,"test")
    x,_ = arrays(src,"train")
    z,_ = arrays(folder,"train")
    sigmas = plan(before["train"])
    counts = {f"R{r}_BC{b}_G{g}":0 for r in (0,1) for b in (0,1) for g in (0,1)}
    by_group = {v+"_"+p:0 for v,p in GROUPS}
    for part, rows in after.items():
        for i,row in enumerate(rows):
            require(all(row[k]==v for k,v in before[part][i].items()), f"이전 기록 변경: {part} {i}")
            applied, sigma = int(row["blur_applied"]), float(row["blur_sigma"])
            expected = float(sigmas[i]) if part=="train" else 0.
            kernel = f"{KERNEL_SIZE[0]}x{KERNEL_SIZE[1]}" if expected else ""
            require(sigma==expected and applied==int(expected>0) and row["blur_kernel"]==kernel,
                    f"시그마 또는 적용 여부 불일치: {part} {i}")
            rot = int(float(row["rotation_deg"]) != 0)
            bc = int(row["bc_applied"])
            if part == "test":
                require(not (rot or bc or applied), f"테스트 증강 감지: {i}")
                continue
            im, actual = x[i,0], z[i,0]
            if applied:
                require(SIGMA_RANGE[0] <= sigma <= SIGMA_RANGE[1], f"시그마 범위 오류: {i}")
                require(np.allclose(actual,blur(im,row,sigma),rtol=1e-5,atol=1e-6),
                        f"블러 결과 불일치: {i}")
                require(not actual[padding_mask(row)].any(), f"패딩 오류: {i}")
                by_group[row["view"]+"_"+row["phase"]] += 1
            else:
                require(np.array_equal(actual,im), f"미선택 영상 변경: {i}")
            require(0<=actual.min() and actual.max()<=1.000001, f"픽셀 범위 오류: {i}")
            counts[f"R{rot}_BC{bc}_G{applied}"] += 1
    require(all(n==round(450*BLUR_RATIO) for n in by_group.values()), "단면별 블러 장수 불일치")
    balance_table(after["train"], 3)
    n = sum(by_group.values())
    print(f"Train OK: 1800 | blur: {n} | no blur: {1800-n} | all three: {counts['R1_BC1_G1']}")
    print("Train groups:", counts)
    print("Test OK: 200 unchanged | masks unchanged | patient overlap: 0")
    return counts, by_group


def preview(src,folder,filename="preview_aug3.png"):
    # 같은 픽셀 위치와 같은 명암 범위를 사용해 차이를 비교한다.
    rows = metadata(folder)["train"]
    old = metadata(src)["train"]
    require(all(r["image"] == q["image"] for r, q in zip(rows,old)), "개선 2와 3의 영상 순서가 다릅니다.")
    x,_ = arrays(src,"train")
    z,y = arrays(folder,"train")
    canvas = np.full((1150,1012,3),(29,25,21),np.uint8)
    def text(label,pos,top,color=(236,232,225)):
        cv2.putText(canvas,label,(pos,top),cv2.FONT_HERSHEY_SIMPLEX,.55,color,1,cv2.LINE_AA)
    def color(img):
        return cv2.cvtColor(np.rint(255*np.clip(img,0,1)).astype(np.uint8),cv2.COLOR_GRAY2BGR)
    for left,title in zip((14,194,466,738),
                          ("Frame","Aug 2 / Before blur","Aug 3 / After blur","Aug 3 + LV mask")):
        text(title,left,33)
    for j,key in enumerate(GROUPS):
        pool = [i for i,r in enumerate(rows) if (r["view"],r["phase"])==key and int(r["blur_applied"])]
        target = SIGMA_RANGE[0]+(SIGMA_RANGE[1]-SIGMA_RANGE[0])*(j+1)/4
        i = min(pool,key=lambda k:abs(float(rows[k]["blur_sigma"])-target))
        r = rows[i]
        top = 54 + 274*j
        text(r["patient_id"],14,top+67)
        text(" / ".join(key),14,top+94)
        text(f"sigma {float(r['blur_sigma']):.3f} px",14,top+133,(161,249,65))
        text(f"rot {float(r['rotation_deg']):+.1f} deg",14,top+160)
        text("B/C "+("on" if int(r["bc_applied"]) else "off"),14,top+187)
        image = color(z[i,0])
        overlay = image.copy()
        edges,_ = cv2.findContours(y[i].copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay,edges,-1,(161,249,65),1,cv2.LINE_AA)
        for left,panel in zip((194,466,738),(color(x[i,0]),image,overlay)):
            canvas[top:top+N,left:left+N] = panel
    require(cv2.imwrite(str(folder/filename),canvas),"미리보기 저장 실패")


def build(src,out):
    require(not out.exists(),f"기존 결과를 보존합니다: {out}. 재검사하려면 --check 를 사용하세요.")
    require((src/"summary.json").is_file(), f"개선 2 폴더를 확인하세요: {src}")
    info = json.loads((src/"summary.json").read_text(encoding="utf-8-sig"))
    require(info.get("experiment")=="aug2" and info.get("balanced") is True, "camus_aug2_balanced 폴더가 필요합니다.")
    parts = metadata(src)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".aug3-") as tmp:
        folder=Path(tmp)
        for name in COPIED:
            shutil.copyfile(src/name,folder/name)
        generate(src,folder,parts)
        groups,by_group=check(src,folder)
        balance_table(metadata(folder)["train"], 3, folder)
        preview(src,folder)
        info.update(experiment="aug3", balanced=True, allocation="8 combinations x 225",source=src.name,preview="preview_aug3.png",
                    augmentation=True,test_augmentation=False,train_groups=groups,
                    train_groups_key="R=rotation, BC=brightness+contrast, G=Gaussian blur; 1=on, 0=off",
                    train_blur=dict(kernel=KERNEL_SIZE,sigma_range_px=SIGMA_RANGE,ratio=BLUR_RATIO,
                    seed=SEED,seed_children=[2,3],blurred=sum(by_group.values()),by_group=by_group,
                    selection="balanced by rotation and brightness/contrast status, view and phase; random selection within strata",fixed_across_epochs=True,
                    border="reflect101, reset geometric padding to zero"))
        (folder/"summary.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
        folder.rename(out)
    print("Done:",out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CAMUS 개선 3: 가우시안 블러")
    parser.add_argument("--src",type=Path,default=SRC)
    parser.add_argument("--out",type=Path,default=OUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--preview",action="store_true",help="데이터셋 재생성 없이 3열 프리뷰만 저장")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.preview:
        src, out = args.src.resolve(), args.out.resolve()
        for folder in (src, out):
            require((folder/"manifest.csv").is_file(), f"데이터 폴더를 확인하세요: {folder}")
        name = "preview_aug3_clean.png"
        preview(src,out,name)
        print("Preview saved:", out/name)
    elif args.check:
        check(args.src.resolve(),args.out.resolve())
    else:
        build(args.src.resolve(),args.out.resolve())
