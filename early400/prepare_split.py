"""CAMUS 450/50 기준 데이터를 보존하고 별도 폴더에 400/50/50 실험을 준비한다."""
import argparse
import csv
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

SEED = 42
N = 256
FOLDERS = dict(baseline="camus_preprocessed", aug1="camus_aug1",
               aug2="camus_aug2_balanced", aug3="camus_aug3_balanced_sigma05")
GROUPS = (("2CH","ED"), ("2CH","ES"), ("4CH","ED"), ("4CH","ES"))
COUNTS = dict(train=400, val=50, test=50)
RUN = "camus_400_50_50"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_write(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def fingerprint(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def arrays(folder, part, mmap=True):
    return tuple(np.load(folder/f"{part}_{key}.npy", allow_pickle=False,
                         mmap_mode="r" if mmap else None) for key in ("images","masks"))


def validate_rows(rows, count):
    ids = {r["patient_id"] for r in rows}
    expected = {(p,v,s) for p in ids for v,s in GROUPS}
    require(len(ids)==count and all(p.strip() for p in ids) and len(rows)==4*count
            and {(r["patient_id"],r["view"],r["phase"]) for r in rows}==expected,
            "환자 수, ID 중복, 단면 또는 시점을 확인하세요.")
    require([int(r["index"]) for r in rows]==list(range(len(rows))), "배열 인덱스 오류")
    return ids


def validate_arrays(folder, part, rows):
    x,y = arrays(folder,part)
    n = len(rows)
    require(x.shape==(n,1,N,N) and x.dtype==np.float32 and
            y.shape==(n,N,N) and y.dtype==np.uint8, f"{folder}/{part} 배열 형식 오류")
    require(0<=x.min()<=x.max()<=1 and y.max()==1, "영상 또는 마스크 범위 오류")
    sizes = y.sum(axis=(1,2))
    require((sizes>0).all() and (sizes<N*N).all() and
            np.array_equal(sizes,[int(r["lv_pixels"]) for r in rows]), "마스크 면적 불일치")


def split_source(src):
    table = read_csv(src/"manifest.csv")
    require(len(table)==2000, "기존 450/50 베이스라인의 manifest.csv가 필요합니다.")
    require(not any(float(r.get(k,0))!=0 for r in table
                    for k in ("rotation_deg","bc_applied","blur_applied")), "증강 전 베이스라인을 사용하세요.")
    parts, ids = {}, {}
    for part,count in (("train",450),("test",50)):
        rows = sorted((r for r in table if r["split"]==part), key=lambda r:int(r["index"]))
        ids[part] = validate_rows(rows,count)
        validate_arrays(src,part,rows)
        parts[part] = rows
    require(ids["train"].isdisjoint(ids["test"]), "기존 훈련·테스트 환자 중복")
    if (src/"patients.csv").exists():
        people=read_csv(src/"patients.csv")
        require(len(people)==500 and {(r["patient_id"],r["split"]) for r in people}==
                {(p,s) for s,ps in ids.items() for p in ps}, "기존 patients.csv와 manifest.csv가 다릅니다.")
    val = set(random.Random(SEED).sample(sorted(ids["train"]),50))
    result = {}
    for part in COUNTS:
        old = "test" if part=="test" else "train"
        rows = [r for r in parts[old] if part=="test" or (r["patient_id"] in val)==(part=="val")]
        result[part] = [dict(r,source_split=old,source_index=int(r["index"]),split=part,index=i)
                        for i,r in enumerate(rows)]
        validate_rows(result[part],COUNTS[part])
    return result


def write_base(src, dest, parts):
    dest.mkdir()
    people = []
    for part,rows in parts.items():
        people += [dict(patient_id=p,split=part) for p in sorted({r["patient_id"] for r in rows})]
        inputs = arrays(src,rows[0]["source_split"])
        for key,a in zip(("images","masks"),inputs):
            b = np.lib.format.open_memmap(dest/f"{part}_{key}.npy",mode="w+",dtype=a.dtype,
                                          shape=(len(rows),*a.shape[1:]))
            for i,r in enumerate(rows):
                b[i] = a[r["source_index"]]
            b.flush()
            del b
    require(len({r["patient_id"] for r in people})==500, "분할 간 환자 중복")
    csv_write(dest/"patients.csv",people)
    csv_write(dest/"manifest.csv",sum(parts.values(),[]))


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
    # 각 단면/시점에서 400장 중 200장을 고정 추출한다.
    rng = random.Random(SEED)
    angles = [0.0] * len(rows)
    skipped = 0
    for group in GROUPS:
        candidates = [i for i, r in enumerate(rows) if (r["view"], r["phase"]) == group]
        rng.shuffle(candidates)
        selected = 0
        for i in candidates:
            if selected == 200:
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
        require(selected == 200, f"{group}: 좌심실 잘림 없이 회전 가능한 영상이 부족합니다.")
    return angles, skipped


def adjust(image, alpha, beta):
    # 배경과 패딩 등 입력이 정확히 0인 픽셀은 그대로 둔다.
    result = np.clip(np.float32(alpha) * image + np.float32(beta), 0.0, 1.0)
    result[image == 0] = 0
    return result


KERNEL_SIZE = (3,3)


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


def plan(rows,masks):
    angles,_ = angles_for(rows,masks)
    pick_bc,params,pick_blur,strength = [np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(4)]
    bc = np.zeros(len(rows),dtype=bool)
    sigmas = np.zeros(len(rows))
    for group in GROUPS:
        for rotated in (False,True):
            pool = [i for i,r in enumerate(rows) if (r["view"],r["phase"])==group
                    and (angles[i]!=0)==rotated]
            require(len(pool)==200, "회전 균등 배정 실패")
            bc[pick_bc.choice(pool,100,replace=False)] = True
            for on in (False,True):
                sub = [i for i in pool if bc[i]==on]
                sigmas[pick_blur.choice(sub,50,replace=False)] = strength.uniform(.5,1.,50).round(7)
    return [(angle,int(on),round(float(params.uniform(.8,1.2)),7) if on else 1.,
             round(float(params.uniform(-.1,.1)),7) if on else 0.,float(sigma))
            for angle,on,sigma in zip(angles,bc,sigmas)]


def check_balance(rows,stage):
    flags=("rotation","brightness_contrast","gaussian_blur")[:stage]
    counts=Counter()
    for r in rows:
        angle=float(r["rotation_deg"])
        bc=int(r["bc_applied"])
        sigma=float(r["blur_sigma"])
        a,b=float(r["contrast_alpha"]),float(r["brightness_beta"])
        require(abs(angle)<=15 and bc in (0,1) and .8<=a<=1.2 and -.1<=b<=.1 and
                (bc or (a,b)==(1.,0.)) and (sigma==0 or .5<=sigma<=1)
                and int(r["blur_applied"])==int(sigma>0), "증강 파라미터 오류")
        combo=(int(angle!=0),bc,int(sigma>0))
        require(not any(combo[stage:]),"증강 단계 오류")
        counts[combo[:stage],(r["view"],r["phase"])] += 1
    require(len(counts)==4*2**stage and set(counts.values())=={400//2**stage},"증강 균형 오류")
    result=[]
    for key in sorted({k for k,g in counts}):
        cells={v+"_"+p:counts[key,(v,p)] for v,p in GROUPS}
        result.append(dict(zip(flags,key),**cells,total=sum(cells.values())))
    return result


def augment(root,rows):
    x,y=arrays(root/FOLDERS["baseline"],"train")
    choices=plan(rows,y)
    for stage,name in enumerate(("aug1","aug2","aug3"),1):
        dest=root/FOLDERS[name]
        dest.mkdir()
        xx=np.lib.format.open_memmap(dest/"train_images.npy",mode="w+",shape=x.shape,dtype=x.dtype)
        yy=np.lib.format.open_memmap(dest/"train_masks.npy",mode="w+",shape=y.shape,dtype=y.dtype)
        table=[]
        for i,(r,(angle,on,a,b,sigma)) in enumerate(zip(rows,choices)):
            if stage==1:
                on,a,b=0,1.,0.
            if stage<3:
                sigma=0.
            im,mask=rotate(x[i,0],y[i],angle)
            row=dict(r,source_lv_pixels=r["lv_pixels"],lv_pixels=int(mask.sum()),rotation_deg=angle,
                     bc_applied=on,contrast_alpha=a,brightness_beta=b,blur_applied=int(sigma>0),
                     blur_sigma=sigma,blur_kernel="3x3" if sigma else "")
            xx[i,0]=blur(adjust(im,a,b) if on else im,row,sigma)
            yy[i]=mask
            table.append(row)
        xx.flush()
        yy.flush()
        del xx,yy
        csv_write(dest/"manifest.csv",table)
        csv_write(dest/"balance.csv",check_balance(table,stage))
        print(f"{name}: {2**stage} combinations x {1600//2**stage} frames",flush=True)


def audit(root):
    base=root/FOLDERS["baseline"]
    table=read_csv(base/"manifest.csv")
    require(len(table)==2000,"기준 데이터 수 오류")
    parts,people,digests={},{},{}
    for part,count in COUNTS.items():
        rows=[r for r in table if r["split"]==part]
        ids=validate_rows(rows,count)
        require(not ids.intersection(people),"훈련·검증·테스트 환자 중복")
        people.update(dict.fromkeys(ids,part))
        validate_arrays(base,part,rows)
        parts[part]=rows
    p=read_csv(base/"patients.csv")
    require(len(p)==500 and {r["patient_id"]:r["split"] for r in p}==people,"환자 명단 오류")
    for stage,(name,folder) in enumerate(FOLDERS.items()):
        d=root/folder
        if stage:
            rows=read_csv(d/"manifest.csv")
            require(len(rows)==1600 and all(r["split"]=="train" for r in rows),"증강 데이터 분할 오류")
            require(all(all(r[k]==q[k] for k in ("patient_id","view","phase","index","source_index"))
                        for r,q in zip(rows,parts["train"])), "훈련 데이터 순서 오류")
            check_balance(rows,stage)
            validate_arrays(d,"train",rows)
            if stage>1:
                require(all(all(r[k]==q[k] for k in (["rotation_deg"] if stage==2 else
                    ["rotation_deg","bc_applied","contrast_alpha","brightness_beta"]))
                    for r,q in zip(rows,previous)),"단계별 공통 증강 설정 불일치")
            previous=rows
        digests[name]={"manifest":fingerprint(d/"manifest.csv")}
        for part in (["train"] if stage else COUNTS):
            digests[name][part]=[hashlib.sha256(memoryview(a)).hexdigest() for a in arrays(d,part)]
        if stage>1:
            require(digests[name]["train"][1]==digests["aug1"]["train"][1],"증강 마스크 불일치")
    print("Train 400 (1600) | Val 50 (200) | Test 50 (200) | Patient overlap 0",flush=True)
    return parts,digests


def prepare(root):
    src=root/FOLDERS["baseline"]
    out=root/RUN
    require(not out.exists(), f"{out}이 이미 있습니다. 확인하려면 --check를 사용하세요.")
    parts=split_source(src)
    old=root/"unet_runs/all/config.json"
    if old.is_file():
        expected=json.loads(old.read_text(encoding="utf-8-sig")).get("dataset_hashes",{}).get("baseline",{})
        if expected.get("manifest"):
            require(expected["manifest"]==fingerprint(src/"manifest.csv"),"기존 학습 당시와 원본 manifest가 다릅니다.")
        if expected.get("test"):
            require(expected["test"]==[hashlib.sha256(memoryview(a)).hexdigest() for a in arrays(src,"test")],
                    "기존 학습 당시와 테스트 배열이 다릅니다.")
    print("Preparing 400/50/50 from baseline...",flush=True)
    with tempfile.TemporaryDirectory(dir=root,prefix=".split-") as tmp:
        work=Path(tmp)/RUN
        work.mkdir()
        (work/".gitignore").write_text("*\n")
        write_base(src,work/FOLDERS["baseline"],parts)
        augment(work,parts["train"])
        _,hashes=audit(work)
        for part in COUNTS:
            a=arrays(src,parts[part][0]["source_split"])
            for temp,original in zip(arrays(work/FOLDERS["baseline"],part),a):
                require(all(np.array_equal(temp[i],original[r["source_index"]]) for i,r in enumerate(parts[part])),
                        "기존 기준 영상 또는 마스크와 불일치")
        (work/"split.json").write_text(json.dumps(dict(seed=SEED,patients=COUNTS,dataset_hashes=hashes,
                            source_manifest=fingerprint(src/"manifest.csv")),indent=2))
        work.rename(out)
    print("Saved:",out)


def checked(root):
    cfg=json.loads((root/"split.json").read_text())
    parts,hashes=audit(root)
    require(cfg["dataset_hashes"]==hashes,"분할 후 데이터 파일이 바뀌었습니다.")
    return parts,hashes


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd(),help="기존 camus_preprocessed가 있는 경로")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    try:
        if args.check:
            checked(args.root/RUN)
        else:
            prepare(args.root)
    except (OSError,ValueError,KeyError) as e:
        raise SystemExit(f"준비 오류: {e}")
