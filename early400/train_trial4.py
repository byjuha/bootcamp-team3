"""CAMUS 검증 Dice 기반 조기 종료. 4차 실험. Baseline과 Aug2에서 초기 학습률만 비교한다."""
import argparse
import json
from pathlib import Path

import torch

from prepare_split import FOLDERS, RUN, checked, csv_write, read_csv, require
from train_early import LR, dataset, report, save, set_seed, train_one, training_config
from prepare_split import fingerprint
from unet import UNet, load_model

PATIENCE = 10
LOW = 1e-4
METRICS = ("mean_dice","2CH_ED","2CH_ES","4CH_ED","4CH_ES","ES_mean")


def config(name, lr, amp, hashes):
    return training_config([name], lr, amp, hashes, PATIENCE)


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def reusable(old, expected, initial):
    try:
        if read_json(old/"config.json") != expected:
            return False
        params=torch.load(old/"initial.pt",map_location="cpu",weights_only=True)
        if params.keys()!=initial.keys() or not all(torch.equal(v,params[k]) for k,v in initial.items()):
            return False
        row=read_csv(old/"validation.csv")[0]
        return row["experiment"]=="aug2" and fingerprint(old/"aug2/model.pt")==row["model_sha256"] and (old/"aug2/history.csv").is_file()
    except (OSError,ValueError,KeyError,IndexError,RuntimeError,EOFError):
        return False


def compare(records):
    by={(r["experiment"],r["initial_lr"]):r for r in records}
    rows=[]
    for name in ("baseline","aug2"):
        if (name,LOW) not in by or (name,LR) not in by:
            continue
        a,b=by[name,LR],by[name,LOW]
        for key in METRICS:
            delta=100*(b[key]-a[key])
            rows.append(dict(experiment=name,metric=key,lr_0p0003=a[key],lr_0p0001=b[key],delta_pp=delta))
            print(f"{name:9} {key:10} | {a[key]:.6f} -> {b[key]:.6f} | {delta:+.4f}%p")
    return rows


def run(args):
    root=args.root/RUN
    out=root/"unet_runs"/"trial4_lr"
    device=torch.device("cpu" if args.cpu else "cuda")
    amp=device.type=="cuda"
    require(not amp or torch.cuda.is_available(),"CUDA를 찾지 못했습니다. WSL 가상환경을 확인하세요.")
    print("Device:",torch.cuda.get_device_name(0) if amp else "CPU",flush=True)
    parts,hashes=checked(root)
    set_seed()
    initial=UNet().state_dict()
    old=root/"unet_runs"/"aug2"
    expected=config("aug2",LR,amp,hashes)
    settings=dict(control=expected,low_lr=LOW,models=["baseline","aug2"])
    if args.resume:
        require(read_json(out/"config.json")==settings,"실험 설정 또는 데이터가 변경됐습니다.")
        initial=torch.load(out/"initial.pt",map_location="cpu",weights_only=True)
    else:
        require(not out.exists(),f"{out}이 이미 있습니다. 이어서 실행하려면 --resume을 붙이세요.")
        out.mkdir(parents=True)
        save(initial,out/"initial.pt")
        (out/"config.json").write_text(json.dumps(settings,indent=2))
    val=dataset(root/FOLDERS["baseline"],"val")
    records=[]
    for name in ("aug2","baseline"):
        for rate in (LR,LOW):
            label=f"{name}_lr{rate:.4f}".replace(".","p")
            dest=out/label
            if not dest.exists() and name=="aug2" and rate==LR and reusable(old,expected,initial):
                print("Aug2 1차 모델 재사용: 설정, 초기값, 저장 가중치 체크섬 일치.",flush=True)
                dest.mkdir()
                save(torch.load(old/"aug2/model.pt",map_location="cpu",weights_only=True),dest/"model.pt")
                csv_write(dest/"history.csv",read_csv(old/"aug2/history.csv"))
                (dest/"reused.txt").write_text("unet_runs/aug2/aug2/model.pt")
            print(f"\n{label} | LR={rate} | patience={PATIENCE}",flush=True)
            train_one(label,root/FOLDERS[name],dest,initial,val,device,amp,PATIENCE,rate)
            history=read_csv(dest/"history.csv")
            best=history[-1]
            net=load_model(dest/"model.pt",device)
            stats=report(net,val,parts["val"],device,dest/"val_dice.csv")
            del net
            require(abs(stats["mean_dice"]-float(best["best_val_dice"]))<1e-6,"저장 모델의 검증 Dice가 다릅니다.")
            records.append(dict(experiment=name,initial_lr=rate,epochs_run=len(history),
                best_epoch=best["best_epoch"],**stats,ES_mean=(stats["2CH_ES"]+stats["4CH_ES"])/2,
                source="trial1" if (dest/"reused.txt").exists() else "trial4",folder=label))
            csv_write(out/"validation.csv",records)
    csv_write(out/"comparison.csv",compare(records))
    print("검증 완료 · 테스트 미실시",out/"comparison.csv")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--cpu",action="store_true")
    try:
        run(parser.parse_args())
    except (OSError,ValueError,KeyError) as e:
        raise SystemExit(f"실행 오류: {e}")
