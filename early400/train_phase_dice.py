"""CAMUS 기본 U-Net, ED 1.0 / ES 1.5. 검증 Dice만 비교하며 테스트 추론은 하지 않는다."""
from torch.nn import functional as F
from unet import dice_per_frame
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from prepare_split import (FOLDERS, GROUPS, COUNTS, RUN, SEED, checked, arrays,
                           csv_write, read_csv, require, fingerprint)
from unet import UNet, hard_dice, load_model, segmentation_loss

EPOCHS, BATCH, LR, MIN_LR, THRESHOLD = 30, 8, 3e-4, 1e-5, 0.5


def save(obj, path):
    temp = path.with_suffix(".pt.tmp")
    torch.save(obj, temp)
    temp.replace(path)


def dataset(folder, part):
    # 한 실험씩 RAM에 올려 WSL에서 작은 파일을 반복해서 읽지 않는다.
    x, y = arrays(folder, part, mmap=False)
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y).unsqueeze(1))


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


@torch.inference_mode()
def measure(net,data,device):
    net.eval()
    scores=[]
    total_loss=0.
    for x,y in DataLoader(data,batch_size=BATCH,shuffle=False):
        x,y=x.to(device),y.to(device)
        logits=net(x)
        loss=segmentation_loss(logits,y)
        require(torch.isfinite(loss).item(),"평가 중 비정상 손실")
        total_loss+=loss.item()*len(y)
        scores.extend(hard_dice(logits,y,THRESHOLD).cpu().tolist())
    require(len(scores)==len(data) and np.isfinite(scores).all(),"평가 영상 수 또는 점수 오류")
    return total_loss/len(data),float(np.mean(scores)),scores


def report(net,data,rows,device,path):
    loss,mean,scores=measure(net,data,device)
    require(len(rows)==len(scores),"평가 데이터와 명단 길이가 다릅니다.")
    frames=[dict(index=i,view_phase=r["view"]+"_"+r["phase"],dice=d,patient_id=r["patient_id"])
            for i,(r,d) in enumerate(zip(rows,scores))]
    csv_write(path,frames)
    stats={}
    for v,p in GROUPS:
        group=v+"_"+p
        stats[group]=float(np.mean([r["dice"] for r in frames if r["view_phase"]==group]))
    return dict(**stats,mean_dice=mean,loss=loss)


def phase_loss(logits, target, weight):
    z, y = logits.float(), target.float()
    bce = F.binary_cross_entropy_with_logits(z, y, reduction="none").mean((1,2,3))
    dice_loss = 1 - dice_per_frame(z.sigmoid(), y)
    return ((0.5*bce + 0.5*dice_loss)*weight).sum()/weight.sum()


def train_one(name,folder,out,initial,val,device,amp,patience,rows,es_weight):
    set_seed()
    out.mkdir(exist_ok=True)
    final,last=out/"model.pt",out/"last.pt"
    if final.is_file():
        require((out/"history.csv").is_file(), "완료 모델의 학습 기록이 없습니다.")
        return
    net=UNet()
    net.load_state_dict(initial)
    net.to(device)
    opt=torch.optim.Adam(net.parameters(),lr=LR,weight_decay=0)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS,eta_min=MIN_LR)
    scaler=torch.amp.GradScaler("cuda",enabled=amp)
    history=[]
    best, best_epoch, best_state=-1.,0,None
    if last.is_file():
        ckpt=torch.load(last,map_location="cpu",weights_only=True)
        net.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        schedule.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        history,best_state=ckpt["history"],ckpt["best_state"]
        best,best_epoch=history[-1]["best_val_dice"],history[-1]["best_epoch"]
        del ckpt
        print(f"{name}: {len(history)} epochs restored | best epoch {best_epoch}")
    base=dataset(folder,"train")
    require(len(base)==len(rows) and all(int(r["index"])==i and r["phase"] in ("ED","ES")
            for i,r in enumerate(rows)), "훈련 manifest 순서 오류")
    weights=torch.tensor([es_weight if r["phase"]=="ES" else 1. for r in rows])
    # 가중치도 같은 샘플에 넣어 셔플 후에도 영상과 시점이 일치한다.
    train=TensorDataset(*base.tensors, weights)
    for epoch in range(len(history)+1,EPOCHS+1):
        if len(history)-best_epoch>=patience:
            break
        start=time.perf_counter()
        net.train()
        # 각 실험에서 같은 에폭의 프레임 순서가 같고, 중단 후에도 그대로 재현된다.
        loader = DataLoader(train, batch_size=BATCH, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(SEED+epoch-1),
                            pin_memory=device.type == "cuda")
        lr = opt.param_groups[0]["lr"]
        sums = torch.zeros(2, device=device)
        for x,y,w in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, dtype=torch.float32, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = net(x)
            loss = phase_loss(logits, y, w.to(device)) if es_weight!=1 else segmentation_loss(logits,y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sums[0] += loss.detach()*len(x)
            sums[1] += hard_dice(logits, y, THRESHOLD).sum()
        mean_loss, mean_dice = (sums/len(train)).tolist()
        require(np.isfinite(mean_loss), f"{name} epoch {epoch}: 비정상 손실, 학습 중단")
        val_loss,val_dice,_=measure(net,val,device)
        schedule.step()
        if val_dice>best:
            best,best_epoch=val_dice,epoch
            # 완료된 에폭과 그 시점의 최고 가중치를 한 체크포인트에서 함께 복원한다.
            best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        stale=epoch-best_epoch
        history.append(dict(epoch=epoch,lr=lr,train_loss=mean_loss,train_dice=mean_dice,
                            val_loss=val_loss,val_dice=val_dice,best_epoch=best_epoch,
                            best_val_dice=best,wait=stale,seconds=round(time.perf_counter()-start,2)))
        save(dict(model=net.state_dict(),optimizer=opt.state_dict(),scheduler=schedule.state_dict(),
                  scaler=scaler.state_dict(),history=history,best_state=best_state),last)
        csv_write(out/"history.csv",history)
        print(f"{name} {epoch:02}/{EPOCHS} | train {mean_dice:.5f} | val {val_dice:.5f} | "
              f"best {best:.5f} (epoch {best_epoch}) | wait {stale}/{patience}",flush=True)
        if stale>=patience:
            print(f"{name}: early stopping at epoch {epoch}",flush=True)
            break
    require(best_state is not None,"최적 가중치가 없습니다.")
    csv_write(out/"history.csv",history)
    save(best_state,final)
    print(f"{name}: model.pt = epoch {best_epoch}, validation Dice {best:.5f}",flush=True)


DEFAULT_LOSS = "0.5 BCEWithLogits + 0.5 soft Dice"


def training_config(selected, lr, amp, hashes, patience, weight_decay=0, loss=DEFAULT_LOSS):
    return dict(patients=COUNTS,epochs=EPOCHS,batch_size=BATCH,seed=SEED,optimizer="Adam",
                weight_decay=weight_decay,scheduler="CosineAnnealingLR",lr=lr,eta_min=MIN_LR,T_max=EPOCHS,
                loss=loss,threshold=THRESHOLD,base_channels=32,
                size=256,train_amp=amp,shuffle=True,early_stopping=True,monitor="val_dice",
                mode="max",min_delta=0.,patience=patience,experiments=selected,
                dataset_hashes=hashes,torch_version=str(torch.__version__))


PATIENCE=5

def reuse_control(old, expected, initial):
    try:
        cfg=json.loads((old/"config.json").read_text())
        if cfg!=expected:
            return False
        weights=torch.load(old/"initial.pt",map_location="cpu",weights_only=True)
        if set(weights)!=set(initial) or not all(torch.equal(weights[k],v) for k,v in initial.items()):
            return False
        row=next(r for r in read_csv(old/"validation.csv") if r["experiment"]=="baseline")
        return (old/"baseline/history.csv").is_file() and fingerprint(old/"baseline/model.pt")==row["model_sha256"]
    except (OSError,ValueError,RuntimeError,KeyError,StopIteration):
        return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    root=Path.cwd()/RUN
    out=root/"unet_runs"/"phase_dice_es15"
    old=root/"unet_runs"/"all"
    device=torch.device("cpu" if args.cpu else "cuda")
    amp=not args.cpu
    require(not amp or torch.cuda.is_available(),"CUDA 확인 필요. CPU 실행은 --cpu")
    parts,hashes=checked(root)
    folder=root/FOLDERS["baseline"]
    set_seed()
    initial=UNet().state_dict()
    expected=training_config(list(FOLDERS),LR,amp,hashes,PATIENCE)
    config=dict(expected,experiments=["baseline"],es_weights=[1.,1.5],ed_weight=1.,
                reuse_control=reuse_control(old,expected,initial))
    cfg=out/"config.json"
    if args.resume:
        require(cfg.is_file() and json.loads(cfg.read_text())==config,"학습 설정, 기존 모델 또는 데이터 변경")
        initial=torch.load(out/"initial.pt",map_location="cpu",weights_only=True)
    else:
        require(not out.exists(),f"실험 폴더가 이미 있습니다. --resume 사용: {out}")
        out.mkdir(parents=True)
        save(initial,out/"initial.pt")
        cfg.write_text(json.dumps(config,indent=2))
    val=dataset(folder,"val")
    records=[]
    for name,w in [("control",1.),("es15",1.5)]:
        dest=out/name
        dest.mkdir(exist_ok=True)
        if name=="control" and config["reuse_control"]:
            print("기존 all/baseline 모델 재사용",flush=True)
            source=old/"baseline"
        else:
            source=dest
            print(f"{name} | ED 1.0 ES {w} | {device}",flush=True)
            train_one(name,folder,dest,initial,val,device,amp,PATIENCE,parts["train"],w)
        end=read_csv(source/"history.csv")[-1]
        net=load_model(source/"model.pt",device)
        stats=report(net,val,parts["val"],device,dest/"val_dice.csv")
        del net
        stats.pop("loss",None)
        require(abs(stats["mean_dice"]-float(end["best_val_dice"]))<1e-6,"저장 모델 검증 Dice 불일치")
        for phase in ("ED","ES"):
            stats[phase+"_mean"]=(stats["2CH_"+phase]+stats["4CH_"+phase])/2
        records.append(dict(experiment=name,es_weight=w,best_epoch=end["best_epoch"],
                            **stats,model_path=str((source/"model.pt").relative_to(root))))
        csv_write(out/"validation.csv",records)
    comparison=[]
    print("Validation Dice | control -> ES 1.5")
    for key in ["mean_dice","ED_mean","ES_mean","2CH_ED","2CH_ES","4CH_ED","4CH_ES"]:
        a,b=[r[key] for r in records]
        delta=100*(b-a)
        print(f"{key:10} | {a:.6f} -> {b:.6f} | {delta:+.4f}%p")
        comparison.append(dict(metric=key,control=a,es15=b,delta_pp=delta))
    csv_write(out/"comparison.csv",comparison)
    print("Validation only.",out/"comparison.csv")


if __name__=="__main__":
    main()
