"""CAMUS 검증 Dice 기반 조기 종료. 훈련과 테스트를 별도 명령으로 수행한다."""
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
def measure(net,data,device,loss_fn=segmentation_loss):
    net.eval()
    scores=[]
    total_loss=0.
    for x,y in DataLoader(data,batch_size=BATCH,shuffle=False):
        x,y=x.to(device),y.to(device)
        logits=net(x)
        loss=loss_fn(logits,y)
        require(torch.isfinite(loss).item(),"평가 중 비정상 손실")
        total_loss+=loss.item()*len(y)
        scores.extend(hard_dice(logits,y,THRESHOLD).cpu().tolist())
    require(len(scores)==len(data) and np.isfinite(scores).all(),"평가 영상 수 또는 점수 오류")
    return total_loss/len(data),float(np.mean(scores)),scores


def report(net,data,rows,device,path,loss_fn=segmentation_loss):
    loss,mean,scores=measure(net,data,device,loss_fn)
    require(len(rows)==len(scores),"평가 데이터와 명단 길이가 다릅니다.")
    frames=[dict(index=i,view_phase=r["view"]+"_"+r["phase"],dice=d,patient_id=r["patient_id"])
            for i,(r,d) in enumerate(zip(rows,scores))]
    csv_write(path,frames)
    stats={}
    for v,p in GROUPS:
        group=v+"_"+p
        stats[group]=float(np.mean([r["dice"] for r in frames if r["view_phase"]==group]))
    return dict(**stats,mean_dice=mean,loss=loss)


def train_one(name,folder,out,initial,val,device,amp,patience,initial_lr=LR,*,
              model_cls=UNet,weight_decay=0,loss_fn=segmentation_loss):
    set_seed()
    out.mkdir(exist_ok=True)
    final,last=out/"model.pt",out/"last.pt"
    if final.is_file():
        require((out/"history.csv").is_file(), "완료 모델의 학습 기록이 없습니다.")
        return
    net=model_cls()
    net.load_state_dict(initial)
    net.to(device)
    opt=torch.optim.Adam(net.parameters(),lr=initial_lr,weight_decay=weight_decay)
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
    train=dataset(folder,"train")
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
        for x,y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, dtype=torch.float32, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = net(x)
            loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sums[0] += loss.detach()*len(x)
            sums[1] += hard_dice(logits, y, THRESHOLD).sum()
        mean_loss, mean_dice = (sums/len(train)).tolist()
        require(np.isfinite(mean_loss), f"{name} epoch {epoch}: 비정상 손실, 학습 중단")
        val_loss,val_dice,_=measure(net,val,device,loss_fn)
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


def test_only(out,root,parts,device,selected,loss_fn=segmentation_loss):
    require((out/"validation.csv").is_file(),"먼저 학습과 검증을 모두 마치세요.")
    records=read_csv(out/"validation.csv")
    require([r["experiment"] for r in records]==selected,"검증한 모델 목록과 다릅니다.")
    for r in records:
        require(fingerprint(out/r["experiment"]/"model.pt")==r["model_sha256"],
                "검증 완료 후 모델 가중치가 바뀌었습니다.")
    comparison=out/"comparison.csv"
    if comparison.is_file():
        print("기존 테스트 결과를 유지합니다.",comparison)
        for row in read_csv(comparison):
            print(row["experiment"],row["mean_dice"])
        return
    test=dataset(root/FOLDERS["baseline"],"test")
    results=[]
    for r in records:
        name=r["experiment"]
        net=load_model(out/name/"model.pt",device)
        stats=report(net,test,parts["test"],device,out/name/"test_dice.csv",loss_fn)
        delta=stats["mean_dice"]-results[-1]["mean_dice"] if results else ""
        results.append(dict(experiment=name,best_epoch=r["best_epoch"],**stats,delta_vs_previous=delta))
        print(name,"test Dice", " | ".join(f"{k} {v:.5f}" for k,v in stats.items() if k!="loss"))
        del net
    csv_write(comparison,results)
    print("Saved:",comparison)


DEFAULT_LOSS = "0.5 BCEWithLogits + 0.5 soft Dice"


def training_config(selected, lr, amp, hashes, patience, weight_decay=0, loss=DEFAULT_LOSS):
    return dict(patients=COUNTS,epochs=EPOCHS,batch_size=BATCH,seed=SEED,optimizer="Adam",
                weight_decay=weight_decay,scheduler="CosineAnnealingLR",lr=lr,eta_min=MIN_LR,T_max=EPOCHS,
                loss=loss,threshold=THRESHOLD,base_channels=32,
                size=256,train_amp=amp,shuffle=True,early_stopping=True,monitor="val_dice",
                mode="max",min_delta=0.,patience=patience,experiments=selected,
                dataset_hashes=hashes,torch_version=str(torch.__version__))


def run(args, *, output_name=None, weight_decay=0, loss_fn=segmentation_loss,
        loss=DEFAULT_LOSS, comparison_file=None):
    root=args.root/RUN
    out=root/"unet_runs"/(output_name or args.experiment)
    selected=list(FOLDERS) if args.experiment=="all" else [args.experiment]
    device=torch.device("cuda" if not args.cpu and torch.cuda.is_available() else "cpu")
    amp=device.type=="cuda"
    require(amp or args.cpu,"CUDA를 찾을 수 없습니다. WSL의 venv를 확인하거나 --cpu를 사용하세요.")
    require(args.patience>=1,"patience는 1 이상이어야 합니다.")
    print("Device:",torch.cuda.get_device_name(0) if amp else "CPU",flush=True)
    parts,hashes=checked(root)
    config_path=out/"config.json"
    if args.test:
        require(config_path.exists(),"이 조건의 학습 기록이 없습니다.")
        cfg=json.loads(config_path.read_text())
        require(cfg["dataset_hashes"]==hashes and cfg["experiments"]==selected
                and cfg["threshold"]==THRESHOLD,"학습 시 사용한 데이터 또는 평가 설정과 다릅니다.")
        return test_only(out,root,parts,device,selected,loss_fn)
    set_seed()
    initial=UNet().state_dict()
    config=training_config(selected, LR, amp, hashes, args.patience, weight_decay, loss)
    control=root/"unet_runs"/"aug2"
    comparable=False
    if output_name and (control/"config.json").is_file() and (control/"initial.pt").is_file():
        prior=json.loads((control/"config.json").read_text(encoding="utf-8-sig"))
        comparable=prior==training_config(selected,LR,amp,hashes,args.patience)
        if comparable and not args.resume:
            initial=torch.load(control/"initial.pt",map_location="cpu",weights_only=True)
            print("1차 실험의 학습 전 초기 가중치를 사용합니다.")
    if args.resume:
        require(config_path.exists() and json.loads(config_path.read_text())==config,
                "재개할 학습이 없거나 설정이 바뀌었습니다.")
        if (out/"validation.csv").exists():
            print("이미 학습과 검증이 완료되었습니다.",out/"validation.csv")
            return
        initial=torch.load(out/"initial.pt",map_location="cpu",weights_only=True)
    else:
        require(not out.exists(),f"{out} 폴더가 있습니다. 중단된 학습은 --resume 으로 재개하세요.")
        out.mkdir(parents=True)
        save(initial,out/"initial.pt")
        config_path.write_text(json.dumps(config,indent=2))
    val=dataset(root/FOLDERS["baseline"],"val")
    results=[]
    for name in selected:
        dest=out/name
        train_one(name,root/FOLDERS[name],dest,initial,val,device,amp,args.patience,weight_decay=weight_decay,loss_fn=loss_fn)
        history=read_csv(dest/"history.csv")
        end=history[-1]
        net=load_model(dest/"model.pt",device)
        stats=report(net,val,parts["val"],device,dest/"val_dice.csv",loss_fn)
        del net
        require(abs(stats["mean_dice"]-float(end["best_val_dice"]))<1e-6,"저장한 모델의 검증 Dice 불일치")
        results.append(dict(experiment=name,epochs_run=len(history),best_epoch=end["best_epoch"],
                            **stats,model_sha256=fingerprint(dest/"model.pt")))
        csv_write(out/"validation_progress.csv",results)
    csv_write(out/"validation.csv",results)
    winner=max(results,key=lambda r:r["mean_dice"])
    print(f"Best validation: {winner['experiment']} | epoch {winner['best_epoch']} | Dice {winner['mean_dice']:.5f}")
    if comparable and comparison_file and (control/"validation.csv").is_file():
        old=read_csv(control/"validation.csv")[0]
        comparison=[]
        for metric in ("mean_dice","2CH_ED","2CH_ES","4CH_ED","4CH_ES","ES_mean"):
            def value(row):
                if metric=="ES_mean":
                    return (float(row["2CH_ES"])+float(row["4CH_ES"]))/2
                return float(row[metric])
            a,b=value(old),value(winner)
            comparison.append(dict(metric=metric,control=a,trial=b,delta_pp=100*(b-a)))
            print(f"{metric:10} | {a:.6f} -> {b:.6f} | {100*(b-a):+.4f}%p")
        csv_write(out/comparison_file,comparison)
    print("Validation complete. Test not evaluated.",out/"validation.csv")


def main(description=__doc__, **options):
    fixed=bool(options)
    parser=argparse.ArgumentParser(description=description)
    parser.add_argument("--root",type=Path,default=Path.cwd(),help="bootcamp 경로")
    parser.add_argument("--experiment",choices=["aug2"] if fixed else ["all",*FOLDERS],default="aug2" if fixed else "all")
    parser.add_argument("--patience",type=int,choices=[10] if fixed else None,default=10 if fixed else 5)
    parser.add_argument("--cpu",action="store_true")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--resume",action="store_true")
    mode.add_argument("--test",action="store_true")
    try:
        run(parser.parse_args(),**options)
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("GPU 메모리가 부족합니다. 다른 GPU 작업을 종료하고 --resume 으로 재개하세요.")
    except (OSError,ValueError,KeyError) as e:
        raise SystemExit(f"실행 오류: {e}")


if __name__=="__main__":
    main()
