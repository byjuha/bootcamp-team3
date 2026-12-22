"""CAMUS 6차. Attention U-Net만 4개 데이터셋에서 독립 학습하고 검증한다."""
import argparse
import json
from pathlib import Path

import torch

from prepare_split import FOLDERS, GROUPS, RUN, checked, csv_write, read_csv, require, fingerprint
from train_early import BATCH, LR, THRESHOLD, dataset, report, save, set_seed, train_one
from train_trial4 import METRICS, PATIENCE, config, read_json
from train_trial5 import AttentionUNet, load_attention_model
from unet import hard_dice


def run(args):
    root = args.root/RUN
    out = root/"unet_runs"/"trial6_attention_only"
    amp = not args.cpu
    device = torch.device("cuda" if amp else "cpu")
    require(not amp or torch.cuda.is_available(),"CUDA를 확인하세요. CPU 실행은 --cpu")
    print("Device:", torch.cuda.get_device_name(0) if amp else "CPU", flush=True)
    parts, hashes = checked(root)
    set_seed()
    template = AttentionUNet()
    initial = template.state_dict()
    total = sum(p.numel() for p in template.parameters())
    extra = sum(p.numel() for p in template.gates.parameters())
    print(f"Attention U-Net only | parameters {total:,} | gates {extra:,}")
    del template
    settings = dict(config("aug2",LR,amp,hashes), experiments=["baseline","aug1","aug2","aug3"],
                    architecture="AttentionUNet", attention_gates=4, parameters=total)
    if args.resume:
        require(read_json(out/"config.json")==settings, "재개할 설정이나 데이터가 다릅니다.")
        initial = torch.load(out/"initial.pt",map_location="cpu",weights_only=True)
    else:
        require(not out.exists(),f"{out}이 이미 있습니다. 이어서 실행하려면 --resume")
        out.mkdir(parents=True)
        save(initial,out/"initial.pt")
        (out/"config.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    val = dataset(root/FOLDERS["baseline"],"val")
    records, comparisons = [], []
    for index,name in enumerate(settings["experiments"],1):
        dest = out/name
        print(f"[{index}/4] Attention U-Net | {name} | lr {LR} | patience {PATIENCE}",flush=True)
        train_one(name,root/FOLDERS[name],dest,initial,val,device,amp,PATIENCE,LR,model_cls=AttentionUNet)
        history = read_csv(dest/"history.csv")
        best = history[-1]
        net = load_attention_model(dest/"model.pt",device)
        stats = report(net,val,parts["val"],device,dest/"val_dice.csv")
        del net
        require(abs(stats["mean_dice"]-float(best["best_val_dice"]))<1e-6,
                "저장 모델의 검증 Dice가 다릅니다.")
        stats["ES_mean"] = (stats["2CH_ES"]+stats["4CH_ES"])/2
        records.append(dict(experiment=name,epochs_run=len(history),best_epoch=best["best_epoch"],
                            **stats,model_sha256=fingerprint(dest/"model.pt")))
        csv_write(out/"validation.csv",records)
        for key in METRICS:
            base = records[0][key]
            delta = (stats[key]-base)*100
            comparisons.append(dict(dataset=name,metric=key,baseline=base,
                                    attention_dice=stats[key],delta_vs_baseline_pp=delta))
            print(f"{name} {key:10} | Dice {stats[key]:.6f} | vs baseline {delta:+.4f}%p")
        csv_write(out/"comparison.csv",comparisons)
    print("\nAttention U-Net | validation ranking")
    for i,r in enumerate(sorted(records,key=lambda row:row["mean_dice"], reverse=True),1):
        print(f"{i}. {r['experiment']:9} | epoch {r['best_epoch']} | Dice {r['mean_dice']:.6f}")
    print("Validation complete. Test not evaluated.",out/"validation.csv")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--cpu",action="store_true")
    try:
        run(parser.parse_args())
    except torch.cuda.OutOfMemoryError:
        raise SystemExit("GPU 메모리가 부족합니다. 다른 GPU 작업을 닫고 --resume으로 재개하세요.")
    except (OSError,ValueError,KeyError) as e:
        raise SystemExit(f"실행 오류: {e}")
