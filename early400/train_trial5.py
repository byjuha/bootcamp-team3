"""CAMUS 5차 실험. 4차 실험의 LR 0.0003 U-Net과 Attention U-Net의 검증 Dice 비교."""
import argparse
import json
from pathlib import Path

import torch

from prepare_split import FOLDERS, RUN, checked, csv_write, read_csv, require, fingerprint
from train_early import LR, dataset, report, save, set_seed, train_one
from train_trial4 import METRICS, PATIENCE, config, read_json
from unet import UNet
from torch import nn


class AttentionGate(nn.Module):
    """같은 해상도의 인코더 특징과 업샘플링 결과로 위치별 가중치를 계산한다."""
    def __init__(self, channels):
        super().__init__()
        hidden = max(channels // 2, 1)
        def project():
            return nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False),
                                 nn.BatchNorm2d(hidden))
        self.skip_proj = project()
        self.gate_proj = project()
        self.alpha = nn.Sequential(nn.ReLU(), nn.Conv2d(hidden, 1, 1), nn.Sigmoid())

    def forward(self, skip, gate):
        weights = self.alpha(self.skip_proj(skip) + self.gate_proj(gate))
        return skip * weights


class AttentionUNet(UNet):
    """기존 4단계 U-Net의 각 스킵 연결에 additive spatial attention을 적용한 변형."""
    def __init__(self, base=32):
        super().__init__(base=base)
        self.gates = nn.ModuleList(AttentionGate(layer.out_channels) for layer in self.up)

    def forward(self, x):
        skips = []
        for encoder in self.enc:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, gate, decoder, skip in zip(self.up, self.gates, self.dec, reversed(skips)):
            x = up(x)
            x = decoder(torch.cat((x, gate(skip, x)), dim=1))
        return self.out(x)


def load_attention_model(path, device="cpu"):
    model = AttentionUNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()



def reference(old, hashes, amp, initial):
    """4차 설정과 공통 레이어 초기값이 일치하는 경우에만 점수를 직접 비교한다."""
    try:
        cfg = read_json(old/"config.json")
        if cfg["control"] != config("aug2",LR,amp,hashes):
            raise ValueError("4차 데이터 또는 학습 조건 불일치")
        weights = torch.load(old/"initial.pt", map_location="cpu", weights_only=True)
        keys = {k for k in initial if not k.startswith("gates.")}
        if set(weights) != keys or not all(torch.equal(weights[k],initial[k]) for k in keys):
            raise ValueError("공통 레이어 초기값 불일치")
        ref = {}
        for row in read_csv(old/"validation.csv"):
            if float(row["initial_lr"]) == LR and row["experiment"] in ("baseline","aug2"):
                ref[row["experiment"]] = {k:float(row[k]) for k in METRICS}
        return ref
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError) as e:
        print("4차 자동 비교 생략:", e)
        return {}


def run(args):
    root = args.root/RUN
    out = root/"unet_runs"/"trial5_attention"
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
    print(f"U-Net {total-extra:,} | Attention U-Net {total:,} | gates +{extra:,}")
    del template
    settings = dict(config("aug2",LR,amp,hashes), experiments=["aug2","baseline"],
                    architecture="AttentionUNet", attention_gates=4, parameters=total)
    if args.resume:
        require(read_json(out/"config.json")==settings, "재개할 설정이나 데이터가 다릅니다.")
        initial = torch.load(out/"initial.pt",map_location="cpu",weights_only=True)
    else:
        require(not out.exists(),f"{out}이 이미 있습니다. 이어서 실행하려면 --resume")
        out.mkdir(parents=True)
        save(initial,out/"initial.pt")
        (out/"config.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    ref = reference(root/"unet_runs"/"trial4_lr",hashes,amp,initial)
    if ref:
        print("4차 U-Net 비교 가능:",", ".join(ref))
    val = dataset(root/FOLDERS["baseline"],"val")
    records, comparisons = [], []
    for name in settings["experiments"]:
        dest = out/name
        print(f"Attention U-Net | {name} | lr {LR} | patience {PATIENCE}",flush=True)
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
            value = stats[key]
            if name in ref:
                before = ref[name][key]
                delta = 100*(value-before)
                comparisons.append(dict(experiment=name,metric=key,unet=before,attention_unet=value,
                                        delta_pp=delta))
                print(f"{name} {key:10} | U-Net {before:.6f} -> Attention {value:.6f} | {delta:+.4f}%p")
            else:
                print(f"{name} {key:10} | Attention {value:.6f}")
        if comparisons:
            csv_write(out/"comparison.csv",comparisons)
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
