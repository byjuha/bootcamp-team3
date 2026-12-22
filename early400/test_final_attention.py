"""6차 검증에서 선택한 aug3 모델 하나만 평가한다. bootcamp에서 실행."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import train_trial6_attention as t


@torch.inference_mode()
def main():
    root = Path.cwd() / t.RUN
    run = root / "unet_runs" / "trial6_attention_only"
    out = run / "final_test_aug3"
    cfg = t.read_json(run / "config.json")
    ranking = t.read_csv(run / "validation.csv")
    t.require(len(ranking) == 4 and {r["experiment"] for r in ranking} == set(t.FOLDERS),
              "4개 실험의 검증 결과가 필요합니다.")
    best = max(ranking, key=lambda r: float(r["mean_dice"]))
    t.require(best["experiment"] == "aug3" and int(best["best_epoch"]) == 12
              and abs(float(best["mean_dice"]) - 0.942737) < 1e-6,
              "선택한 aug3 12에폭 검증 기록과 다릅니다.")
    t.require(cfg["architecture"] == "AttentionUNet" and cfg["threshold"] == t.THRESHOLD == 0.5,
              "모델 또는 임계값 불일치")
    model = run / "aug3" / "model.pt"
    digest = t.fingerprint(model)
    t.require(digest == best["model_sha256"], "검증 당시 모델과 파일이 다릅니다.")
    if (out / "summary.csv").exists():
        print("기존 결과 유지", out)
        print(t.read_csv(out / "summary.csv")[0])
        return
    print("환자 분할 및 데이터 확인 중", flush=True)
    parts, hashes = t.checked(root)
    t.require(hashes == cfg["dataset_hashes"], "학습 이후 데이터가 변경됐습니다.")
    rows = parts["test"]
    data = t.dataset(root / t.FOLDERS["baseline"], "test")
    t.require(len(rows) == len(data) == 200, "테스트 영상 수 오류")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = t.load_attention_model(model, device)
    print("Attention U-Net | aug3 | epoch 12 |", device, flush=True)
    scores, masks = [], []
    for x, y in DataLoader(data, batch_size=t.BATCH, shuffle=False):
        logits = net(x.to(device))
        t.require(logits.shape == y.shape and torch.isfinite(logits).all().item(), "출력 오류")
        scores.extend(t.hard_dice(logits, y.to(device), t.THRESHOLD).cpu().tolist())
        masks.append((logits[:, 0].float().sigmoid() >= t.THRESHOLD).byte().cpu().numpy())
    pred = np.concatenate(masks)
    t.require(pred.shape == (200, 256, 256) and np.isfinite(scores).all(), "평가 결과 오류")
    groups = [v + "_" + p for v, p in t.GROUPS]
    frames, by_patient = [], {}
    for i, (row, score) in enumerate(zip(rows, scores)):
        group = row["view"] + "_" + row["phase"]
        t.require(int(row["index"]) == i, "마스크와 명단 순서 불일치")
        frames.append(dict(row, mask_index=i, view_phase=group, dice=score,
                           pred_lv_pixels=int(pred[i].sum())))
        by_patient.setdefault(row["patient_id"], {})[group] = score
    t.require(len(by_patient) == 50 and all(set(s) == set(groups) for s in by_patient.values()),
              "환자별 영상 구성 오류")
    patients = [dict(patient_id=pid, **s, mean_dice=float(np.mean(list(s.values()))))
                for pid, s in sorted(by_patient.items())]
    means = {g: float(np.mean([s[g] for s in patients])) for g in groups}
    summary = dict(experiment="aug3", epoch=12, **means, mean_dice=float(np.mean(scores)),
                   model_sha256=digest, threshold=t.THRESHOLD)
    out.mkdir(exist_ok=True)
    tmp = out / "pred_masks.tmp"
    with tmp.open("wb") as f:
        np.save(f, pred, allow_pickle=False)
    tmp.replace(out / "pred_masks.npy")
    t.csv_write(out / "test_dice.csv", frames)
    t.csv_write(out / "patient_dice.csv", patients)
    t.csv_write(out / "summary.csv", [summary])
    print("Test Dice | " + " | ".join(f"{g} {summary[g]:.6f}" for g in groups + ["mean_dice"]))
    print(out)


if __name__ == "__main__":
    main()
