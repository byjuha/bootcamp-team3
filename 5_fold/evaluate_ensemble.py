"""Generate patient-level OOF probabilities, then evaluate a fixed test ensemble.

Run the OOF stage first. Inspect its report and choose a rule before invoking
the test stage. The test stage never changes or selects the rule.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "5_fold"))
from train_5fold import (  # noqa: E402
    BATCH,
    FOLDS,
    SEED,
    THRESHOLD,
    create_model,
    make_folds,
    read_csv,
)

ARCHES = ("unet", "attention_unet")
VIEWS = (("2CH", "ED"), ("2CH", "ES"), ("4CH", "ED"), ("4CH", "ES"))


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load_inputs(data_dir):
    manifest = read_csv(data_dir / "manifest.csv")
    train_rows = sorted((r for r in manifest if r["split"] == "train"),
                        key=lambda r: int(r["index"]))
    test_rows = sorted((r for r in manifest if r["split"] == "test"),
                       key=lambda r: int(r["index"]))
    train_patients = {r["patient_id"] for r in train_rows}
    test_patients = {r["patient_id"] for r in test_rows}
    if len(train_patients) != 450 or len(train_rows) != 1800:
        raise ValueError("Expected exactly 450 train patients and 1,800 train frames.")
    if len(test_patients) != 50 or len(test_rows) != 200:
        raise ValueError("Expected exactly 50 test patients and 200 test frames.")
    if train_patients & test_patients:
        raise ValueError("Train and test patient IDs overlap.")
    x = np.load(data_dir / "train_images.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(data_dir / "train_masks.npy", mmap_mode="r", allow_pickle=False)
    if x.shape != (1800, 1, 256, 256) or y.shape != (1800, 256, 256):
        raise ValueError(f"Unexpected train array shapes: {x.shape}, {y.shape}")
    patients = sorted(train_patients)
    folds = make_folds(train_rows, patients)
    return x, y, train_rows, test_rows, folds


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(arch, fold, out_dir, device):
    path = out_dir / arch / f"fold_{fold}" / "model.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing best-checkpoint file: {path}")
    model = create_model(arch)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.inference_mode()
def predict_indices(model, x_array, indices, device):
    chunks = []
    for start in range(0, len(indices), BATCH):
        batch_indices = indices[start:start + BATCH]
        batch_x = torch.from_numpy(np.asarray(x_array[batch_indices], dtype=np.float32)).to(device)
        probabilities = torch.sigmoid(model(batch_x).float()).squeeze(1)
        chunks.append(probabilities.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def frame_dice(probabilities, masks):
    pred = probabilities >= THRESHOLD
    target = masks.astype(bool)
    axes = (1, 2)
    overlap = np.logical_and(pred, target).sum(axis=axes, dtype=np.float64)
    size = pred.sum(axis=axes, dtype=np.float64) + target.sum(axis=axes, dtype=np.float64)
    return np.where(size > 0, 2 * overlap / np.maximum(size, 1), 1.0)


def summarize(candidate, scores, rows):
    result = [{"candidate": candidate, "view": "all", "n_frames": len(scores),
               "mean_frame_dice": float(np.mean(scores))}]
    for view, phase in VIEWS:
        indices = [i for i, row in enumerate(rows)
                   if row["view"] == view and row["phase"] == phase]
        result.append({"candidate": candidate, "view": f"{view}_{phase}",
                       "n_frames": len(indices),
                       "mean_frame_dice": float(np.mean(scores[indices]))})
    return result


def run_oof(data_dir, checkpoint_dir, out_dir, device):
    x, y, rows, _, folds = load_inputs(data_dir)
    oof_dir = out_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    maps = {}
    for arch in ARCHES:
        path = oof_dir / f"{arch}_probabilities.npy"
        maps[arch] = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                                shape=(len(rows), 256, 256))
    covered = np.zeros(len(rows), dtype=bool)
    for fold, (_, val_indices, _) in enumerate(folds, 1):
        if covered[val_indices].any():
            raise ValueError("A training frame appears in more than one OOF validation fold.")
        covered[val_indices] = True
        print(f"OOF fold {fold}/{FOLDS}: {len(val_indices) // 4} validation patients", flush=True)
        for arch in ARCHES:
            model = load_model(arch, fold, checkpoint_dir, device)
            maps[arch][val_indices] = predict_indices(model, x, val_indices, device)
            maps[arch].flush()
            del model
    if not covered.all():
        raise ValueError("Some training frames were not assigned an OOF prediction.")
    for values in maps.values():
        values.flush()

    masks = np.load(data_dir / "train_masks.npy", mmap_mode="r", allow_pickle=False)
    p_unet = maps["unet"]
    p_attention = maps["attention_unet"]
    score_unet = frame_dice(p_unet, masks)
    score_attention = frame_dice(p_attention, masks)
    score_mix = frame_dice((p_unet.astype(np.float32) +
                            p_attention.astype(np.float32)) * 0.5, masks)
    metric_rows = []
    for name, scores in (("unet", score_unet),
                         ("attention_unet", score_attention),
                         ("ensemble_50_50", score_mix)):
        metric_rows.extend(summarize(name, scores, rows))
        print(f"{name:16s} OOF frame Dice: {np.mean(scores):.6f}", flush=True)
    write_csv(oof_dir / "oof_metrics.csv", metric_rows)
    per_frame = []
    for i, row in enumerate(rows):
        per_frame.append({"index": i, "patient_id": row["patient_id"], "view": row["view"],
                          "phase": row["phase"], "unet_dice": float(score_unet[i]),
                          "attention_unet_dice": float(score_attention[i]),
                          "ensemble_50_50_dice": float(score_mix[i])})
    write_csv(oof_dir / "oof_frame_dice.csv", per_frame)
    print(f"Saved OOF probabilities and metrics under {oof_dir}", flush=True)


@torch.inference_mode()
def predict_test(data_dir, checkpoint_dir, out_dir, device, rule):
    manifest = read_csv(data_dir / "manifest.csv")
    if {r["patient_id"] for r in manifest if r["split"] == "train"} & {r["patient_id"] for r in manifest if r["split"] == "test"}:
        raise ValueError("Train and test patient IDs overlap.")
    rows = sorted((r for r in manifest if r["split"] == "test"),
                  key=lambda r: int(r["index"]))
    x = np.load(data_dir / "test_images.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(data_dir / "test_masks.npy", mmap_mode="r", allow_pickle=False)
    if len(rows) != 200 or len({r["patient_id"] for r in rows}) != 50:
        raise ValueError("Expected exactly 50 test patients and 200 test frames.")
    if x.shape != (200, 1, 256, 256) or y.shape != (200, 256, 256):
        raise ValueError(f"Unexpected test array shapes: {x.shape}, {y.shape}")
    selected = ARCHES if rule == "ensemble_50_50" else (rule,)
    total_models = len(selected) * FOLDS
    print(f"Test inference: fixed rule={rule}, checkpoints={total_models}", flush=True)
    models = [load_model(arch, fold, checkpoint_dir, device)
              for arch in selected for fold in range(1, FOLDS + 1)]
    probabilities = np.empty((len(rows), 256, 256), dtype=np.float32)
    for start in range(0, len(rows), BATCH):
        batch_x = torch.from_numpy(np.asarray(x[start:start + BATCH], dtype=np.float32)).to(device)
        probability_sum = torch.zeros((len(batch_x), 256, 256), dtype=torch.float32,
                                      device=device)
        for model in models:
            probability_sum += torch.sigmoid(model(batch_x).float()).squeeze(1)
        probability_sum /= total_models
        probabilities[start:start + len(batch_x)] = probability_sum.cpu().numpy()
    scores = frame_dice(probabilities, y)
    results = summarize(rule, scores, rows)
    write_csv(out_dir / "test_metrics.csv", results)
    write_csv(out_dir / "test_frame_dice.csv", [
        {"index": i, "patient_id": row["patient_id"], "view": row["view"],
         "phase": row["phase"], "dice": float(scores[i])}
        for i, row in enumerate(rows)])
    print(f"Saved one-time test results under {out_dir}", flush=True)
    for result in results:
        print(f"{result['view']:8s} Dice={result['mean_frame_dice']:.6f} "
              f"(n={result['n_frames']})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("oof", "test"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "camus_preprocessed")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "5_fold" / "all" / "baseline",
                        help="Folder containing unet/fold_*/model.pt and attention_unet/fold_*/model.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "5_fold")
    parser.add_argument("--rule", choices=("unet", "attention_unet", "ensemble_50_50"))
    args = parser.parse_args()
    device = get_device()
    print(f"Device: {device}; binary LV sigmoid probabilities; threshold={THRESHOLD}", flush=True)
    if args.stage == "oof":
        run_oof(args.data_dir.resolve(), args.checkpoint_dir.resolve(), args.out.resolve(), device)
    else:
        if args.rule is None:
            parser.error("test stage requires --rule, selected from OOF results")
        oof_metrics = args.out.resolve() / "oof" / "oof_metrics.csv"
        if not oof_metrics.is_file():
            parser.error("run the OOF stage and select a rule before test evaluation")
        if (args.out.resolve() / "test_metrics.csv").exists():
            parser.error("test results already exist; refusing to evaluate the test set again")
        predict_test(args.data_dir.resolve(), args.checkpoint_dir.resolve(),
                     args.out.resolve(), device, args.rule)


if __name__ == "__main__":
    main()
