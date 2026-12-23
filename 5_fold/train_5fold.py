"""Train five patient-level CV folds of U-Net and Attention U-Net on CAMUS."""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "early400"))
from unet import UNet, hard_dice, segmentation_loss  # noqa: E402

SEED = 42
FOLDS = 5
EPOCHS = 30
BATCH = 8
LR = 3e-4
MIN_LR = 1e-5
PATIENCE = 5
THRESHOLD = 0.5
DATASET_FOLDERS = {
    "baseline": None,
    "aug1": "camus_aug1",
    "aug2": "camus_aug2_balanced",
    "aug3": "camus_aug3_balanced_sigma05",
}


class AttentionGate(nn.Module):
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
        return skip * self.alpha(self.skip_proj(skip) + self.gate_proj(gate))


class AttentionUNet(UNet):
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


def csv_write(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(data_dir):
    manifest = read_csv(data_dir / "manifest.csv")
    train_rows = sorted((r for r in manifest if r["split"] == "train"),
                        key=lambda r: int(r["index"]))
    test_rows = sorted((r for r in manifest if r["split"] == "test"),
                       key=lambda r: int(r["index"]))
    patients = sorted({r["patient_id"] for r in train_rows})
    if len(patients) != 450 or len(train_rows) != 1800:
        raise ValueError(f"Expected 450 training patients/1800 frames; got {len(patients)}/{len(train_rows)}")
    if len(test_rows) != 200 or len({r["patient_id"] for r in test_rows}) != 50:
        raise ValueError("Expected a separate 50-patient/200-frame test split.")
    if set(patients) & {r["patient_id"] for r in test_rows}:
        raise ValueError("Train and test patient IDs overlap.")
    for part, rows in (("train", train_rows), ("test", test_rows)):
        expected = {(p, v, phase) for p in {r["patient_id"] for r in rows}
                    for v, phase in (("2CH", "ED"), ("2CH", "ES"), ("4CH", "ED"), ("4CH", "ES"))}
        actual = {(r["patient_id"], r["view"], r["phase"]) for r in rows}
        if len(actual) != len(rows) or actual != expected:
            raise ValueError(f"{part} manifest has missing/duplicate patient frames.")
    x = np.load(data_dir / "train_images.npy", allow_pickle=False)
    y = np.load(data_dir / "train_masks.npy", allow_pickle=False)
    if x.shape != (1800, 1, 256, 256) or y.shape != (1800, 256, 256):
        raise ValueError(f"Unexpected training array shapes: {x.shape}, {y.shape}")
    if x.dtype != np.float32 or y.dtype != np.uint8:
        raise ValueError(f"Unexpected array dtypes: {x.dtype}, {y.dtype}")
    data = TensorDataset(torch.from_numpy(x), torch.from_numpy(y).unsqueeze(1))
    return data, train_rows, patients


def load_augmented_training(data_dir, expected_rows):
    """Load fixed offline-augmented train samples, aligned to the baseline manifest."""
    manifest = read_csv(data_dir / "manifest.csv")
    rows = sorted((r for r in manifest if r["split"] == "train"),
                  key=lambda r: int(r["index"]))
    if len(rows) != len(expected_rows):
        raise ValueError(f"Augmented manifest has {len(rows)} train rows; expected {len(expected_rows)}.")
    keys = ("index", "patient_id", "view", "phase")
    for i, (base_row, aug_row) in enumerate(zip(expected_rows, rows)):
        if any(base_row[k] != aug_row[k] for k in keys):
            raise ValueError(f"Augmented manifest order/split differs at training frame {i}.")
    x = np.load(data_dir / "train_images.npy", allow_pickle=False)
    y = np.load(data_dir / "train_masks.npy", allow_pickle=False)
    if x.shape != (1800, 1, 256, 256) or y.shape != (1800, 256, 256):
        raise ValueError(f"Unexpected augmented array shapes: {x.shape}, {y.shape}")
    if x.dtype != np.float32 or y.dtype != np.uint8:
        raise ValueError(f"Unexpected augmented array dtypes: {x.dtype}, {y.dtype}")
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y).unsqueeze(1))


def make_folds(rows, patients):
    rng = random.Random(SEED)
    shuffled = list(patients)
    rng.shuffle(shuffled)
    patient_folds = [set(shuffled[i::FOLDS]) for i in range(FOLDS)]
    result = []
    for fold, val_patients in enumerate(patient_folds, 1):
        val_indices = [i for i, row in enumerate(rows) if row["patient_id"] in val_patients]
        train_indices = [i for i, row in enumerate(rows) if row["patient_id"] not in val_patients]
        if len(val_patients) != 90 or len(val_indices) != 360 or len(train_indices) != 1440:
            raise ValueError(f"Fold {fold}: unexpected patient/frame counts.")
        result.append((train_indices, val_indices, sorted(val_patients)))
    return result


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    loss_sum, dice_sum, count = 0.0, 0.0, 0
    scores = []
    for x, y in loader:
        x, y = x.to(device), y.to(device, dtype=torch.float32)
        logits = model(x)
        loss = segmentation_loss(logits, y)
        dice = hard_dice(logits, y, THRESHOLD).cpu().numpy()
        loss_sum += loss.item() * len(x)
        dice_sum += float(dice.sum())
        count += len(x)
        scores.extend(float(v) for v in dice)
    return loss_sum / count, dice_sum / count, scores


def create_model(arch):
    return UNet() if arch == "unet" else AttentionUNet()


def train_fold(arch, fold, data, rows, train_idx, val_idx, out, device, patience,
               augmented_data=None):
    fold_dir = out / arch / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    final_path, last_path = fold_dir / "model.pt", fold_dir / "last.pt"
    history_path = fold_dir / "history.csv"
    if final_path.exists() and history_path.exists():
        history = read_csv(history_path)
        best = float(history[-1]["best_val_dice"])
        best_epoch = int(history[-1]["best_epoch"])
        print(f"{arch} fold {fold}: already complete | best epoch {best_epoch} | val {best:.5f}")
        return {"architecture": arch, "fold": fold, "best_epoch": best_epoch,
                "best_val_dice": best, "epochs_run": len(history)}

    seed = SEED + fold * 100
    set_seed(seed)
    model = create_model(arch).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=MIN_LR)
    history = []
    best_dice, best_epoch, best_state = -1.0, 0, None
    if last_path.exists():
        # The checkpoint contains tensors and primitive Python containers only.
        # weights_only=False is needed for history rows stored as dictionaries on
        # PyTorch versions whose restricted loader rejects those containers.
        try:
            ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch before weights_only was introduced
            ckpt = torch.load(last_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        history, best_dice, best_epoch, best_state = (ckpt["history"], ckpt["best_dice"],
                                                       ckpt["best_epoch"], ckpt["best_state"])
        del ckpt
        print(f"{arch} fold {fold}: resumed at epoch {len(history) + 1}", flush=True)

    train_data = augmented_data if augmented_data is not None else data
    val_loader = DataLoader(Subset(data, val_idx), batch_size=BATCH, shuffle=False, num_workers=0)
    # A process can be interrupted after the epoch checkpoint is committed but
    # before the early-stop branch/final model write. Respect patience on resume.
    stopped_early = bool(history and len(history) - best_epoch >= patience)
    for epoch in range(len(history) + 1, EPOCHS + 1) if not stopped_early else ():
        started = time.perf_counter()
        model.train()
        train_loader = DataLoader(Subset(train_data, train_idx), batch_size=BATCH, shuffle=True,
                                  num_workers=0,
                                  generator=torch.Generator().manual_seed(seed + epoch - 1))
        loss_sum, dice_sum, count = 0.0, 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = segmentation_loss(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach().item() * len(x)
            dice_sum += float(hard_dice(logits.detach(), y, THRESHOLD).sum())
            count += len(x)
        train_loss, train_dice = loss_sum / count, dice_sum / count
        val_loss, val_dice, _ = evaluate(model, val_loader, device)
        scheduler.step()
        if val_dice > best_dice:
            best_dice, best_epoch = val_dice, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        wait = epoch - best_epoch
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], train_loss=train_loss,
                   train_dice=train_dice, val_loss=val_loss, val_dice=val_dice,
                   best_epoch=best_epoch, best_val_dice=best_dice, wait=wait,
                   seconds=round(time.perf_counter() - started, 2))
        history.append(row)
        save(dict(model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                  optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), history=history,
                  best_dice=best_dice, best_epoch=best_epoch, best_state=best_state), last_path)
        csv_write(history_path, history)
        print(f"{arch} fold {fold} | {epoch:02}/{EPOCHS} | train {train_dice:.5f} | "
              f"val {val_dice:.5f} | best {best_dice:.5f} (epoch {best_epoch}) | "
              f"wait {wait}/{patience} | {row['seconds']:.1f}s", flush=True)
        if wait >= patience:
            print(f"{arch} fold {fold}: early stopping at epoch {epoch}", flush=True)
            break
    if best_state is None:
        raise RuntimeError(f"{arch} fold {fold}: no best model state was recorded")
    save(best_state, final_path)
    _, checked_dice, scores = evaluate(model_for_state(arch, best_state, device), val_loader, device)
    csv_write(fold_dir / "val_dice.csv", [dict(index=index, patient_id=rows[index]["patient_id"],
              view=rows[index]["view"], phase=rows[index]["phase"], dice=score)
              for index, score in zip(val_idx, scores)])
    print(f"{arch} fold {fold}: model.pt = epoch {best_epoch}, validation Dice {checked_dice:.5f}", flush=True)
    return {"architecture": arch, "fold": fold, "best_epoch": best_epoch,
            "best_val_dice": checked_dice, "epochs_run": len(history)}


def model_for_state(arch, state, device):
    model = create_model(arch)
    model.load_state_dict(state)
    return model.to(device).eval()


def run_one(args):
    data_dir = args.data_dir.resolve()
    out = args.out.resolve()
    data, rows, patients = load_data(data_dir)
    augmented_data = None
    augment_dir = args.augment_data_dir.resolve() if args.augment_data_dir else None
    if augment_dir is not None:
        augmented_data = load_augmented_training(augment_dir, rows)
        print(f"Training augmentation: {augment_dir} | validation remains original", flush=True)
    folds = make_folds(rows, patients)
    if torch.cuda.is_available() and not args.cpu:
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device} | patient folds: 360 train / 90 validation | test: untouched", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(seed=SEED, folds=FOLDS, train_patients=450, validation_patients_per_fold=90,
                  test_patients=50, epochs=EPOCHS, patience=args.patience, batch_size=BATCH,
                  lr=LR, min_lr=MIN_LR, threshold=THRESHOLD, architectures=args.architectures,
                  folds_to_run=args.max_folds,
                  data_dir=str(data_dir), augmentation_data_dir=(str(augment_dir) if augment_dir else None),
                  device=str(device), torch_version=str(torch.__version__))
    config_path = out / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError(f"Existing {config_path} settings differ; choose a new --out folder.")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    summaries = []
    for arch in args.architectures:
        selected_folds = folds[:args.max_folds]
        for fold, (train_idx, val_idx, val_patients) in enumerate(selected_folds, 1):
            print(f"\n[{arch} {fold}/{FOLDS}] train 360 patients, validation 90", flush=True)
            result = train_fold(arch, fold, data, rows, train_idx, val_idx, out, device,
                                args.patience, augmented_data=augmented_data)
            result["validation_patients"] = len(val_patients)
            summaries.append(result)
            csv_write(out / f"{arch}_cv_progress.csv", summaries_for(summaries, arch))
        arch_results = [r for r in summaries if r["architecture"] == arch]
        avg = float(np.mean([r["best_val_dice"] for r in arch_results]))
        sd = float(np.std([r["best_val_dice"] for r in arch_results], ddof=1))
        print(f"{arch} {len(arch_results)}-fold mean best validation Dice: {avg:.5f} ± {sd:.5f}", flush=True)
    csv_write(out / "cv_summary.csv", summaries)
    print(f"Completed {args.max_folds} fold(s) per architecture. Test set was not evaluated.",
          out / "cv_summary.csv", flush=True)
    return summaries


def run(args):
    if args.experiment != "all":
        if args.experiment == "baseline" and args.augment_data_dir is not None:
            raise ValueError("baseline experiment cannot use --augment-data-dir.")
        if args.experiment != "baseline" and args.augment_data_dir is None:
            folder = DATASET_FOLDERS[args.experiment]
            args.augment_data_dir = args.data_dir.resolve().parent / folder
        return run_one(args)

    if args.augment_data_dir is not None:
        raise ValueError("--experiment all selects its own baseline/aug1/aug2/aug3 datasets.")
    root_out = args.out.resolve()
    root_out.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    for experiment, folder in DATASET_FOLDERS.items():
        exp_args = argparse.Namespace(**vars(args))
        exp_args.experiment = experiment
        exp_args.out = root_out / experiment
        exp_args.augment_data_dir = (None if folder is None
                                     else args.data_dir.resolve().parent / folder)
        print(f"\n=== Dataset experiment: {experiment} ===", flush=True)
        all_summaries.extend(run_one(exp_args))
    csv_write(root_out / "all_cv_summary.csv", all_summaries)
    print(f"All four dataset experiments completed: {root_out / 'all_cv_summary.csv'}", flush=True)


def summaries_for(rows, arch):
    return [r for r in rows if r["architecture"] == arch]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "camus_preprocessed",
                        help="Folder containing 450/50 train/test arrays and manifest.csv")
    parser.add_argument("--augment-data-dir", type=Path, default=None,
                        help="Optional offline-augmented dataset for training folds only; validation stays on --data-dir")
    parser.add_argument("--experiment", choices=("all", "baseline", "aug1", "aug2", "aug3"),
                        default="baseline",
                        help="Run one data condition or all four into separate subfolders")
    parser.add_argument("--out", type=Path, default=ROOT / "5_fold")
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--max-folds", type=int, default=FOLDS,
                        help="Run only the first N folds for a short pilot (1-5).")
    parser.add_argument("--cpu", action="store_true", help="Force CPU instead of CUDA")
    parser.add_argument("--architectures", nargs="+", choices=("unet", "attention_unet"),
                        default=["unet", "attention_unet"])
    args = parser.parse_args()
    if not 1 <= args.max_folds <= FOLDS:
        parser.error("--max-folds must be between 1 and 5")
    run(args)
