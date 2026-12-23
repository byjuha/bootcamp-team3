"""Half Sequence-based Temporal Biplane EF Estimation."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import camus_ef_center as core
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from train_multiclass4_lv import load_model


BASE = Path(__file__).resolve().parents[2]
ROOT = BASE / "camus_400_50_50"
RAW = BASE / "data/CAMUS/database_nifti"
DATA = ROOT / "camus_preprocessed"
MODEL = ROOT / "multiclass_lv_runs/aug2/unet"
OUT = MODEL / "ef_temporal"

VIEWS = ("2CH", "4CH")
BATCH = 8


def read_image(path):
    img = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(img), img.GetSpacing()


def read_cfg(pid, view):
    path = RAW / pid / f"Info_{view}.cfg"
    return dict(
        (k.strip(), v.strip())
        for k, v in (
            line.split(":", 1)
            for line in path.read_text().splitlines()
            if ":" in line
        )
    )


def preprocess(frame, meta, method):
    interpolation, normalization, order = method

    frame = frame.astype(np.float32)

    h = int(meta["resized_h"])
    w = int(meta["resized_w"])
    top = int(meta["pad_top"])
    left = int(meta["pad_left"])

    def normalize(a):
        if normalization == "255":
            return a / 255.0

        lo, hi = a.min(), a.max()
        return (a - lo) / max(float(hi - lo), 1e-8)

    if order == "before":
        frame = normalize(frame)

    frame = cv2.resize(
        frame, (w, h),
        interpolation=interpolation
    )

    if order == "after":
        frame = normalize(frame)

    out = np.zeros((256, 256), np.float32)
    out[top:top+h, left:left+w] = frame

    return out


def verify_preprocessing(rows, images):
    candidates = [
        (interp, norm, order)
        for interp in (
            cv2.INTER_AREA,
            cv2.INTER_LINEAR,
            cv2.INTER_CUBIC
        )
        for norm in ("255", "minmax")
        for order in ("before", "after")
    ]

    samples = []

    for _, r in rows.iloc[
        np.linspace(
            0, len(rows)-1,
            min(16, len(rows)),
            dtype=int
        )
    ].iterrows():

        pid = r["patient_id"]
        view = r["view"]
        phase = r["phase"]

        path = RAW / pid / (
            f"{pid}_{view}_{phase}.nii.gz"
        )

        frame, _ = read_image(path)
        frame = np.squeeze(frame)

        target = images[int(r["index"]), 0]

        samples.append((frame, r, target))

    errors = []

    for method in candidates:
        error = max(
            np.max(np.abs(
                preprocess(frame, r, method) - target
            ))
            for frame, r, target in samples
        )
        errors.append((float(error), method))

    error, method = min(errors, key=lambda x: x[0])

    print("Preprocessing:", method)
    print("Maximum pixel difference:", error)

    if error > 1e-5:
        raise ValueError(
            "Original preprocessing mismatch. "
            "Inspect prepare_camus.py before continuing."
        )

    return method


@torch.inference_mode()
def predict(net, frames, device):
    outputs = []

    for start in range(0, len(frames), BATCH):
        x = torch.from_numpy(
            frames[start:start+BATCH, None]
        ).to(device)

        pred = net(x).argmax(dim=1)

        outputs.append(
            pred.byte().cpu().numpy()
        )

    return np.concatenate(outputs)


def interpolate_geometry(frames, progress):
    t = np.linspace(0, 1, len(frames))

    lengths = np.array([
        g["length"] for g in frames
    ])

    widths = np.stack([
        g["width"] for g in frames
    ])

    new_l = np.interp(progress, t, lengths)

    new_w = np.stack([
        np.interp(progress, t, widths[:, j])
        for j in range(widths.shape[1])
    ], axis=1)

    return [
        {"length": l, "width": w}
        for l, w in zip(new_l, new_w)
    ]


def calculate_ef(edv, esv):
    if not (edv > esv > 0):
        raise ValueError(
            f"Invalid volumes: {edv}, {esv}"
        )

    return float(100 * (1 - esv / edv))


def run_patient(pid, rows, images, net, device,
                method, dest):

    geometries = {}
    frame_rows = []
    references = []

    for view in VIEWS:
        rr = rows[
            (rows.patient_id == pid) &
            (rows.view == view)
        ]

        ed = rr[rr.phase == "ED"].iloc[0]
        es = rr[rr.phase == "ES"].iloc[0]

        cfg = read_cfg(pid, view)
        references.append(float(cfg["EF"]))

        path = RAW / pid / (
            f"{pid}_{view}_half_sequence.nii.gz"
        )

        seq, spacing = read_image(path)

        start = int(cfg["ED"]) - 1
        end = int(cfg["ES"]) - 1

        assert 0 <= start < end < len(seq)
        assert len(seq) == int(cfg["NbFrame"])

        seq = seq[start:end+1]

        assert seq.shape[1:] == (
            int(ed["height"]),
            int(ed["width"])
        )

        assert np.allclose(
            spacing[:2],
            [
                float(ed["spacing_x"]),
                float(ed["spacing_y"])
            ]
        )

        frames = np.stack([
            preprocess(frame, ed, method)
            for frame in seq
        ])

        # Verify sequence endpoints against the
        # original preprocessed ED/ES images.
        for i, r in [(0, ed), (-1, es)]:
            target = images[int(r["index"]), 0]
            difference = np.max(
                np.abs(frames[i] - target)
            )

            if difference > 1e-5:
                raise ValueError(
                    f"{pid} {view} endpoint mismatch: "
                    f"{difference}"
                )

        masks = predict(net, frames, device)

        gs = []

        for i, mask in enumerate(masks):
            g = core.geometry(mask, ed, True)
            gs.append(g)

            frame_rows.append({
                "view": view,
                "frame": start+i+1,
                "progress": i/(len(masks)-1),
                "length_mm": g["length"],
                "area_cm2": g["area"],
                "flags": "|".join(g["flags"])
            })

        geometries[view] = gs

    assert np.allclose(references, references[0])

    # Align the two views by contraction progress.
    # Use the larger native frame count, rather
    # than treating interpolated samples as new data.
    n = max(len(g) for g in geometries.values())
    t = np.linspace(0, 1, n)

    a = interpolate_geometry(geometries["2CH"], t)
    b = interpolate_geometry(geometries["4CH"], t)

    volume = np.array([
        core.volume(x, y)
        for x, y in zip(a, b)
    ])

    edv, esv = volume[0], volume[-1]

    result = {
        "patient_id": pid,
        "reference_ef": references[0],
        "frames_2ch": len(geometries["2CH"]),
        "frames_4ch": len(geometries["4CH"]),
        "baseline_edv": edv,
        "baseline_esv": esv,
        "baseline_ef": calculate_ef(edv, esv)
    }

    curves = {
        "progress": t,
        "raw_volume": volume
    }

    # Exploratory temporal curve fitting.
    # Both endpoints depend on all frames.
    for degree in (2, 3):
        name = f"poly{degree}"

        fit = np.polyval(
            np.polyfit(t, volume, degree), t
        )

        curves[name] = fit

        valid = (
            np.isfinite(fit).all()
            and fit.min() > 0
            and fit[0] > fit[-1]
        )

        result[f"{name}_edv"] = fit[0]
        result[f"{name}_esv"] = fit[-1]
        result[f"{name}_ef"] = (
            calculate_ef(fit[0], fit[-1])
            if valid else np.nan
        )

    dest.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(frame_rows).to_csv(
        dest / "geometry.csv", index=False
    )

    pd.DataFrame(curves).to_csv(
        dest / "volume_curve.csv", index=False
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(t*100, volume, "o-", label="Raw")

    for name in ("poly2", "poly3"):
        ax.plot(t*100, curves[name], label=name)

    ax.set_xlabel("Contraction progress (%)")
    ax.set_ylabel("Estimated LV volume (mL)")
    ax.set_title(pid + " - Temporal EF")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(dest / "volume_curve.png", dpi=150)
    plt.close(fig)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["val", "test"],
        default="val"
    )
    parser.add_argument("--patient")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    rows = pd.read_csv(DATA / "manifest.csv")
    rows = rows[rows.split == args.split]

    images = np.load(
        DATA / f"{args.split}_images.npy",
        mmap_mode="r"
    )

    method = verify_preprocessing(rows, images)

    device = torch.device(
        "cpu" if args.cpu or
        not torch.cuda.is_available()
        else "cuda"
    )

    net = load_model(
        MODEL / "model.pt", "unet", device
    )

    ids = sorted(rows.patient_id.unique())

    if args.patient:
        if args.patient not in ids:
            raise ValueError("Patient not in split")
        ids = [args.patient]

    out = OUT / args.split / (
        args.patient or "all"
    )

    out.mkdir(parents=True, exist_ok=True)

    results = []
    failures = []

    print("Device:", device)
    print("Patients:", len(ids))

    for i, pid in enumerate(ids, 1):
        try:
            r = run_patient(
                pid, rows, images, net, device,
                method, out / pid
            )

            results.append(r)

            print(
                f"[{i}/{len(ids)}] {pid} "
                f"REF={r['reference_ef']:.2f} "
                f"BASE={r['baseline_ef']:.2f} "
                f"P2={r['poly2_ef']:.2f} "
                f"P3={r['poly3_ef']:.2f}",
                flush=True
            )

        except Exception as e:
            failures.append({
                "patient_id": pid,
                "error": str(e)
            })
            print(pid, "FAILED:", e, flush=True)

    pd.DataFrame(
        failures,
        columns=["patient_id", "error"]
    ).to_csv(out / "failures.csv", index=False)

    if not results:
        raise RuntimeError("No successful patients")

    df = pd.DataFrame(results)
    df.to_csv(out / "patients.csv", index=False)

    metrics = []

    print("\n===== EF COMPARISON =====")

    # Compare methods on identical valid patients.
    common = df.dropna(subset=[
        "baseline_ef", "poly2_ef", "poly3_ef"
    ])

    if common.empty:
        raise RuntimeError("No common valid patients")

    for name in ("baseline", "poly2", "poly3"):
        error = (
            common[f"{name}_ef"]
            - common.reference_ef
        )

        m = {
            "method": name,
            "n": len(error),
            "total": len(ids),
            "bias": error.mean(),
            "mae": error.abs().mean(),
            "rmse": np.sqrt((error**2).mean()),
            "within_5pp": (error.abs() <= 5).mean()
        }

        metrics.append(m)
        print(m)

    pd.DataFrame(metrics).to_csv(
        out / "metrics.csv", index=False
    )

    print("Successful:", len(results), "/", len(ids))
    print("Common valid:", len(common))
    print("Saved:", out)


if __name__ == "__main__":
    main()
