"""CAMUS 400/50/50 학습 기록 읽기 전용 분석. bootcamp에서 python camus_curves.py 실행."""
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

FIELDS = ("train_loss", "val_loss", "train_dice", "val_dice", "lr")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not all(k in rows[0] for k in ("epoch", *FIELDS)):
        raise ValueError(f"{path}에서 검증 지표를 찾을 수 없습니다. early400 기록인지 확인하세요.")
    result = []
    for i, row in enumerate(rows, 1):
        values = {k: float(row[k]) for k in FIELDS}
        if (int(row["epoch"]) != i or not all(math.isfinite(x) and x >= 0 for x in values.values())
                or max(values["train_dice"], values["val_dice"]) > 1):
            raise ValueError(f"{path} 에폭 {i}의 순서 또는 값이 올바르지 않습니다.")
        result.append(dict(epoch=i, **values))
    return result


def summarize(model, rows):
    best = max(rows, key=lambda r: r["val_dice"])
    last = rows[-1]
    low = min(rows, key=lambda r: r["val_loss"])
    # 훈련 점수는 업데이트 중에 계산하므로 이 격차만으로 과적합을 단정하지 않는다.
    return dict(model=model, best_epoch=best["epoch"], last_epoch=last["epoch"],
                best_val_dice=best["val_dice"], last_val_dice=last["val_dice"],
                min_loss_epoch=low["epoch"], min_val_loss=low["val_loss"],
                train_change_pp=100*(last["train_dice"]-best["train_dice"]),
                val_change_pp=100*(last["val_dice"]-best["val_dice"]),
                val_loss_change=last["val_loss"]-best["val_loss"],
                last_gap_pp=100*(last["train_dice"]-last["val_dice"]))


def events(log, model, rows):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter
    writer = EventFileWriter(str(log/model))
    try:
        for row in rows:
            metrics = {"Dice/train":row["train_dice"], "Dice/val":row["val_dice"],
                       "Loss/train":row["train_loss"], "Loss/val":row["val_loss"],
                       "Diagnostics/train_minus_val_pp":100*(row["train_dice"]-row["val_dice"]),
                       "Diagnostics/learning_rate":row["lr"]}
            summary = Summary(value=[Summary.Value(tag=k, simple_value=v) for k,v in metrics.items()])
            writer.add_event(Event(wall_time=time.time(), step=row["epoch"], summary=summary))
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="bootcamp 경로")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--no-server", action="store_true", help="분석 파일만 생성")
    parser.add_argument("--run", choices=["all","aug2","aug2_p10_wd0p0001","aug2_p10_bce03_dice07",
                                         "trial4_lr","trial5_attention"],default="all")
    args = parser.parse_args()
    source = args.root/"camus_400_50_50/unet_runs"/args.run
    data = {p.parent.name:read(p) for p in sorted(source.glob("*/history.csv"))}
    if not data:
        sys.exit(f"학습 기록을 찾을 수 없습니다. {source}")
    out = args.root/"curve_reports"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    summaries = [summarize(m, data[m]) for m in data]
    with (out/"summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summaries[0]))
        w.writeheader()
        w.writerows(summaries)
    # 그래프 검토용. 영상, 환자 ID, 모델 가중치, 테스트 점수를 포함하지 않는다.
    with ZipFile(out/"curves.zip", "x", compression=ZIP_DEFLATED) as z:
        z.write(out/"summary.csv", "summary.csv")
        for model, rows in data.items():
            path = out/f"{model}_history.csv"
            with path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            z.write(path, path.name)
    print("최적 에폭 → 마지막 에폭 | Dice 변화 단위 %p")
    for r in summaries:
        print("{model:8} {best_epoch:02} → {last_epoch:02} | best val {best_val_dice:.6f} | "
              "train {train_change_pp:+.3f} | val {val_change_pp:+.3f} | "
              "val loss 변화 {val_loss_change:+.5f}".format(**r))
    print("분석 결과:", out/"curves.zip", flush=True)
    try:
        from tensorboard import program
    except ImportError as e:
        raise SystemExit(f"CSV 요약은 완료했습니다. TensorBoard 설치 후 다시 실행하세요. python -m pip install tensorboard ({e})")
    log = out/"logs"
    for model, rows in data.items():
        events(log,model,rows)
    print("로그:",log,flush=True)
    if not args.no_server:
        tb = program.TensorBoard()
        tb.configure(argv=["tensorboard","--logdir",str(log),"--host","127.0.0.1","--port",str(args.port)])
        url = tb.launch()
        print(f"브라우저에서 {url} 열기 · 종료 Ctrl+C", flush=True)
        try:
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError) as exc:
        sys.exit(f"실행 오류: {exc}")
