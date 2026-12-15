"""Train the card-corner detector and save it for the app.

Run it (in the training environment) with:
    python vision/train.py                # start training (about 10-15 hours on a laptop CPU)
    python vision/train.py --resume       # carry on after an interruption
    python vision/train.py --export-only  # just turn the finished model into models/card_detector.onnx
    python vision/train.py --weights old_best.pt  # start from an earlier trained detector, not YOLO11n

In plain words: we start from YOLO11n, a small detector already trained on
everyday photos (people, cars, cups...), so it already knows edges, shapes
and text-like marks. "Fine-tuning" teaches it our 53 new things to find:
the corner index of each card. Each pass over all the training pictures is
one epoch; after each, it's checked on the separate validation pictures.

Settings worth knowing:
* imgsz 512: pictures are shrunk to 512 x 512, which is about 40% less work
  than 640 and still leaves corners big enough to read.
* No left-right flips: a mirrored "7" isn't something a real card shows.
* No extra rotation: the training pictures already turn cards every way.

The finished model is exported to ONNX, a standard format that the app runs
with the small onnxruntime package, so the online app doesn't need PyTorch.
"""

import argparse
import ctypes
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path.home() / "500-vision"
REPO = Path(__file__).resolve().parent.parent
ONNX_PATH = REPO / "models" / "card_detector.onnx"
IMGSZ = 512


def keep_awake(on: bool) -> None:
    """Ask Windows not to sleep while training runs (no settings are changed)."""
    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def export(weights: Path) -> None:
    onnx_file = Path(YOLO(str(weights)).export(format="onnx", imgsz=IMGSZ, simplify=True, dynamic=False))
    ONNX_PATH.parent.mkdir(exist_ok=True)
    shutil.copy(onnx_file, ONNX_PATH)
    print(f"Saved {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1e6:.1f} MB)")


def find_weights(root: Path, name: str) -> Path:
    """Where Ultralytics saved this run's weights (it may add folders such as runs/detect)."""
    found = sorted(root.rglob(f"card_detector/weights/{name}"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit(f"No {name} under {root}: train first")
    return found[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the card-corner detector.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--weights", default="yolo11n.pt", help="detector to start from (default: YOLO11n)")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    if args.export_only:
        export(find_weights(args.root, "best.pt"))
        return
    keep_awake(True)
    try:
        if args.resume:
            YOLO(str(find_weights(args.root, "last.pt"))).train(resume=True)
        else:
            YOLO(args.weights).train(
                data=str(args.root / "dataset" / "data.yaml"), epochs=args.epochs, imgsz=IMGSZ, batch=16,
                device="cpu", project=str(args.root / "runs"), name="card_detector", exist_ok=True,
                fliplr=0.0, degrees=0.0, close_mosaic=5, patience=0, seed=0, plots=True)
    finally:
        keep_awake(False)
    export(find_weights(args.root, "best.pt"))


if __name__ == "__main__":
    main()
