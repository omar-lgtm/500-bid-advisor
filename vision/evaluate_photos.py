"""How well does the photo reader read whole hands?

Real photos (the honest test):
    python vision/evaluate_photos.py --photos my_photos --template   # writes my_photos/hands.csv to fill in
    python vision/evaluate_photos.py --photos my_photos              # reads every photo and scores it

  hands.csv has one row per photo: the file name, and the 10 cards really in
  it, like "AS KH 10D JK ...". Take the photos however you'd really use the app:
  hand fanned or laid on the table, normal light, phone held normally.

Synthetic hands (until the real photos exist):
    python vision/evaluate_photos.py --synthetic 300

  Makes 300 new pictures of 10-card hands (never used in training), each card
  with at least one corner showing, and scores them the same way.

The scores, in plain words:
  all 10 right    the share of photos where the reader got the exact hand:
                  nothing missed, nothing wrong. This is the number that matters,
                  because one wrong card changes the advice.
  cards found     of all the cards really in the photos, the share it read.
  cards correct   of all the cards it read, the share that were really there.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from five_hundred.photo_reader import MODEL_PATH, PhotoReader  # noqa: E402

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".heic", ".webp"}


def score(results: list[tuple[str, set, set]]) -> dict:
    """results: (photo name, true cards, cards read) for each photo."""
    found = sum(len(true & read) for _, true, read in results)
    return {
        "photos": len(results),
        "all 10 right": sum(true == read for _, true, read in results) / len(results),
        "cards found": found / max(1, sum(len(true) for _, true, _ in results)),
        "cards correct": found / max(1, sum(len(read) for _, _, read in results)),
        "average mistakes": sum(len(true ^ read) for _, true, read in results) / len(results),
    }


def report(results: list[tuple[str, set, set]], show: int = 15) -> str:
    s = score(results)
    lines = [f"{s['photos']} photos: all 10 right in {s['all 10 right']:.0%}; "
             f"cards found {s['cards found']:.1%}; cards correct {s['cards correct']:.1%}; "
             f"{s['average mistakes']:.2f} mistakes per photo on average"]
    wrong = [(name, true - read, read - true) for name, true, read in results if true != read]
    if wrong:
        lines.append("Mistakes (missed / read but not there):")
        for name, missed, extra in wrong[:show]:
            lines.append(f"  {name}: missed {' '.join(sorted(missed)) or '-'}; "
                         f"wrong {' '.join(sorted(extra)) or '-'}")
        if len(wrong) > show:
            lines.append(f"  ... and {len(wrong) - show} more")
    return "\n".join(lines)


def real_photos(folder: Path, reader: PhotoReader) -> list[tuple[str, set, set]]:
    from PIL import Image
    try:
        from pillow_heif import register_heif_opener  # iPhone photos, if installed
        register_heif_opener()
    except ImportError:
        pass
    results = []
    with open(folder / "hands.csv", newline="") as f:
        for row in csv.DictReader(f):
            true = set(row["cards"].upper().split())
            if len(true) != 10:
                raise SystemExit(f"{row['photo']}: hands.csv lists {len(true)} cards, not 10")
            read = set(reader.read(Image.open(folder / row["photo"])).cards)
            results.append((row["photo"], true, read))
    return results


def write_template(folder: Path) -> None:
    photos = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in PHOTO_TYPES)
    path = folder / "hands.csv"
    if path.exists():
        raise SystemExit(f"{path} already exists: not overwriting it")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["photo", "cards"])
        writer.writerows([p, ""] for p in photos)
    print(f"Wrote {path} with {len(photos)} photos. Type each photo's 10 cards, e.g. AS KH 10D JK ...")


def synthetic_hands(count: int, reader: PhotoReader, seed: int = 77) -> list[tuple[str, set, set]]:
    """New synthetic 10-card hands, each card with a corner showing."""
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_dataset as md
    from card_faces import vector_deck

    faces = {f.name: f for f in vector_deck(md.get_vector_deck(md.DEFAULT_ROOT))}
    results, k = [], 0
    while len(results) < count:
        rng = random.Random(seed * 1_000_003 + k)
        k += 1
        names = rng.sample(md.FIVE_HUNDRED, 10)
        img, labels = md.make_scene(rng, faces, names=names, kinds=["fan", "row"])
        if {name for name, _ in labels} != set(names):
            continue  # a card is completely hidden: no reader could get it, so skip this picture
        img, _ = md.camera(rng, img, labels)
        read = set(reader.read(Image.fromarray(img)).cards)
        results.append((f"synthetic {k}", set(names), read))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the photo reader on whole hands.")
    parser.add_argument("--photos", type=Path, help="folder of real photos with hands.csv")
    parser.add_argument("--template", action="store_true", help="write hands.csv to fill in")
    parser.add_argument("--synthetic", type=int, default=0, help="score this many synthetic hands")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    if args.photos and args.template:
        write_template(args.photos)
        return
    reader = PhotoReader(args.model)
    if args.photos:
        print("Real photos:\n" + report(real_photos(args.photos, reader)))
    if args.synthetic:
        print("Synthetic hands:\n" + report(synthetic_hands(args.synthetic, reader)))


if __name__ == "__main__":
    main()
