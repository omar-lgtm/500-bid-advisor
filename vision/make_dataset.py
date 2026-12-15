"""Make the training pictures for the card-corner detector.

Run it (in the training environment, see vision/README section of the main README) with:
    python vision/make_dataset.py --train 6000 --val 600

In plain words: there's no free, ready-labelled set of photos of 500 hands, so
we make our own. Each picture is built like a photo of a real hand:

1. A background: a plain or patterned table, wood stripes, felt, clutter.
2. Cards laid out the way people hold or lay them: a fan in the hand (each
   card overlapping the last, so only its top-left corner shows), a row on
   the table, or a loose scatter. All cards in one picture share a deck style:
   the public-domain deck, a drawn deck, or (with --own-deck) your own cards,
   photographed and cut out by crop_deck.py, in OWN_SHARE of the pictures.
3. Shadows under the cards, sometimes a "thumb" over the bottom of the fan.
4. Then the whole picture is tilted (perspective), lit unevenly, blurred,
   given noise and saved as a JPEG at random quality, like a phone photo.

Because the computer placed every card, it knows exactly where each corner
ended up, and whether it's still visible or hidden under another card. So
every picture comes with its labels (YOLO format: class, centre x, centre y,
width, height, all as fractions of the picture size).

The pictures go in a folder outside the repo (default C:/Users/<you>/500-vision),
never in git.
"""

import argparse
import io
import os
import random
import shutil
import urllib.request
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from card_faces import CARD_H, CARD_W, CLASSES, drawn_face, own_deck, vector_deck

SIZE = 640
DEFAULT_ROOT = Path.home() / "500-vision"
DECK_ZIP = "https://github.com/notpeter/Vector-Playing-Cards/archive/refs/heads/master.zip"
OWN_SHARE = 0.4  # share of pictures made with your own deck, when there is one
FIVE_HUNDRED = [c for c in CLASSES if c[:-1] not in ("2", "3", "4") or c in ("4D", "4H")]  # 43 cards, JK too


# ---- the public-domain deck --------------------------------------------------------

def get_vector_deck(root: Path) -> Path:
    """Download the public-domain SVG deck once and render it to PNGs. Returns the PNG folder."""
    png_dir = root / "sources" / "cards-png"
    if len(list(png_dir.glob("*.png"))) >= 54:
        return png_dir
    import pymupdf  # only needed here
    png_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DECK_ZIP, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for member in archive.namelist():
        if member.endswith(".svg") and "/cards-svg/" in member:
            page = pymupdf.open(stream=archive.read(member), filetype="svg")[0]
            zoom = CARD_W / page.rect.width
            page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=True).save(
                png_dir / (Path(member).stem + ".png"))
    return png_dir


# ---- backgrounds --------------------------------------------------------------------

def background(rng: random.Random) -> np.ndarray:
    nrng = np.random.default_rng(rng.randrange(2**32))
    base = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
    kind = rng.choice(["plain", "noise", "wood", "gradient", "clutter"])
    img = np.ones((SIZE, SIZE, 3), np.float32) * base
    if kind == "noise":  # felt, carpet, fabric
        noise = cv2.GaussianBlur(nrng.normal(0, 1, (SIZE, SIZE)).astype(np.float32), (0, 0), rng.uniform(1, 6))
        img += noise[..., None] * rng.uniform(10, 40)
    elif kind == "wood":
        y = np.arange(SIZE, dtype=np.float32)[:, None]
        x = np.arange(SIZE, dtype=np.float32)[None, :]
        grain = np.sin((y + 15 * np.sin(x / rng.uniform(40, 120))) / rng.uniform(2, 8))
        img = img * 0.8 + grain[..., None] * rng.uniform(10, 30) + np.array([40, 20, 0], np.float32)
    elif kind == "gradient":
        other = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
        t = np.linspace(0, 1, SIZE, dtype=np.float32)[:, None, None]
        img = (1 - t) * base + t * other
        img = np.broadcast_to(img, (SIZE, SIZE, 3)).copy()
    elif kind == "clutter":  # random shapes: other things on the table
        for _ in range(rng.randint(5, 25)):
            colour = [rng.randint(0, 255) for _ in range(3)]
            centre = (rng.randrange(SIZE), rng.randrange(SIZE))
            if rng.random() < 0.5:
                cv2.circle(img, centre, rng.randint(10, 120), colour, -1)
            else:
                cv2.rectangle(img, centre, (centre[0] + rng.randint(-150, 150), centre[1] + rng.randint(-150, 150)),
                              colour, -1)
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 3))
    return np.clip(img, 0, 255)


# ---- laying out cards ---------------------------------------------------------------

def placement(cx, cy, height, angle_deg) -> np.ndarray:
    """3x3 matrix taking card pixels to picture pixels: scale to `height`, turn, centre at (cx, cy)."""
    s = height / CARD_H
    a = np.deg2rad(angle_deg)
    c, si = np.cos(a) * s, np.sin(a) * s
    # Turn around the card's own centre, then move it.
    return np.array([[c, -si, cx - c * CARD_W / 2 + si * CARD_H / 2],
                     [si, c, cy - si * CARD_W / 2 - c * CARD_H / 2],
                     [0, 0, 1]], np.float32)


def layout(rng: random.Random, n: int, kinds=None) -> list[np.ndarray]:
    kind = rng.choices(["fan", "row", "loose"], weights=[6, 3, 1.5])[0] if kinds is None else rng.choice(kinds)
    turn = rng.choice([0] * 6 + [180]) + rng.uniform(-25, 25)  # the whole hand; sometimes upside down
    mats = []
    if kind == "fan":
        height = rng.uniform(190, 320)
        step = rng.uniform(4.5, 9.0)
        radius = height * rng.uniform(0.55, 0.95)
        pivot = np.array([SIZE / 2 + rng.uniform(-60, 60), SIZE / 2 + radius * 0.55 + rng.uniform(-40, 60)])
        for i in range(n):
            a = (i - (n - 1) / 2) * step + rng.uniform(-1, 1)
            offset = np.array([np.sin(np.deg2rad(a)), -np.cos(np.deg2rad(a))]) * radius
            cx, cy = pivot + offset
            mats.append(placement(cx, cy, height, a))
    elif kind == "row":
        height = rng.uniform(150, 260)
        width = height * CARD_W / CARD_H
        step = width * rng.uniform(0.22, 0.6)
        x0 = SIZE / 2 - step * (n - 1) / 2
        y = SIZE / 2 + rng.uniform(-40, 40)
        for i in range(n):
            mats.append(placement(x0 + i * step, y + rng.uniform(-8, 8), height, rng.uniform(-6, 6)))
    else:
        height = rng.uniform(140, 240)
        for _ in range(n):
            mats.append(placement(rng.uniform(60, SIZE - 60), rng.uniform(60, SIZE - 60), height, rng.uniform(0, 360)))
    # Turn the whole layout around the picture centre.
    whole = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), -turn, rng.uniform(0.85, 1.1))
    whole = np.vstack([whole, [0, 0, 1]]).astype(np.float32)
    return [whole @ m for m in mats]


def corner_quad(box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def transform(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(points[None], m)[0]


# ---- one picture --------------------------------------------------------------------

def make_scene(rng: random.Random, deck_faces: dict, names=None, kinds=None,
               own_faces: dict | None = None) -> tuple[np.ndarray, list]:
    """A picture (RGB uint8) and its labels [(class, quad of 4 points), ...].

    names: the cards to show (default: random); kinds: layouts to pick from (default: any);
    own_faces: your own deck's cards, used in OWN_SHARE of the pictures (default: none).
    Without own_faces it makes exactly the same pictures as before, so old test sets stay the same.
    """
    canvas = background(rng)
    owner = np.full((SIZE, SIZE), -1, np.int16)  # which card is on top at each pixel
    if names is None:
        n = rng.choices([10, rng.randint(3, 13)], weights=[3, 2])[0]
        pool = FIVE_HUNDRED if rng.random() < 0.8 else CLASSES
        names = rng.sample(pool, n)
    n = len(names)
    own = bool(own_faces) and rng.random() < OWN_SHARE
    if own and not set(names) <= set(own_faces):  # your deck has only its own cards (no 2s or 3s)
        names = rng.sample(sorted(own_faces), min(n, len(own_faces)))
        n = len(names)
    style = rng.randrange(10**9) if rng.random() < 0.6 else None  # None: the public-domain deck
    mats = layout(rng, n, kinds)
    corners = []
    for i, (name, m) in enumerate(zip(names, mats)):
        if own:
            face = own_faces[name]
        else:
            face = deck_faces[name] if style is None else drawn_face(name, random.Random(style))  # same style
        rgba = np.asarray(face.image, np.float32)
        warped = cv2.warpPerspective(rgba, m, (SIZE, SIZE), flags=cv2.INTER_AREA if m[0, 0] < 1 else cv2.INTER_LINEAR)
        alpha = warped[..., 3:] / 255.0
        shadow = cv2.GaussianBlur(np.roll(alpha[..., 0], (rng.randint(2, 8), rng.randint(1, 6)), (0, 1)), (0, 0), 4)
        canvas *= 1 - 0.35 * shadow[..., None]
        canvas = canvas * (1 - alpha) + warped[..., :3] * alpha
        owner[alpha[..., 0] > 0.5] = i
        corners += [(i, name, transform(corner_quad(box), m)) for box in face.corners]

    if rng.random() < 0.35:  # a thumb or fingers over part of the hand
        skin = np.array([rng.randint(150, 240), rng.randint(100, 190), rng.randint(70, 160)], np.float32)
        for _ in range(rng.randint(1, 3)):
            mask = np.zeros((SIZE, SIZE), np.uint8)
            centre = (rng.randrange(80, SIZE - 80), rng.randrange(SIZE // 2, SIZE))
            cv2.ellipse(mask, centre, (rng.randint(30, 70), rng.randint(60, 130)), rng.uniform(0, 180), 0, 360, 255, -1)
            m = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 2)[..., None]
            canvas = canvas * (1 - m) + skin * m
            owner[mask > 127] = -2

    labels = []
    for i, name, quad in corners:
        mask = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillConvexPoly(mask, quad.round().astype(np.int32), 1)
        area = cv2.contourArea(quad)
        inside = mask.sum()
        if area < 40 or inside < 0.9 * area:  # too small, or partly off the picture
            continue
        if (owner[mask == 1] == i).mean() >= 0.7:  # at least 70% of the corner can be seen
            labels.append((name, quad))
    return np.clip(canvas, 0, 255).astype(np.uint8), labels


def camera(rng: random.Random, img: np.ndarray, labels: list) -> tuple[np.ndarray, list]:
    """Make it look like a phone photo: tilt, uneven light, colour cast, blur, noise, JPEG."""
    nrng = np.random.default_rng(rng.randrange(2**32))
    jitter = SIZE * rng.uniform(0, 0.09)
    src = np.float32([[0, 0], [SIZE, 0], [SIZE, SIZE], [0, SIZE]])
    dst = src + np.float32([[rng.uniform(-jitter, jitter) for _ in range(2)] for _ in range(4)])
    tilt = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(img, tilt, (SIZE, SIZE), borderMode=cv2.BORDER_REFLECT)
    labels = [(name, transform(quad, tilt)) for name, quad in labels]

    f = img.astype(np.float32)
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / SIZE
    light = 1 + rng.uniform(-0.35, 0.25) * ((x - rng.random()) ** 2 + (y - rng.random()) ** 2)
    f *= light[..., None] * rng.uniform(0.6, 1.25)
    f *= np.array([rng.uniform(0.85, 1.15) for _ in range(3)], np.float32)  # warm or cool light
    f = (f - 128) * rng.uniform(0.75, 1.2) + 128
    if rng.random() < 0.5:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.3, 1.6))
    if rng.random() < 0.15:  # a little camera shake
        k = rng.choice([3, 5, 7])
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1 / k
        kernel = cv2.warpAffine(kernel, cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1),
                                (k, k))
        f = cv2.filter2D(f, -1, kernel / max(kernel.sum(), 1e-6))
    f += nrng.normal(0, rng.uniform(0, 8), f.shape)
    img = np.clip(f, 0, 255).astype(np.uint8)
    ok, jpeg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, rng.randint(40, 95)])
    return cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), labels


def yolo_lines(labels: list) -> list[str]:
    lines = []
    for name, quad in labels:
        x0, y0 = np.clip(quad.min(axis=0), 0, SIZE)
        x1, y1 = np.clip(quad.max(axis=0), 0, SIZE)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        lines.append(f"{CLASSES.index(name)} {(x0 + x1) / 2 / SIZE:.5f} {(y0 + y1) / 2 / SIZE:.5f} "
                     f"{(x1 - x0) / SIZE:.5f} {(y1 - y0) / SIZE:.5f}")
    return lines


_FACES = _OWN = None  # each worker process loads the decks once


def _init_worker(png_dir: Path, own_dir: Path | None) -> None:
    global _FACES, _OWN
    _FACES = {f.name: f for f in vector_deck(png_dir)}
    _OWN = {f.name: f for f in own_deck(own_dir)} if own_dir else None


def _make_one(job) -> int:
    split, k, seed, images, labels_dir = job
    rng = random.Random(seed * 1_000_003 + k)  # picture k is always the same picture
    img, labels = camera(rng, *make_scene(rng, _FACES, own_faces=_OWN))
    lines = yolo_lines(labels)
    Image.fromarray(img).save(images / f"{split}_{k:05d}.jpg", quality=95)
    (labels_dir / f"{split}_{k:05d}.txt").write_text("\n".join(lines))
    return len(lines)


def write_split(out: Path, split: str, count: int, seed: int, png_dir: Path, workers: int,
                own_dir: Path | None = None) -> int:
    images, labels_dir = out / "images" / split, out / "labels" / split
    for folder in (images, labels_dir):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    jobs = [(split, k, seed, images, labels_dir) for k in range(count)]
    with Pool(workers, initializer=_init_worker, initargs=(png_dir, own_dir)) as pool:
        return sum(pool.imap_unordered(_make_one, jobs, chunksize=16))


def main() -> None:
    parser = argparse.ArgumentParser(description="Make synthetic training pictures for the card detector.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--train", type=int, default=6000)
    parser.add_argument("--val", type=int, default=600)
    parser.add_argument("--own-deck", action="store_true",
                        help="also use your own cards, from crop_deck.py (<root>/sources/own-deck)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    png_dir = get_vector_deck(args.root)
    own_dir = args.root / "sources" / "own-deck" if args.own_deck else None
    if own_dir and not (own_dir / "corners.json").exists():
        raise SystemExit(f"No cut-out cards in {own_dir}: run crop_deck.py first")
    out = args.root / "dataset"
    for split, count, seed in (("train", args.train, 1), ("val", args.val, 2)):
        corners = write_split(out, split, count, seed, png_dir, args.workers, own_dir)
        print(f"{split}: {count} pictures, {corners} labelled corners")
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    (out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    print(f"Wrote {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
