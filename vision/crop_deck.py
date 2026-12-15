"""Cut your own deck's cards out of flat photos, for the training pictures.

Run it (in the training environment) with:
    python vision/crop_deck.py --photos deck_photos

In plain words: you photograph each card of your deck lying flat on a dark
table, one card a photo, and list them in deck_photos/cards.csv (one row per
photo: the file name and the card, like "IMG_4616.JPG,5C"). For each photo this:

1. finds the card: of the bright, colourless shapes (the card, but also glare
   on a shiny table), the one most like a filled card-shaped rectangle,
2. straightens it into an upright card picture the same size as the other
   faces (600 x 872 pixels), with rounded corners like a real card,
3. finds the corner index: the rank and suit printed down the card's left
   edge at the top (for the joker, the word JOKER), and the same in the
   bottom-right on the card turned upside down. A deck prints every index the
   same size, so a card whose index box comes out a very different size was
   probably cut out badly: it's left out, with a message, rather than teach
   the detector a wrong box.

The card pictures and their corner boxes go in <root>/sources/own-deck
(outside the repo). make_dataset.py then builds some training pictures from
your real cards, next to the public-domain deck and the drawn faces.
`--sheet` also saves one picture of all the cards with their corner boxes, to
check them by eye.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from card_faces import CARD_H, CARD_W, CLASSES

DEFAULT_ROOT = Path.home() / "500-vision"


CARD_RATIO = CARD_H / CARD_W  # 88 / 63 mm


def _candidates(small: np.ndarray):
    """Bright, colourless, smooth shapes at a range of cut-offs: the card is one of them.

    Glare on a shiny table is bright too, but speckled, so it fails the smooth test.
    """
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    v = hsv[..., 2].astype(np.float32)
    rough = np.sqrt(np.maximum(cv2.blur(v * v, (9, 9)) - cv2.blur(v, (9, 9)) ** 2, 0))  # local spread
    for v_min in (230, 215, 200, 185, 170, 150):
        for s_max in (50, 80):
            mask = ((hsv[..., 2] >= v_min) & (hsv[..., 1] <= s_max) & (rough < 12)).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # drop glare specks
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))  # fill in the printing
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            yield from contours


def _card_likeness(contour, picture_area: float) -> float:
    """How card-like a shape is: a filled rectangle of the right proportions, not tiny. 0 is not at all."""
    area = cv2.contourArea(contour)
    if area < 0.03 * picture_area:
        return 0.0
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    if min(w, h) == 0:
        return 0.0
    fill = area / (w * h)                        # 1 for a perfect rectangle
    ratio = max(w, h) / min(w, h)
    shape = max(0.0, 1 - abs(ratio - CARD_RATIO) / 0.4)
    return fill ** 4 * shape * area ** 0.25      # mostly shape; bigger breaks ties


def find_card(rgb: np.ndarray) -> np.ndarray:
    """The card's 4 corner points in the photo, in order round the card, starting at the top of a long side."""
    scale = 1000 / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    area = small.shape[0] * small.shape[1]
    best = max(_candidates(small), key=lambda c: _card_likeness(c, area))
    if _card_likeness(best, area) == 0:
        raise ValueError("no card found")
    (cx, cy), (w, h), angle = cv2.minAreaRect(best)  # a rectangle around it (its corners are rounded)
    quad = cv2.boxPoints(((cx, cy), (w, h), angle))
    centre = quad.mean(axis=0)
    quad = (centre + (quad - centre) * 1.024) / scale  # the mask stops just short of the card's grey edge
    # Order the points, then turn the card upright (taller than wide).
    s, d = quad.sum(axis=1), np.diff(quad, axis=1)[:, 0]
    tl, br, tr, bl = quad[s.argmin()], quad[s.argmax()], quad[d.argmin()], quad[d.argmax()]
    ordered = np.float32([tl, tr, br, bl])
    if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl):  # lying sideways: start from another corner
        ordered = np.float32([tr, br, bl, tl])
    return ordered


def _paper(rgb: np.ndarray) -> np.ndarray:
    """Where the picture is card paper: bright, colourless and smooth."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    v = hsv[..., 2].astype(np.float32)
    rough = np.sqrt(np.maximum(cv2.blur(v * v, (9, 9)) - cv2.blur(v, (9, 9)) ** 2, 0))
    return (v >= 150) & (hsv[..., 1] <= 80) & (rough < 12)


def straighten(rgb: np.ndarray, quad: np.ndarray) -> Image.Image:
    """The card as an upright CARD_W x CARD_H picture with rounded, see-through corners.

    First a slightly roomy straightening, then it's trimmed to where the paper
    is, row by row and column by column, so no strip of table is left at a side.
    """
    room = 0.06
    target = np.float32([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]])
    centre = quad.mean(axis=0)
    roomy = centre + (quad - centre) * (1 + 2 * room)
    m = cv2.getPerspectiveTransform(roomy.astype(np.float32), target)
    flat = cv2.warpPerspective(rgb, m, (CARD_W, CARD_H), flags=cv2.INTER_AREA)
    paper = _paper(flat)
    # The outermost rows and columns that are mostly paper are the card's edges (gaps inside, like a
    # court card's picture, don't matter: only the first and last count).
    cols = np.nonzero(paper[int(0.1 * CARD_H): int(0.9 * CARD_H)].mean(axis=0) > 0.3)[0]
    rows = np.nonzero(paper[:, int(0.1 * CARD_W): int(0.9 * CARD_W)].mean(axis=1) > 0.3)[0]
    x0, x1, y0, y1 = cols.min(), cols.max() + 1, rows.min(), rows.max() + 1
    flat = cv2.resize(flat[y0:y1, x0:x1], (CARD_W, CARD_H), interpolation=cv2.INTER_LINEAR)
    alpha = Image.new("L", (CARD_W, CARD_H), 0)
    ImageDraw.Draw(alpha).rounded_rectangle((0, 0, CARD_W - 1, CARD_H - 1), radius=32, fill=255)
    image = Image.fromarray(flat).convert("RGBA")
    image.putalpha(alpha)
    return image


def corner_box(image: Image.Image, joker: bool, edge: int = 14) -> tuple:
    """Box around the corner index in the top-left: the column of ink along the card's left edge.

    edge: how many pixels along the top and left to ignore (the card's own edge, shadow).
    """
    rgb = np.asarray(image.convert("RGB")).astype(np.int16)
    paper = np.median(rgb[CARD_H // 3: 2 * CARD_H // 3, : CARD_W // 10].reshape(-1, 3), axis=0)
    ink = (np.abs(rgb - paper).max(axis=2) > 70).astype(np.uint8)
    ink[:edge, :] = ink[:, :edge] = 0
    height = int((0.55 if joker else 0.32) * CARD_H)
    region = ink[:height, : int(0.2 * CARD_W)]
    count, _, stats, _ = cv2.connectedComponentsWithStats(region)
    parts = [stats[i] for i in range(1, count) if stats[i][4] > 60]  # x, y, w, h, area; skip specks
    left = [p for p in parts if p[0] < 0.11 * CARD_W]
    if not left:
        raise ValueError("no corner index found")
    top = min(left, key=lambda p: p[1])
    x0, y0, x1, y1 = top[0], top[1], top[0] + top[2], top[1] + top[3]
    for p in sorted(left, key=lambda p: p[1]):  # add the pieces below it in the same column
        if p is top:
            continue
        overlaps = p[0] < x1 and p[0] + p[2] > x0
        if overlaps and p[1] - y1 < 0.05 * CARD_H:
            x0, x1, y1 = min(x0, p[0]), max(x1, p[0] + p[2]), max(y1, p[1] + p[3])
    pad = 6
    return (int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad))


def _size(box) -> tuple:
    return box[2] - box[0], box[3] - box[1]


def find_corners(faces: dict) -> dict:
    """Both corner boxes of every card: {card: [top-left box, bottom-right box]}.

    A deck prints every index the same size, so a box much bigger or smaller
    than the deck's usual one has picked up the card's edge, a pip or glare:
    it's tried again ignoring more of the edge. The bottom-right corner is found
    the same way on the card turned upside down. If only one corner comes out
    right, the other is its mirror image; if neither does, the card is left out.
    """
    halves = {(card, end): (face if end == 0 else face.rotate(180)) for card, face in faces.items() for end in (0, 1)}
    first = {key: corner_box(img, key[0] == "JK") for key, img in halves.items()}
    sizes = np.array([_size(b) for (card, _), b in first.items() if card != "JK"])
    usual = np.median(sizes, axis=0)
    fits = lambda box: bool(np.all(np.abs(np.array(_size(box)) - usual) <= 0.2 * usual))  # suits differ a bit
    flip = lambda b: [CARD_W - b[2], CARD_H - b[3], CARD_W - b[0], CARD_H - b[1]]
    corners = {}
    for card in faces:
        found = []
        for end in (0, 1):
            box = first[(card, end)]
            if card != "JK" and not fits(box):
                box = None
                for edge in (22, 30, 40):
                    try:
                        retry = corner_box(halves[(card, end)], False, edge)
                    except ValueError:
                        continue
                    if fits(retry):
                        box = retry
                        break
            found.append(None if box is None else [int(v) for v in box])
        top, bottom = found
        if top is None and bottom is None:
            continue
        top = top or bottom    # the turned-over card's top-left box ...
        bottom = bottom or top
        corners[card] = [top, flip(bottom)]  # ... is the upright card's bottom-right box
    return corners


def main() -> None:
    parser = argparse.ArgumentParser(description="Cut your own deck's cards out of flat photos.")
    parser.add_argument("--photos", type=Path, required=True, help="folder with the photos and cards.csv")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--sheet", type=Path, help="also save a picture of every card with its corner boxes")
    args = parser.parse_args()
    out = args.root / "sources" / "own-deck"
    out.mkdir(parents=True, exist_ok=True)
    with open(args.photos / "cards.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    faces, thumbs = {}, []
    for row in rows:
        card = row["card"].upper()
        if card not in CLASSES:
            raise SystemExit(f"{row['photo']}: {card} isn't a card name")
        rgb = np.asarray(ImageOps.exif_transpose(Image.open(args.photos / row["photo"])).convert("RGB"))
        faces[card] = straighten(rgb, find_card(rgb))
    corners = find_corners(faces)
    for card in [c for c in faces if c not in corners]:
        print(f"Left out {card}: its corner index isn't the usual size, so the card was probably cut out "
              "badly (glare joined to the card?). Retake its photo to include it.")
        del faces[card]
    for old in out.glob("*.png"):
        old.unlink()
    for card, face in faces.items():
        face.save(out / f"{card}.png")
        if args.sheet:
            thumb = face.copy()
            draw = ImageDraw.Draw(thumb)
            for box in corners[card]:
                draw.rectangle(box, outline=(0, 200, 0, 255), width=6)
            draw.text((CARD_W // 2 - 40, CARD_H // 2), card, fill=(0, 120, 255, 255), font_size=90)
            thumbs.append(thumb.resize((CARD_W // 4, CARD_H // 4)))
    (out / "corners.json").write_text(json.dumps(corners, indent=1))
    print(f"Saved {len(corners)} cards and their corner boxes in {out}")
    if args.sheet:
        per_row = 11
        sheet = Image.new("RGB", (per_row * CARD_W // 4, -(-len(thumbs) // per_row) * CARD_H // 4), (60, 60, 60))
        for i, t in enumerate(thumbs):
            sheet.paste(t, ((i % per_row) * CARD_W // 4, (i // per_row) * CARD_H // 4), t)
        sheet.save(args.sheet)
        print(f"Saved {args.sheet}")


if __name__ == "__main__":
    main()
