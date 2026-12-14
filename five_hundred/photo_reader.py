"""Read a 500 hand from a photo.

In plain words:
1. The detector (models/card_detector.onnx, trained by vision/train.py) looks
   at the photo shrunk to 512 x 512 and suggests thousands of boxes, each with
   a score for every card ("how sure am I this box is the corner of the 7 of
   clubs?"). We keep boxes scoring at least `min_score`.
2. Overlapping boxes are the same corner seen several times, so only the
   best one is kept ("non-maximum suppression").
3. From corners to a hand (`corners_to_hand`):
   - The hand: corners close together form groups, and the biggest, surest
     group is the fanned hand. Cards found only away from it (a card lying on
     the table, a box on the laptop screen) come last, so they're used only if
     the hand itself can't fill 10 cards.
   - Every card has two corners, and a 500 deck has only one of each card,
     so corners with the same name are the same card. But two corners side by
     side with the same name must be two different cards: the weaker one was
     misread.
   - The 10-card rule: a hand is exactly 10 different cards of the 43-card
     deck. If fewer than 10 are read surely, the gaps are filled with the
     detector's next-best guesses for the boxes it wasn't sure about, never a
     card already in the hand and never a card outside the 500 deck. These
     guesses are flagged so the app can ask you to check them first.
   Cards that aren't in the 500 deck (a 2, a black 4 ...) are set aside.

It needs only numpy, Pillow and onnxruntime, not PyTorch, so it runs in the
online app.
"""

import ast
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .cards import make_deck

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "card_detector.onnx"
HAND_SIZE = 10
DECK_NAMES = {str(c) for c in make_deck()}  # the 43 cards of the 500 deck, as "AS", "10H", "JK"

SURE = 0.35       # a box at least this sure is a read; less sure boxes only fill gaps (10-card rule)
LOWEST = 0.10     # the detector keeps boxes down to this score, as gap-filling guesses
GUESS_FLOOR = 0.05  # a next-best guess must score at least this to fill a gap
GROUP_GAP = 2.5   # corners closer than 2.5 corner-sizes (centre to centre) are in the same group
SIDE_BY_SIDE = 1.5  # two corners with the same name closer than this are two different cards


@dataclass
class Detection:
    card: str        # e.g. "10H", "JK"
    score: float     # 0 to 1
    box: tuple       # (x0, y0, x1, y1) in the original photo's pixels
    others: tuple = ()  # next-best guesses for this box: (("QD", 0.2), ("9D", 0.05)), best first


@dataclass
class HandReading:
    cards: list[str]                       # up to 10 cards of the 500 deck, most certain first
    scores: dict[str, float]               # card -> how sure the detector is
    not_in_deck: list[str] = field(default_factory=list)  # e.g. a 2 of spades: not a 500 card
    extra: list[str] = field(default_factory=list)        # 500 cards seen but not used: beyond 10, or off the hand
    detections: list[Detection] = field(default_factory=list)
    guessed: list[str] = field(default_factory=list)      # cards in `cards` filled in by the 10-card rule
    used: dict[str, list[Detection]] = field(default_factory=dict)  # card -> the boxes it was read from


def _centre(d: Detection) -> tuple[float, float]:
    return (d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2


def _gap(a: Detection, b: Detection) -> float:
    """Distance between two corners' centres, in corner-sizes (so it doesn't depend on the photo's size)."""
    (ax, ay), (bx, by) = _centre(a), _centre(b)
    size = (max(a.box[2] - a.box[0], a.box[3] - a.box[1]) + max(b.box[2] - b.box[0], b.box[3] - b.box[1])) / 2
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / max(size, 1e-9)


def main_group(detections: list[Detection]) -> set[int]:
    """Indices of the corners in the hand's group.

    Corners link up when they're within GROUP_GAP of each other, and chains of
    links make a group (like the corners along a fan). The group with the
    biggest total score is the hand.
    """
    parent = list(range(len(detections)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(detections)):
        for j in range(i + 1, len(detections)):
            if _gap(detections[i], detections[j]) < GROUP_GAP:
                parent[root(i)] = root(j)
    totals: dict[int, float] = {}
    for i, d in enumerate(detections):
        totals[root(i)] = totals.get(root(i), 0.0) + d.score
    if not totals:
        return set()
    best = max(totals, key=totals.get)
    return {i for i in range(len(detections)) if root(i) == best}


def corners_to_hand(detections: list[Detection], hand_size: int = HAND_SIZE) -> HandReading:
    """From corner boxes to the most likely hand of `hand_size` different 500 cards."""
    sure = [d for d in detections if d.score >= SURE]
    unsure = [d for d in detections if d.score < SURE]
    group = [sure[i] for i in main_group(sure)]
    in_hand_area = lambda d: any(d is g or _gap(d, g) < GROUP_GAP for g in group)

    # 1. Sure reads, surest first. A card's corners merge: seen twice is more certain.
    boxes: dict[str, list[Detection]] = {}
    not_in_deck: dict[str, float] = {}
    spare: list[Detection] = []       # sure boxes whose own name can't be used: may fill a gap with a next-best guess
    for d in sorted(sure, key=lambda d: -d.score):
        if d.card not in DECK_NAMES:
            not_in_deck[d.card] = max(not_in_deck.get(d.card, 0.0), d.score)
            spare.append(d)
        elif any(_gap(d, k) < SIDE_BY_SIDE for k in boxes.get(d.card, [])):
            spare.append(d)           # a neighbour with the same name: a different card, misread
        else:
            boxes.setdefault(d.card, []).append(d)
    scores = {}
    for card, seen in boxes.items():
        miss = 1.0
        for d in seen:
            miss *= 1 - d.score
        scores[card] = 1 - miss
    on_hand = {c for c, seen in boxes.items() if any(in_hand_area(d) for d in seen)}
    hand = sorted(on_hand, key=scores.get, reverse=True)[:hand_size]
    used = {c: list(boxes[c]) for c in hand}
    taken = lambda d: any(d is u for seen in used.values() for u in seen)

    # 2. The 10-card rule: fill the gaps with the best guesses that make 10 different 500 cards,
    #    first from the hand's area, then (3.) sure reads away from it, then guesses away from it.
    def guesses(near: bool):
        options = []
        for d in spare + unsure + [d for c, seen in boxes.items() if c not in hand for d in seen]:
            if in_hand_area(d) == near:
                for card, s in ((d.card, d.score),) + tuple(d.others):
                    if card in DECK_NAMES and s >= GUESS_FLOOR:
                        options.append((s, card, d))
        return sorted(options, key=lambda o: -o[0])

    off_hand = sorted((c for c in boxes if c not in on_hand), key=scores.get, reverse=True)
    guessed = []
    for options in (guesses(True), [(scores[c], c, None) for c in off_hand], guesses(False)):
        for s, card, d in options:
            if len(hand) >= hand_size:
                break
            if card in hand or (d is not None and taken(d)):
                continue
            hand.append(card)
            scores[card] = max(scores.get(card, 0.0), s)
            if d is None:
                used[card] = list(boxes[card])
            else:
                used[card] = [d]
                if not (card == d.card and d.score >= SURE):
                    guessed.append(card)
    extra = [c for c in sorted(boxes, key=scores.get, reverse=True) if c not in hand]
    return HandReading(cards=hand, scores=scores, not_in_deck=sorted(not_in_deck, key=not_in_deck.get, reverse=True),
                       extra=extra, detections=detections, guessed=guessed, used=used)


def iou(box, boxes: np.ndarray) -> np.ndarray:
    """How much `box` overlaps each of `boxes`: shared area / combined area (0 to 1)."""
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    shared = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return shared / (area(box) + area(boxes) - shared + 1e-9)


def non_max_suppression(boxes: np.ndarray, scores: np.ndarray, overlap: float = 0.5) -> list[int]:
    """Indices of the boxes to keep: the best box wins, boxes overlapping it a lot are dropped.

    It ignores the class on purpose: one corner on the photo is one card, so two
    different guesses on the same spot shouldn't both survive.
    """
    order = list(np.argsort(-scores))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        if order:
            rest = np.array(order)
            order = list(rest[iou(boxes[i], boxes[rest]) < overlap])
    return keep


def decode(output: np.ndarray, names: list[str], min_score: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """YOLO's raw output (1, 4 + classes, candidates) -> boxes (x0, y0, x1, y1), scores, class indices,
    and every class's score for each box (for the next-best guesses)."""
    out = output[0].T                        # one row per candidate box
    scores_all = out[:, 4:4 + len(names)]
    classes = scores_all.argmax(axis=1)
    scores = scores_all[np.arange(len(out)), classes]
    keep = scores >= min_score
    cx, cy, w, h = out[keep, :4].T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return boxes, scores[keep], classes[keep], scores_all[keep]


class PhotoReader:
    """Loads the detector once; read(photo) gives a HandReading."""

    def __init__(self, path=MODEL_PATH):
        import onnxruntime  # imported here so the rest of the project works without it
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta["names"])                 # {0: 'AS', 1: '2S', ...}
        self.names = [names[i] for i in range(len(names))]
        self.size = self.session.get_inputs()[0].shape[2]       # 512

    def _letterbox(self, image: Image.Image) -> tuple[np.ndarray, float, tuple]:
        """Shrink to fit size x size without stretching, padding with grey like YOLO's training."""
        scale = self.size / max(image.size)
        resized = image.resize((round(image.width * scale), round(image.height * scale)), Image.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        pad = ((self.size - resized.width) // 2, (self.size - resized.height) // 2)
        canvas.paste(resized, pad)
        pixels = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255.0
        return pixels, scale, pad

    def detect(self, image: Image.Image, min_score: float = LOWEST) -> list[Detection]:
        image = ImageOps.exif_transpose(image).convert("RGB")  # phone photos store their rotation separately
        pixels, scale, pad = self._letterbox(image)
        (output,) = self.session.run(None, {self.session.get_inputs()[0].name: pixels})
        return self.detections_from(output, scale, pad, min_score)

    def detections_from(self, output: np.ndarray, scale: float, pad: tuple, min_score: float = LOWEST) -> list[Detection]:
        """The detector's raw output -> boxes in the photo's pixels, each with its next-best guesses."""
        boxes, scores, classes, every = decode(output, self.names, min_score)
        found = []
        for i in non_max_suppression(boxes, scores):
            x0, y0, x1, y1 = boxes[i]
            box = ((x0 - pad[0]) / scale, (y0 - pad[1]) / scale, (x1 - pad[0]) / scale, (y1 - pad[1]) / scale)
            others = tuple((self.names[j], round(float(every[i][j]), 3))
                           for j in np.argsort(-every[i])[1:4] if every[i][j] >= GUESS_FLOOR)
            found.append(Detection(self.names[classes[i]], float(scores[i]), tuple(round(float(v), 1) for v in box),
                                   others))
        return found

    def read(self, image: Image.Image) -> HandReading:
        return corners_to_hand(self.detect(image))


def draw_reading(image: Image.Image, reading: HandReading) -> Image.Image:
    """The photo with a box and name on every corner found.

    Green: read and used. Orange: a guess filled in by the 10-card rule (labelled
    with the guess). Grey: a sure read that wasn't used. Unsure boxes that
    weren't used aren't drawn.
    """
    image = ImageOps.exif_transpose(image).convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(2, round(max(image.size) / 300))
    font = ImageFont.load_default(size=8 * width)
    labels = {id(d): card for card, seen in reading.used.items() for d in seen}
    for d in reading.detections:
        if id(d) in labels:
            label = labels[id(d)]
            colour = (255, 140, 0) if label in reading.guessed else (0, 200, 0)
        elif d.score >= SURE:
            label, colour = d.card, (150, 150, 150)
        else:
            continue
        draw.rectangle(d.box, outline=colour, width=width)
        draw.text((d.box[0], max(0, d.box[1] - 9 * width)), label, fill=colour, font=font)
    return image
