"""Read a 500 hand from a photo.

In plain words:
1. The detector (models/card_detector.onnx, trained by vision/train.py) looks
   at the photo shrunk to 512 x 512 and suggests thousands of boxes, each with
   a score for every card ("how sure am I this box is the corner of the 7 of
   clubs?"). We keep boxes scoring at least `min_score`.
2. Overlapping boxes are the same corner seen several times, so only the
   best one is kept ("non-maximum suppression").
3. From corners to a hand: every card has two corners, and a 500 deck has only
   one of each card, so all corners with the same name are the same card.
   Cards that aren't in the 500 deck (a 2, a black 4 ...) are set aside. If
   more than 10 cards are found, the 10 most certain are kept.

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


@dataclass
class Detection:
    card: str        # e.g. "10H", "JK"
    score: float     # 0 to 1
    box: tuple       # (x0, y0, x1, y1) in the original photo's pixels


@dataclass
class HandReading:
    cards: list[str]                       # up to 10 cards of the 500 deck, most certain first
    scores: dict[str, float]               # card -> how sure the detector is
    not_in_deck: list[str] = field(default_factory=list)  # e.g. a 2 of spades: not a 500 card
    extra: list[str] = field(default_factory=list)        # 500 cards beyond the best 10
    detections: list[Detection] = field(default_factory=list)


def corners_to_hand(detections: list[Detection], hand_size: int = HAND_SIZE) -> HandReading:
    """Merge corners of the same card, drop cards not in the 500 deck, keep the best `hand_size`."""
    best: dict[str, float] = {}
    for d in detections:
        # Two corners of one card: being seen twice makes it more certain.
        best[d.card] = 1 - (1 - best.get(d.card, 0.0)) * (1 - d.score)
    ranked = sorted(best, key=best.get, reverse=True)
    in_deck = [c for c in ranked if c in DECK_NAMES]
    return HandReading(cards=in_deck[:hand_size], scores={c: best[c] for c in ranked},
                       not_in_deck=[c for c in ranked if c not in DECK_NAMES],
                       extra=in_deck[hand_size:], detections=detections)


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


def decode(output: np.ndarray, names: list[str], min_score: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """YOLO's raw output (1, 4 + classes, candidates) -> boxes (x0, y0, x1, y1), scores, class indices."""
    out = output[0].T                        # one row per candidate box
    scores_all = out[:, 4:4 + len(names)]
    classes = scores_all.argmax(axis=1)
    scores = scores_all[np.arange(len(out)), classes]
    keep = scores >= min_score
    cx, cy, w, h = out[keep, :4].T
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    return boxes, scores[keep], classes[keep]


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

    def detect(self, image: Image.Image, min_score: float = 0.35) -> list[Detection]:
        image = ImageOps.exif_transpose(image).convert("RGB")  # phone photos store their rotation separately
        pixels, scale, pad = self._letterbox(image)
        (output,) = self.session.run(None, {self.session.get_inputs()[0].name: pixels})
        boxes, scores, classes = decode(output, self.names, min_score)
        found = []
        for i in non_max_suppression(boxes, scores):
            x0, y0, x1, y1 = boxes[i]
            box = ((x0 - pad[0]) / scale, (y0 - pad[1]) / scale, (x1 - pad[0]) / scale, (y1 - pad[1]) / scale)
            found.append(Detection(self.names[classes[i]], float(scores[i]), tuple(round(float(v), 1) for v in box)))
        return found

    def read(self, image: Image.Image, min_score: float = 0.35) -> HandReading:
        return corners_to_hand(self.detect(image, min_score))


def draw_reading(image: Image.Image, reading: HandReading) -> Image.Image:
    """The photo with a box and name on every corner found (green: in the hand, grey: not used)."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(2, round(max(image.size) / 300))
    font = ImageFont.load_default(size=8 * width)
    for d in reading.detections:
        colour = (0, 200, 0) if d.card in reading.cards else (150, 150, 150)
        draw.rectangle(d.box, outline=colour, width=width)
        draw.text((d.box[0], max(0, d.box[1] - 9 * width)), d.card, fill=colour, font=font)
    return image
