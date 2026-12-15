"""Card faces for the training pictures, and where each card's corner index is.

In plain words: the detector learns to find a card's *corner index* (the rank
and suit printed in the corner, like "10" over a heart). Each card has two:
top-left, and the same one turned upside down in the bottom-right. This file
makes card faces and says exactly where those two corners are, so every
training picture comes with its labels for free.

Three kinds of faces, so the detector doesn't just learn one deck's look:
* the public-domain "Vector Playing Cards" deck (52 cards and a joker),
* faces drawn here with Windows fonts: different fonts, sizes and corner layouts, and
* if you've photographed your own deck (vision/crop_deck.py), your real cards.

Classes: all 52 cards plus the joker (53), named like the rest of the project
("AS", "10H", "JK"). Cards that aren't in the 500 deck (2s, 3s, black 4s)
are learned too, so they're recognised and then thrown away, rather than
being mistaken for a card that looks similar.
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["S", "C", "D", "H"]
CLASSES = [r + s for s in SUITS for r in RANKS] + ["JK"]
CARD_W, CARD_H = 600, 872  # pixels; real cards are 63 x 88 mm
FONT_DIR = Path("C:/Windows/Fonts")
RANK_FONTS = ["arial.ttf", "arialbd.ttf", "times.ttf", "timesbd.ttf", "georgia.ttf", "georgiab.ttf",
              "verdana.ttf", "verdanab.ttf", "calibri.ttf", "calibrib.ttf", "segoeui.ttf", "segoeuib.ttf",
              "tahoma.ttf", "tahomabd.ttf", "trebuc.ttf", "trebucbd.ttf", "BOOKOS.TTF", "CENTURY.TTF",
              "pala.ttf", "palab.ttf", "GARA.TTF", "impact.ttf", "bahnschrift.ttf", "framd.ttf",
              "consola.ttf", "constan.ttf", "corbel.ttf", "Candara.ttf"]
SUIT_FONTS = ["seguisym.ttf", "arial.ttf", "times.ttf"]  # these have the ♠ ♣ ♦ ♥ shapes
SUIT_CHARS = {"S": "\u2660", "C": "\u2663", "D": "\u2666", "H": "\u2665"}
RED = {"D", "H"}


@dataclass
class Face:
    """A card picture (RGBA, CARD_W x CARD_H) and its corner boxes (x0, y0, x1, y1) in pixels."""
    name: str
    image: Image.Image
    corners: list


def _ink_box(alpha_rgb: np.ndarray, x1: int, y1: int, pad: int = 6):
    """Box around the non-white, non-transparent pixels in the top-left x1 by y1 region."""
    region = alpha_rgb[:y1, :x1]
    ink = (region[..., 3] > 128) & (region[..., :3].min(axis=2) < 180)
    ink[:12, :] = ink[:, :12] = False  # ignore the card's own border
    ys, xs = np.nonzero(ink)
    return (max(0, xs.min() - pad), max(0, ys.min() - pad), xs.max() + pad, ys.max() + pad)


def _two_corners(box):
    """The top-left box and its upside-down twin in the bottom-right."""
    x0, y0, x1, y1 = box
    return [box, (CARD_W - x1, CARD_H - y1, CARD_W - x0, CARD_H - y0)]


def vector_deck(png_dir: Path) -> list[Face]:
    """The public-domain deck, rendered to PNG by make_dataset.py."""
    faces = []
    for name in CLASSES:
        file = png_dir / ("Joker2.png" if name == "JK" else f"{name}.png")
        image = Image.open(file).convert("RGBA").resize((CARD_W, CARD_H))
        pixels = np.asarray(image)
        # The index sits left of the picture frame on court cards (about 12% of the width).
        box = _ink_box(pixels, int(0.125 * CARD_W), int((0.58 if name == "JK" else 0.30) * CARD_H))
        faces.append(Face(name, image, _two_corners(box)))
    return faces


def own_deck(folder: Path) -> list[Face]:
    """Your own cards, cut out of photos by crop_deck.py (only the cards it saved)."""
    corners = json.loads((folder / "corners.json").read_text())
    return [Face(name, Image.open(folder / f"{name}.png").convert("RGBA"), [tuple(b) for b in boxes])
            for name, boxes in corners.items()]


def _font(name: str, size: int):
    return ImageFont.truetype(str(FONT_DIR / name), size)


def drawn_face(name: str, rng: random.Random) -> Face:
    """A card face drawn with random fonts and corner layout."""
    paper = tuple(rng.randint(235, 255) for _ in range(3)) + (255,)
    image = Image.new("RGBA", (CARD_W, CARD_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, CARD_W - 1, CARD_H - 1), radius=rng.randint(20, 45), fill=paper,
                           outline=(170, 170, 170, 255), width=2)
    rank_font = _font(rng.choice(RANK_FONTS), rng.randint(70, 105))
    suit_font = _font(rng.choice(SUIT_FONTS), rng.randint(55, 85))
    margin_x, margin_y = rng.randint(14, 34), rng.randint(14, 34)

    if name == "JK":
        colour = rng.choice([(20, 20, 20), (190, 20, 30), (30, 60, 160)])
        letter_font = _font(rng.choice(RANK_FONTS), rng.randint(55, 80))
        # Corner: "JOKER" written down the side, one letter under another (the usual joker index).
        x, y, right = margin_x, margin_y, margin_x
        word = rng.choice(["JOKER", "Joker"])
        for letter in word:
            _, top, r, bottom = draw.textbbox((x, y), letter, font=letter_font)
            draw.text((x, y - (top - y)), letter, font=letter_font, fill=colour)  # glyph top at y
            right, y = max(right, r), y + (bottom - top) + rng.randint(2, 8)
        box = (margin_x - 6, margin_y - 6, right + 6, y + 4)
        # Middle: a star and the word, so the whole card looks like a joker.
        star = _font("seguisym.ttf", rng.randint(180, 260))  # the only one with a star
        draw.text((CARD_W // 2, CARD_H // 2), "\u2605", font=star, fill=colour, anchor="mm")
    else:
        rank, suit = name[:-1], name[-1]
        colour = (rng.randint(170, 220), rng.randint(0, 40), rng.randint(20, 50)) if suit in RED \
            else (rng.randint(0, 40),) * 3
        rank_box = draw.textbbox((0, 0), rank, font=rank_font)
        suit_box = draw.textbbox((0, 0), SUIT_CHARS[suit], font=suit_font)
        rank_w, rank_h = rank_box[2] - rank_box[0], rank_box[3] - rank_box[1]
        suit_w, suit_h = suit_box[2] - suit_box[0], suit_box[3] - suit_box[1]
        column = max(rank_w, suit_w)
        rx = margin_x + (column - rank_w) // 2 - rank_box[0]
        draw.text((rx, margin_y - rank_box[1]), rank, font=rank_font, fill=colour)
        sy = margin_y + rank_h + rng.randint(4, 14)
        sx = margin_x + (column - suit_w) // 2 - suit_box[0]
        draw.text((sx, sy - suit_box[1]), SUIT_CHARS[suit], font=suit_font, fill=colour)
        box = (margin_x - 6, margin_y - 6, margin_x + column + 6, sy + suit_h + 6)
        # Middle: a big pip, or a framed picture area for court cards.
        if rank in ("J", "Q", "K"):
            draw.rectangle((box[2] + 12, 90, CARD_W - box[2] - 12, CARD_H - 90),
                           outline=colour, width=4, fill=tuple(rng.randint(150, 250) for _ in range(3)))
        pip = _font(rng.choice(SUIT_FONTS), rng.randint(200, 330))
        draw.text((CARD_W // 2, CARD_H // 2), SUIT_CHARS[suit], font=pip, fill=colour, anchor="mm")

    # The bottom-right corner is the top-left one turned upside down.
    x0, y0, x1, y1 = box
    corner = image.crop(box).rotate(180)
    image.paste(corner, (CARD_W - x1, CARD_H - y1), corner)
    return Face(name, image, _two_corners(box))
