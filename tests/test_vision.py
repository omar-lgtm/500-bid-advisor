"""Training pictures from your own deck: cutting cards out of photos, and using them in practice pictures.

These need OpenCV, which only the training environment has (vision/requirements.txt),
so they're skipped in the app's environment.
"""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vision"))
import crop_deck  # noqa: E402
import make_dataset as md  # noqa: E402
from card_faces import CARD_H, CARD_W, drawn_face  # noqa: E402
from PIL import Image  # noqa: E402


def photo_of(face, angle=8.0, glare=True) -> np.ndarray:
    """A phone-style photo of one card lying on a dark, speckled, shiny table."""
    rng = np.random.default_rng(1)
    h, w = 1600, 1200
    table = np.full((h, w, 3), 45, np.float32) + rng.normal(0, 25, (h, w, 1))  # speckled
    if glare:  # a bright, smooth reflection on the table, away from the card
        yy, xx = np.mgrid[0:h, 0:w]
        table[(xx - 1000) ** 2 + (yy - 150) ** 2 < 120 ** 2] = 235
    photo = Image.fromarray(np.clip(table, 0, 255).astype(np.uint8))
    card = face.image.resize((int(CARD_W * 1.2), int(CARD_H * 1.2))).rotate(angle, expand=True)
    photo.paste(card, ((w - card.width) // 2, (h - card.height) // 2 + 100), card)
    return np.asarray(photo)


def test_cuts_a_card_out_of_a_photo_and_finds_its_corner():
    face = drawn_face("7H", random.Random(3))
    rgb = photo_of(face)
    flat = crop_deck.straighten(rgb, crop_deck.find_card(rgb))
    assert flat.size == (CARD_W, CARD_H)
    # The cut-out card's corner index is where the original face has it (or, if the card came out
    # upside down, the same box in the other corner, which looks the same).
    found = np.array(crop_deck.corner_box(flat, joker=False))
    true = np.array(face.corners[0])
    assert np.abs(found - true).max() < 0.05 * CARD_W


def test_a_card_lying_sideways_comes_out_upright():
    face = drawn_face("QS", random.Random(4))
    rgb = photo_of(face, angle=88, glare=False)
    flat = crop_deck.straighten(rgb, crop_deck.find_card(rgb))
    found = np.array(crop_deck.corner_box(flat, joker=False))
    assert np.abs(found - np.array(face.corners[0])).max() < 0.05 * CARD_W


def test_a_corner_spoiled_by_a_mark_takes_the_other_corners_box():
    faces = {name: drawn_face(name, random.Random(7)) for name in ["5C", "6D", "7S", "8H", "9C", "10D"]}
    spoiled = faces["8H"].image.copy()
    # A dark smudge reaching from the top-left edge into the index makes its box far too big.
    spoiled.paste((20, 20, 20, 255), (0, 0, 120, 300))
    faces["8H"] = type(faces["8H"])("8H", spoiled, faces["8H"].corners)
    corners = crop_deck.find_corners({n: f.image for n, f in faces.items()})
    top, bottom = corners["8H"]
    assert top == [CARD_W - bottom[2], CARD_H - bottom[3], CARD_W - bottom[0], CARD_H - bottom[1]]
    assert np.abs(np.array(bottom) - np.array(faces["8H"].corners[1])).max() < 0.05 * CARD_W


def test_own_deck_pictures_show_only_your_cards(monkeypatch):
    deck = {n: drawn_face(n, random.Random(1)) for n in md.CLASSES}
    own = {n: drawn_face(n, random.Random(2)) for n in ["5C", "6C", "7C", "8C", "9C", "10C", "JC", "QC", "KC",
                                                       "AC", "4D", "5D", "JK"]}
    monkeypatch.setattr(md, "OWN_SHARE", 1.0)
    for k in range(3):
        _, labels = md.make_scene(random.Random(k), deck, kinds=["row"], own_faces=own)
        assert labels and {name for name, _ in labels} <= set(own)


def test_without_your_deck_the_pictures_are_the_same_as_before():
    """Old test sets (like the 300 synthetic hands) must not change when the own-deck option exists."""
    deck = {n: drawn_face(n, random.Random(1)) for n in md.CLASSES}
    a, labels_a = md.make_scene(random.Random(9), deck)
    b, labels_b = md.make_scene(random.Random(9), deck, own_faces=None)
    assert np.array_equal(a, b) and [n for n, _ in labels_a] == [n for n, _ in labels_b]
