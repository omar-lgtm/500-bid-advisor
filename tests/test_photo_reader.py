"""The photo reader: from detector boxes to a 500 hand, and scoring whole hands."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from five_hundred.photo_reader import (DECK_NAMES, MODEL_PATH, Detection, PhotoReader, corners_to_hand, decode,
                                       draw_reading, non_max_suppression)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vision"))
from evaluate_photos import score  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def det(card, score, box=(0, 0, 10, 10)):
    return Detection(card, score, box)


def test_the_500_deck_has_43_cards():
    assert len(DECK_NAMES) == 43 and {"JK", "4H", "4D", "10S"} <= DECK_NAMES and "4S" not in DECK_NAMES


def test_two_corners_of_one_card_count_once_and_more_surely():
    reading = corners_to_hand([det("AS", 0.6), det("AS", 0.5), det("KH", 0.9)])
    assert reading.cards == ["KH", "AS"]
    assert reading.scores["AS"] == pytest.approx(1 - 0.4 * 0.5)  # seen twice: 80% sure


def test_cards_not_in_the_500_deck_are_set_aside():
    reading = corners_to_hand([det("2S", 0.99), det("4C", 0.9), det("4H", 0.8)])
    assert reading.cards == ["4H"] and reading.not_in_deck == ["2S", "4C"]


def test_only_the_10_surest_cards_make_the_hand():
    names = ["AS", "KS", "QS", "JS", "10S", "9S", "8S", "7S", "6S", "5S", "AH", "KH"]
    reading = corners_to_hand([det(n, 0.99 - i / 100) for i, n in enumerate(names)])
    assert reading.cards == names[:10] and reading.extra == ["AH", "KH"]


def test_overlapping_boxes_keep_only_the_best():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    keep = non_max_suppression(boxes, np.array([0.6, 0.9, 0.5]))
    assert sorted(keep) == [1, 2]


def test_decode_turns_raw_output_into_boxes():
    # 3 classes, 2 candidate boxes: (centre x, centre y, width, height, score per class).
    raw = np.array([[[100, 300], [50, 60], [20, 10], [40, 10], [0.1, 0.2], [0.9, 0.1], [0.3, 0.25]]], np.float32)
    boxes, scores, classes = decode(raw, ["AS", "KS", "QS"], min_score=0.5)
    assert classes.tolist() == [1] and scores.tolist() == pytest.approx([0.9])
    assert boxes.tolist() == [[90, 30, 110, 70]]


def test_scoring_whole_hands():
    ten = set("AS KS QS JS 10S 9S 8S 7S 6S 5S".split())
    results = [("a", ten, ten), ("b", ten, ten - {"AS"} | {"AH"})]
    s = score(results)
    assert s["all 10 right"] == 0.5 and s["cards found"] == 19 / 20 and s["cards correct"] == 19 / 20
    assert s["average mistakes"] == 1.0  # photo b: one missed + one wrong = 2


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="the card detector hasn't been trained yet")
def test_reads_a_synthetic_hand():
    """A synthetic 10-card hand the detector never trained on (made by vision/make_dataset.py)."""
    truth = set((FIXTURES / "hand_1.txt").read_text().split())
    image = Image.open(FIXTURES / "hand_1.jpg")
    reading = PhotoReader().read(image)
    assert len(set(reading.cards) & truth) >= 9
    assert draw_reading(image, reading).size == image.size
