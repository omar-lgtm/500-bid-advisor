"""The photo reader: from detector boxes to a 500 hand, and scoring whole hands."""

import sys
from pathlib import Path

import random

import numpy as np
import pytest
from PIL import Image

from five_hundred.photo_reader import (DECK_NAMES, MODEL_PATH, Detection, PhotoReader, corners_to_hand, decode,
                                       draw_reading, non_max_suppression)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vision"))
from evaluate_photos import score  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def det(card, score, x=0, y=0, others=()):
    """A 10 x 10 corner box at (x, y). Corners of a fanned hand sit about one box apart."""
    return Detection(card, score, (x, y, x + 10, y + 10), tuple(others))


FAN = ["AS", "KS", "QS", "JS", "10S", "9S", "8S", "7S", "6S", "5S"]


def fan(names, score=0.9):
    return [det(n, score, x=10 * i) for i, n in enumerate(names)]


def test_the_500_deck_has_43_cards():
    assert len(DECK_NAMES) == 43 and {"JK", "4H", "4D", "10S"} <= DECK_NAMES and "4S" not in DECK_NAMES


def test_two_corners_of_one_card_count_once_and_more_surely():
    # The other corner of the ace is at the far end of the card, away from the fan.
    reading = corners_to_hand([det("AS", 0.6), det("AS", 0.5, x=30, y=60), det("KH", 0.9, x=10)])
    assert reading.cards == ["KH", "AS"]
    assert reading.scores["AS"] == pytest.approx(1 - 0.4 * 0.5)  # seen twice: 80% sure


def test_cards_not_in_the_500_deck_are_set_aside():
    reading = corners_to_hand([det("2S", 0.99), det("4C", 0.9), det("4H", 0.8)])
    assert reading.cards == ["4H"] and reading.not_in_deck == ["2S", "4C"]


def test_only_the_10_surest_cards_make_the_hand():
    names = ["AS", "KS", "QS", "JS", "10S", "9S", "8S", "7S", "6S", "5S", "AH", "KH"]
    reading = corners_to_hand([det(n, 0.99 - i / 100, x=10 * i) for i, n in enumerate(names)])
    assert reading.cards == names[:10] and reading.extra == ["AH", "KH"]


def test_a_card_lying_away_from_the_hand_is_left_out():
    # A full fan along the top, and a sure king of hearts on the table far below it.
    reading = corners_to_hand(fan(FAN) + [det("KH", 0.99, x=20, y=300)])
    assert sorted(reading.cards) == sorted(FAN) and reading.extra == ["KH"] and reading.guessed == []


def test_a_card_away_from_the_hand_is_still_used_if_the_hand_is_short():
    reading = corners_to_hand(fan(FAN[:9]) + [det("KH", 0.99, x=20, y=300)])
    assert sorted(reading.cards) == sorted(FAN[:9] + ["KH"])


def test_the_hand_is_the_surest_group_not_the_first():
    table = [det(n, 0.5, x=10 * i, y=300) for i, n in enumerate(["AH", "KH", "QH"])]
    reading = corners_to_hand(table + fan(FAN))
    assert sorted(reading.cards) == sorted(FAN) and sorted(reading.extra) == ["AH", "KH", "QH"]


def test_two_side_by_side_corners_with_one_name_are_two_cards():
    # The 9th and 10th corners of the fan both read as the 6 of spades; the weaker one's
    # next guess, the 5 of spades, isn't in the hand yet, so it fills the gap.
    dets = fan(FAN[:9]) + [det("6S", 0.7, x=90, others=[("5S", 0.2), ("6C", 0.1)])]
    reading = corners_to_hand(dets)
    assert sorted(reading.cards) == sorted(FAN) and reading.guessed == ["5S"]
    assert reading.used["5S"] == [dets[-1]]


def test_the_10_card_rule_picks_the_queen_when_the_10_is_already_held():
    # A box unsure between 10 and queen of diamonds, while the 10 of diamonds is read surely elsewhere.
    hand = FAN[:8] + ["10D"]
    dets = fan(hand) + [det("10D", 0.3, x=90, others=[("QD", 0.25), ("9D", 0.1)])]
    reading = corners_to_hand(dets)
    assert "QD" in reading.cards and len(reading.cards) == 10 and reading.guessed == ["QD"]


def test_the_10_card_rule_only_guesses_500_cards():
    # A box that most looks like a 2 or a black 4: neither is in the 500 deck, so the 5 is the guess.
    reading = corners_to_hand(fan(FAN[:9]) + [det("2S", 0.4, x=90, others=[("4S", 0.3), ("5H", 0.1)])])
    assert "5H" in reading.cards and reading.not_in_deck == ["2S"]


def test_unsure_reads_never_replace_sure_ones():
    reading = corners_to_hand(fan(FAN) + [det("AH", 0.3, x=100)])
    assert sorted(reading.cards) == sorted(FAN) and reading.guessed == []


def test_very_weak_guesses_are_not_used():
    reading = corners_to_hand(fan(FAN[:9]) + [det("AH", 0.2, x=90, others=[("KH", 0.04)]),
                                               det("AH", 0.03, x=100)])
    assert sorted(reading.cards) == sorted(FAN[:9] + ["AH"])


def test_any_reading_is_at_most_10_different_500_cards():
    rng = random.Random(5)
    names = sorted(DECK_NAMES) + ["2S", "3H", "4C"]
    for _ in range(300):
        dets = [det(rng.choice(names), rng.random(), x=rng.randrange(0, 400), y=rng.randrange(0, 400),
                    others=[(rng.choice(names), rng.random() / 2) for _ in range(3)])
                for _ in range(rng.randrange(0, 25))]
        reading = corners_to_hand(dets)
        assert len(reading.cards) <= 10 and len(set(reading.cards)) == len(reading.cards)
        assert set(reading.cards) <= DECK_NAMES and set(reading.guessed) <= set(reading.cards)
        assert not set(reading.extra) & set(reading.cards)
        boxes = [id(d) for seen in reading.used.values() for d in seen]
        assert len(boxes) == len(set(boxes)) and set(reading.used) == set(reading.cards)


def test_overlapping_boxes_keep_only_the_best():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    keep = non_max_suppression(boxes, np.array([0.6, 0.9, 0.5]))
    assert sorted(keep) == [1, 2]


def test_decode_turns_raw_output_into_boxes():
    # 3 classes, 2 candidate boxes: (centre x, centre y, width, height, score per class).
    raw = np.array([[[100, 300], [50, 60], [20, 10], [40, 10], [0.1, 0.2], [0.9, 0.1], [0.3, 0.25]]], np.float32)
    boxes, scores, classes, every = decode(raw, ["AS", "KS", "QS"], min_score=0.5)
    assert classes.tolist() == [1] and scores.tolist() == pytest.approx([0.9])
    assert boxes.tolist() == [[90, 30, 110, 70]]
    assert every.tolist() == [pytest.approx([0.1, 0.9, 0.3])]  # every card's score, for next-best guesses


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
