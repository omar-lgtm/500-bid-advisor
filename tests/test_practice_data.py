"""Step 2: the practice data, and that rule-based players beat random ones."""

import csv
from collections import defaultdict

import pytest

from five_hundred.evaluate import card_play_gain, match_against_random, misere_against_random
from five_hundred.practice_data import FIELDS, MISERE_STRAINS, generate, summarise, write_csv


@pytest.fixture(scope="module")
def rows():
    return generate(300, seed=3)


def test_27_rows_per_deal(rows):
    assert len(rows) == 300 * 27
    per_deal = defaultdict(set)
    for r in rows:
        per_deal[r["deal"]].add((r["strain"], r["tricks_bid"]))
    assert all(len(contracts) == 27 for contracts in per_deal.values())  # 25 trick bids + 2 misères


def test_rows_are_consistent(rows):
    for r in rows:
        assert len(r["hand"].split()) == 10
        if r["strain"] in MISERE_STRAINS:
            assert r["tricks_won"] in (0, 1)  # play stops when the bidder wins a trick
            assert r["made"] == int(r["tricks_won"] == 0)
            assert r["points"] == (250 if r["strain"] == "MIS" else 500)
        else:
            assert 0 <= r["tricks_won"] <= 10
            assert r["made"] == int(r["tricks_won"] >= r["tricks_bid"])


def test_misere_is_made_sometimes_and_open_misere_no_more_often(rows):
    rate = {k: sum(r["made"] for r in rows if r["strain"] == k) / 300 for k in MISERE_STRAINS}
    assert 0.1 < rate["MIS"] < 0.5
    assert rate["OMIS"] <= rate["MIS"] + 0.02


def test_higher_bids_are_made_less_often(rows):
    rate = {}
    for level in range(6, 11):
        made = [r["made"] for r in rows if r["tricks_bid"] == level]
        rate[level] = sum(made) / len(made)
    assert rate[6] > rate[7] > rate[8] > rate[9] >= rate[10]


def test_stronger_hands_take_more_tricks(rows):
    play_outs = [r for r in rows if r["tricks_bid"] == 6]
    weak = [r["tricks_won"] for r in play_outs if r["rule_estimate"] < 1.5]
    strong = [r["tricks_won"] for r in play_outs if r["rule_estimate"] >= 4]
    assert sum(strong) / len(strong) > sum(weak) / len(weak) + 1.5


def test_csv_round_trip(rows, tmp_path):
    path = tmp_path / "data" / "practice.csv"
    write_csv(rows[:50], path)
    with open(path, newline="") as f:
        read = list(csv.DictReader(f))
    assert list(read[0].keys()) == FIELDS and len(read) == 50
    assert "6 tricks" in summarise(rows)


def test_same_seed_gives_same_data():
    assert generate(5, seed=9) == generate(5, seed=9)


def test_rule_based_team_beats_random_team():
    result = match_against_random(40, seed=1)
    assert result["rule-based wins"] >= 36


def test_rule_based_card_play_takes_more_tricks_than_random():
    result = card_play_gain(150, seed=1)
    assert result["rule-based play"] > result["random play"] + 0.75


def test_misere_player_beats_random_play():
    made = misere_against_random(300, seed=2)
    for kind in ("misere", "open misere"):
        # A rule-based bidder makes far more misères than one playing random cards...
        assert made[(kind, "nobody")] > made[(kind, "bidder")] + 0.1
        # ...and rule-based defenders stop far more than random ones.
        assert made[(kind, "nobody")] < made[(kind, "defenders")] - 0.1
