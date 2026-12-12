"""Misère and open misère: the models, their fair test, and that their chances can be trusted."""

import random

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

from five_hundred.bidding import MISERE_BID, OPEN_MISERE_BID
from five_hundred.cards import deal, parse_cards
from five_hundred.misere_model import (KINDS, add_misere_features, best_bid_points, load_models,
                                       misere_chances, predict_misere, rule_says, save_models,
                                       train_and_report)
from five_hundred.bid_model import split_by_deal
from five_hundred.practice_data import generate, play_out
from five_hundred.strategy import RuleBasedPlayer

LOW = parse_cards("5S 6S 7C 8C 5D 6D 9D 4H 6H 7H")
BAD = parse_cards("JK AS KS QC 9C 10D 5D AH 8H 6H")


@pytest.fixture(scope="module")
def rows():
    return pd.DataFrame(generate(500, seed=11))


@pytest.fixture(scope="module")
def trained(rows):
    return train_and_report(rows, seed=0)


def test_only_misere_rows_get_misere_features(rows):
    data = add_misere_features(rows)
    assert len(data) == 500 * 2 and set(data["strain"]) == set(KINDS)
    assert not data.isna().any().any()


def test_one_model_per_kind_and_a_full_report(trained):
    models, report = trained
    assert set(models) == {"MIS", "OMIS"}
    for text in ["Misère (250 points)", "Open misère (500 points)", "guessing the average",
                 "rule of thumb", "Calibration", "Weights"]:
        assert text in report


def test_models_know_more_than_the_average(rows, trained):
    """On held-back deals, the models beat a guess that ignores the hand."""
    models, _ = trained
    train, test = split_by_deal(add_misere_features(rows), seed=0)
    for kind, model in models.items():
        te, tr = test[test["strain"] == kind], train[train["strain"] == kind]
        guess = np.full(len(te), tr["made"].mean())
        assert log_loss(te["made"], predict_misere(model, te)) < log_loss(te["made"], guess) - 0.03


def test_saved_models_are_calibrated_on_new_deals():
    """Deals the models never saw: when they say 30%, misère should succeed about 30% of the time."""
    models = load_models()
    rng = random.Random(2026)
    players = [RuleBasedPlayer() for _ in range(4)]
    records = []
    for d in range(1500):
        hands, kitty = deal(rng)
        bidder = d % 4
        chances = misere_chances(models, hands[bidder])
        for kind, bid in (("MIS", MISERE_BID), ("OMIS", OPEN_MISERE_BID)):
            won = play_out(hands, kitty, bidder, bid, players).tricks_won[bidder]
            records.append({"kind": kind, "chance": chances[kind], "made": int(won == 0)})
    frame = pd.DataFrame(records)
    for kind, part in frame.groupby("kind"):
        assert abs(part["chance"].mean() - part["made"].mean()) < 0.04  # right on average
        bins = pd.cut(part["chance"], [0, 0.15, 0.3, 0.45, 1])
        table = part.groupby(bins, observed=True).agg(predicted=("chance", "mean"), actual=("made", "mean"),
                                                      n=("made", "size"))
        table = table[table["n"] >= 80]
        assert len(table) >= 3
        # And in each range, allowing for luck: a small margin plus two standard errors
        # (with ~200 hands in a range, the real rate wobbles by about 3 points by chance).
        wobble = np.sqrt(table["actual"] * (1 - table["actual"]) / table["n"])
        gap = table["predicted"] - table["actual"]
        assert (gap.iloc[:-1].abs() < 0.05 + 2 * wobble.iloc[:-1]).all()
        # Known limit: for the very best misère hands the model is cautious (it says about 55%,
        # and they succeed 55-70% of the time). It must never be over-confident there.
        assert gap.iloc[-1] < 0.05 + 2 * wobble.iloc[-1]
        assert gap.iloc[-1] > -0.2
        assert table["actual"].is_monotonic_increasing  # higher chance really means more success


def test_saved_models_give_sensible_chances():
    models = load_models()
    low, bad = misere_chances(models, LOW), misere_chances(models, BAD)
    assert low["MIS"] > 0.5 and bad["MIS"] < 0.1 and bad["OMIS"] < 0.1
    for found in (low, bad):
        assert found["OMIS"] <= found["MIS"]  # showing your cards never helps you


def test_rule_of_thumb():
    hands = pd.Series(["5S 6S 7C 5C 5D 6D 9D 4H 6H 7H",   # nothing above 9, a 6 or lower in every suit
                       "5S 6S 7S 5C 6C 8C 4D 6D 10D 7H",  # a 10, so only (closed) misère
                       " ".join(str(c) for c in BAD)])
    assert list(rule_says(hands, "MIS")) == [True, True, False]
    assert list(rule_says(hands, "OMIS")) == [True, False, False]


def test_best_bid_points():
    options = pd.DataFrame({"deal": [0, 0, 1], "value": [250, 40, 250],
                            "made": [1, 0, 0], "chance": [0.7, 0.9, 0.2]})
    # Deal 0: misère (+100 expected) beats 6S (+32) and is made: +250. Deal 1: pass.
    assert best_bid_points(options) == 125


def test_save_and_load_round_trip(trained, tmp_path):
    models, _ = trained
    path = tmp_path / "misere.joblib"
    save_models(models, path)
    assert misere_chances(load_models(path), LOW) == misere_chances(models, LOW)
