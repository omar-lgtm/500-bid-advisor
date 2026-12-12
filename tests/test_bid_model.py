"""Step 3: the bid model, its fair test, its checks, and the advice."""

import numpy as np
import pandas as pd
import pytest

from five_hundred.bid_model import (COLUMNS, MODEL_PATH, BidAdvisor, add_features, advice_points,
                                    calibration_table, rule_limit, split_by_deal, train_and_report)
from five_hundred.cards import parse_cards
from five_hundred.practice_data import generate

STRONG_HEARTS = parse_cards("JK JH JD AH KH QH 10H AS AC 5D")
WEAK = parse_cards("5S 6S 7C 8C 5D 6D 9D 4H 6H 7H")      # no tricks, but a fine misère
MIDDLING = parse_cards("KS 10S 8C QC 9D 10D 6H 9H QD 7S")  # too weak for tricks, too high for misère


@pytest.fixture(scope="module")
def data():
    return add_features(pd.DataFrame(generate(400, seed=11)))


@pytest.fixture(scope="module")
def trained(data):
    return train_and_report(data, seed=0)


def test_features_added_to_every_row(data):
    assert len(data) == 400 * 25
    assert set(COLUMNS) <= set(data.columns)
    assert not data[COLUMNS].isna().any().any()


def test_held_back_deals_are_never_trained_on(data):
    train, test = split_by_deal(data, seed=0)
    assert set(train["deal"]).isdisjoint(test["deal"])
    assert test["deal"].nunique() == 80  # 20% of 400
    assert len(train) + len(test) == len(data)


def test_report_compares_both_models_with_the_rule_of_thumb(trained):
    name, model, report = trained
    assert name in ("logistic regression", "gradient-boosted trees")
    for text in ["rule of thumb", "logistic regression:", "gradient-boosted trees:", "Calibration", "Chosen model"]:
        assert text in report


def test_model_beats_the_rule_of_thumb(data, trained):
    _, model, _ = trained
    _, test = split_by_deal(data, seed=0)
    chance = model.predict_proba(test[COLUMNS])[:, 1]
    model_accuracy = np.mean((chance >= 0.5) == test["made"])
    rule_accuracy = np.mean((test["tricks_bid"] <= rule_limit(test["rule_estimate"])) == test["made"])
    assert model_accuracy >= rule_accuracy


def test_calibration_table():
    made = np.array([0, 0, 1, 1, 1, 0])
    chance = np.array([0.05, 0.08, 0.95, 0.91, 0.55, 0.52])
    table = calibration_table(made, chance)
    assert list(table.index) == ["0-10%", "50-60%", "90-100%"]
    assert table.loc["90-100%", "actual"] == 1.0 and table.loc["50-60%", "rows"] == 2


def test_advice_points_scores_made_and_failed_bids():
    # One deal; the model is sure of 6S (made, +40) and the rule's limit is 7S (failed, -140).
    rows = pd.DataFrame({"deal": [0] * 2, "strain": ["S", "S"], "tricks_bid": [6, 7],
                         "made": [1, 0], "rule_estimate": [4.5, 4.5]})
    assert advice_points(rows, np.array([0.99, 0.01])) == 40
    assert advice_points(rows, None) == -140


def test_saved_model_loads_and_gives_sensible_advice():
    advisor = BidAdvisor.load(MODEL_PATH)
    chances = advisor.chances(STRONG_HEARTS)
    assert len(chances) == 25 and all(0 <= p <= 1 for p in chances.values())
    # More tricks is never more likely.
    for strain in ["S", "C", "D", "H", "NT"]:
        row = [chances[(strain, n)] for n in range(6, 11)]
        assert row == sorted(row, reverse=True)
    # A strong heart hand: hearts is its best suit and 6 hearts is very likely.
    assert chances[("H", 6)] > 0.9
    assert chances[("H", 8)] > max(chances[(s, 8)] for s in "SCD")
    best = advisor.advise(STRONG_HEARTS)[0]
    assert best["strain"] == "H" and best["expected"] > 0


def test_all_low_hand_is_advised_to_bid_misere():
    options = BidAdvisor.load(MODEL_PATH).advise(WEAK)
    assert len(options) == 27  # 25 trick bids + misère + open misère
    assert options[0]["bid"] in ("MISERE", "OPEN MISERE") and options[0]["expected"] > 0
    assert all(o["chance"] < 0.5 for o in options if o["strain"] is not None)  # no trick bid is likely


def test_middling_hand_is_advised_to_pass():
    options = BidAdvisor.load(MODEL_PATH).advise(MIDDLING)
    assert options[0]["expected"] < 0


def test_advisor_without_misere_models_gives_25_bids(trained):
    name, model, _ = trained
    advisor = BidAdvisor(model, name)
    assert advisor.misere_chances(WEAK) == {} and len(advisor.advise(WEAK)) == 25


def test_save_and_load_round_trip(trained, tmp_path):
    name, model, _ = trained
    path = tmp_path / "model.joblib"
    BidAdvisor(model, name).save(path)
    loaded = BidAdvisor.load(path)
    assert loaded.name == name
    assert loaded.chances(STRONG_HEARTS) == BidAdvisor(model, name).chances(STRONG_HEARTS)
