"""Step 3: turning a hand into numbers."""

from five_hundred.cards import parse_cards
from five_hundred.features import FEATURE_NAMES, MISERE_FEATURE_NAMES, hand_features, misere_features

HAND = parse_cards("JK JH JD AH 9H AS KS 5C 6C 7C")


def test_every_feature_is_there():
    assert list(hand_features(HAND, "H")) == FEATURE_NAMES


def test_trumps_count_joker_and_left_bower():
    f = hand_features(HAND, "H")
    assert f["trumps"] == 5  # JK JH JD AH 9H
    assert (f["joker"], f["right_bower"], f["left_bower"], f["trump_ace"]) == (1, 1, 1, 1)
    assert f["red_trumps"] == 1 and f["no_trumps"] == 0


def test_left_bower_leaves_its_printed_suit():
    f = hand_features(HAND, "H")
    assert f["voids"] == 1  # diamonds: JD is a heart now
    assert f["side_aces"] == 1 and f["side_kings"] == 1 and f["guarded_side_kings"] == 1
    assert f["longest_side_suit"] == 3  # clubs


def test_same_hand_in_another_suit():
    f = hand_features(HAND, "C")
    assert f["trumps"] == 4  # JK 5C 6C 7C
    assert (f["right_bower"], f["left_bower"], f["red_trumps"]) == (0, 0, 0)
    assert f["side_aces"] == 2  # AH AS
    assert f["voids"] == 0 and f["singletons"] == 1  # D has only JD; H has JH AH 9H; S has AS KS


def test_no_trumps():
    f = hand_features(HAND, "NT")
    assert f["no_trumps"] == 1 and f["trumps"] == 0 and f["joker"] == 1
    assert f["side_aces"] == 2 and f["singletons"] == 1  # JD alone in diamonds


def test_high_card_points():
    # JK 5 + JH 1 + JD 1 + AH 4 + AS 4 + KS 3
    assert hand_features(HAND, "S")["high_card_points"] == 18


def test_features_are_the_same_for_matching_hands_in_different_suits():
    hearts = parse_cards("JH JD AH KH 9H AS 5C 6C 7C 8C")
    spades = parse_cards("JS JC AS KS 9S AH 5D 6D 7D 8D")
    a, b = hand_features(hearts, "H"), hand_features(spades, "S")
    a.pop("red_trumps"), b.pop("red_trumps")
    assert a == b


# ---- misère ---------------------------------------------------------------------------

LOW = parse_cards("5S 6S 7C 8C 5D 6D 9D 4H 6H 7H")
BAD = parse_cards("JK AS KS QC 9C 10D 5D AH 8H 6H")


def test_every_misere_feature_is_there():
    assert list(misere_features(LOW)) == MISERE_FEATURE_NAMES


def test_low_hand_misere_features():
    f = misere_features(LOW)
    assert (f["joker"], f["cards_above_9"], f["unprotected_high_cards"], f["suits_without_low_card"]) == (0, 0, 0, 0)
    assert f["low_cards"] == 8 and f["highest_lowest_card"] == 7 and f["fourth_highest"] == 7


def test_bad_hand_misere_features():
    f = misere_features(BAD)
    assert f["joker"] == 1 and f["aces"] == 2 and f["kings"] == 1
    # Spades (A K) and clubs (Q 9) have no card of 7 or lower: AS, KS, QC are unprotected.
    assert f["suits_without_low_card"] == 2 and f["unprotected_high_cards"] == 3
    assert f["highest_lowest_card"] == 13 and f["fourth_highest"] == 13  # JK AS AH KS
    assert f["danger_after_discards"] > misere_features(LOW)["danger_after_discards"]
