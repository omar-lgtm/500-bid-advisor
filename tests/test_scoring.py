"""Rule 5: scoring a hand, the 490 cap, and winning or losing the game."""

from five_hundred.bidding import MISERE_BID, OPEN_MISERE_BID, parse_bid
from five_hundred.scoring import add_scores, game_winner, score_hand


def test_made_bid_scores_its_value_and_defenders_get_10_a_trick():
    # Team 0 bids 7H and takes 8 tricks; team 1 takes 2.
    assert score_hand(parse_bid("7H"), 0, [8, 2]) == (200, 20)


def test_exactly_making_the_bid_is_enough():
    assert score_hand(parse_bid("9NT"), 1, [1, 9]) == (10, 420)


def test_failed_bid_loses_its_value():
    assert score_hand(parse_bid("8S"), 0, [7, 3]) == (-240, 30)


def test_ten_tricks_scores_just_the_bid_value():
    assert score_hand(parse_bid("6S"), 1, [0, 10]) == (0, 40)


def test_misere_made_and_lost():
    assert score_hand(MISERE_BID, 0, [0, 10]) == (250, 0)
    assert score_hand(MISERE_BID, 0, [1, 4]) == (-250, 0)


def test_open_misere_is_plus_or_minus_500():
    assert score_hand(OPEN_MISERE_BID, 1, [10, 0]) == (0, 500)
    assert score_hand(OPEN_MISERE_BID, 1, [3, 1]) == (0, -500)


def test_defenders_cannot_reach_500_on_tricks():
    # Team 1 defends at 470 and takes 4 tricks (40 points): capped at 490.
    assert add_scores((100, 470), (-200, 40), declarer_team=0) == (-100, 490)
    assert add_scores((100, 490), (-200, 10), declarer_team=0) == (-100, 490)


def test_defenders_below_500_score_normally():
    assert add_scores((100, 400), (200, 20), declarer_team=0) == (300, 420)


def test_bidders_can_go_past_500():
    assert add_scores((420, 0), (200, 20), declarer_team=0) == (620, 20)


def test_game_won_by_making_a_bid_to_500():
    assert game_winner((500, 300), declarer_team=0) == 0
    assert game_winner((490, 300), declarer_team=0) is None


def test_game_lost_at_minus_500():
    assert game_winner((-500, 300), declarer_team=0) == 1
    assert game_winner((200, -520), declarer_team=1) == 0


def test_defenders_at_490_have_not_won():
    assert game_winner((-100, 490), declarer_team=0) is None
