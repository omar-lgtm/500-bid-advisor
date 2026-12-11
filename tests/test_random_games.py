"""Rule 6: random computer players play 1,000 hands, and every hand is checked."""

from five_hundred.simulate import simulate_games, simulate_hands


def test_1000_random_hands_break_no_rules():
    stats = simulate_hands(1000, seed=1)
    assert stats["hands"] == 1000
    # Make sure the run covered every kind of hand.
    for kind in ["redeals", "trump suit", "no trumps", "misere", "open_misere", "bids made"]:
        assert stats[kind] > 0, f"no {kind} in 1,000 hands"


def test_100_random_games_reach_a_winner():
    stats = simulate_games(100, seed=2)
    assert stats["games"] == 100
    assert stats["team 0 won"] + stats["team 1 won"] == 100
