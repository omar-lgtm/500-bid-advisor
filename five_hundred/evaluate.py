"""Is the rule-based player actually better than random? Two checks.

Run it with:  py -m five_hundred.evaluate --games 200 --deals 300 --seed 1

1. Full games: one team rule-based, the other random (teams swap seats
   every game). The rule-based team should win nearly all of them.
2. Card play alone, on the same deals: the bidder's side holds the contract
   in its best suit and plays it twice, once with rule-based card play and
   once with random card play. The defenders are rule-based both times,
   and bidding and discards are the same both times. Rule-based play
   should take clearly more tricks.
"""

import argparse
import random

from .bidding import BID_SUITS
from .cards import deal
from .game import PLAY, Game
from .players import RandomPlayer
from .practice_data import play_out
from .scoring import team_of
from .strategy import RuleBasedPlayer, estimate_tricks


class RandomCardPlayer(RuleBasedPlayer):
    """Bids and discards like the rule-based player, but plays random cards."""

    def __init__(self, rng: random.Random):
        self.rng = rng

    def choose_action(self, hand, legal_actions):
        if hand.phase == PLAY:
            return self.rng.choice(legal_actions)
        return super().choose_action(hand, legal_actions)


def match_against_random(n_games: int, seed: int = 0) -> dict:
    rng = random.Random(seed)
    smart_wins = 0
    for g in range(n_games):
        smart_team = g % 2
        players = [RuleBasedPlayer() if team_of(p) == smart_team else RandomPlayer(random.Random(rng.random()))
                   for p in range(4)]
        game = Game(players, rng=random.Random(rng.random()), first_dealer=g % 4)
        smart_wins += game.play() == smart_team
    return {"games": n_games, "rule-based wins": smart_wins}


def card_play_gain(n_deals: int, seed: int = 0) -> dict:
    rng = random.Random(seed)
    smart_total = random_total = 0
    for d in range(n_deals):
        hands, kitty = deal(rng)
        bidder = d % 4
        strain = max(BID_SUITS, key=lambda s: estimate_tricks(hands[bidder], s))
        smart = [RuleBasedPlayer() for _ in range(4)]
        mixed = [RandomCardPlayer(random.Random(rng.random())) if team_of(p) == team_of(bidder)
                 else RuleBasedPlayer() for p in range(4)]
        smart_total += play_out(hands, kitty, bidder, strain, smart).team_tricks()[team_of(bidder)]
        random_total += play_out(hands, kitty, bidder, strain, mixed).team_tricks()[team_of(bidder)]
    return {"deals": n_deals, "rule-based play": smart_total / n_deals, "random play": random_total / n_deals}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the rule-based player with random play.")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--deals", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    m = match_against_random(args.games, args.seed)
    print(f"Full games: rule-based team won {m['rule-based wins']} of {m['games']} against random players")
    c = card_play_gain(args.deals, args.seed)
    print(f"Card play over {c['deals']} deals, bidder's side in its best suit, average tricks:")
    print(f"  rule-based play {c['rule-based play']:.2f}   random play {c['random play']:.2f}")


if __name__ == "__main__":
    main()
