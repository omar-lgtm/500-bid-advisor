"""Computer players. For now just a random one, used to test the rules.

A player is anything with a choose_action(hand, legal_actions) method that
returns one of the legal actions. Later the ML bid advisor will be a player
of exactly this shape.
"""

import random

from .bidding import PASS
from .game import BIDDING


class RandomPlayer:
    """Picks a random legal action.

    Bidding uniformly over all ~50 bids would make almost every contract 10
    no trumps, so when bidding it passes with probability pass_chance and
    otherwise picks one of the next few bids up the ladder. That gives a
    spread of contracts (including misère and open misère) to test against.
    """

    def __init__(self, rng: random.Random | None = None, pass_chance: float = 0.6,
                 bid_window: int = 8):
        self.rng = rng or random.Random()
        self.pass_chance = pass_chance
        self.bid_window = bid_window

    def choose_action(self, hand, legal_actions):
        if hand.phase == BIDDING:
            bids = [a for a in legal_actions if a != PASS]
            if not bids or self.rng.random() < self.pass_chance:
                return PASS
            return self.rng.choice(bids[:self.bid_window])
        return self.rng.choice(legal_actions)
