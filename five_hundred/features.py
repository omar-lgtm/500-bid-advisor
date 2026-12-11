"""Turn a hand into numbers a model can read.

In plain words: a model can't read "JH JD AH 9S ...", it only reads numbers.
So for a hand and a choice of trumps, hand_features() counts the things a
500 player would look at: how many trumps, which top trumps (joker, right
bower, left bower, ace), side-suit aces and kings, voids and singletons
(suits you can trump), how long the longest side suit is, and a simple
high-card point count.

Everything is counted relative to the trump suit, so "4 trumps with both
bowers" means the same thing whether trumps are spades or hearts. That
lets the model learn from all five suits at once.
"""

from .bidding import NO_TRUMPS
from .cards import ACE, JACK, KING, QUEEN, SUITS, Card, is_left_bower, is_right_bower, suit_of

FEATURE_NAMES = [
    "no_trumps",          # 1 if the contract is no trumps
    "red_trumps",         # 1 for hearts/diamonds (13 trumps, as the red 4s are in the deck) instead of 12
    "joker",
    "right_bower",
    "left_bower",
    "trump_ace",
    "trump_king",
    "trump_queen",
    "trumps",             # how many trumps, joker and left bower included
    "side_aces",          # aces outside trumps (all aces in no trumps)
    "side_kings",
    "guarded_side_kings",  # kings with at least one other card in the suit
    "side_queens",
    "voids",              # side suits with no cards
    "singletons",         # side suits with one card
    "longest_side_suit",
    "high_card_points",   # A=4 K=3 Q=2 J=1 across the whole hand, joker=5
]


def hand_features(cards: list[Card], strain: str) -> dict[str, int]:
    """The features of a 10-card hand if `strain` ("S", "C", "D", "H" or "NT") were trumps."""
    trump = None if strain == NO_TRUMPS else strain
    side = {s: [] for s in SUITS if s != trump}
    trumps = []
    for card in cards:
        suit = suit_of(card, trump)
        if trump is not None and suit == trump:
            trumps.append(card)
        elif suit is not None:  # the joker in no trumps belongs to no suit
            side[suit].append(card)
    side_ranks = [[c.rank for c in cs] for cs in side.values()]
    points = {ACE: 4, KING: 3, QUEEN: 2, JACK: 1}
    return {
        "no_trumps": int(trump is None),
        "red_trumps": int(trump in ("D", "H")),
        "joker": int(any(c.is_joker for c in cards)),
        "right_bower": int(any(is_right_bower(c, trump) for c in cards)),
        "left_bower": int(any(is_left_bower(c, trump) for c in cards)),
        "trump_ace": int(any(c.rank == ACE for c in trumps)),
        "trump_king": int(any(c.rank == KING for c in trumps)),
        "trump_queen": int(any(c.rank == QUEEN for c in trumps)),
        "trumps": len(trumps),
        "side_aces": sum(ranks.count(ACE) for ranks in side_ranks),
        "side_kings": sum(ranks.count(KING) for ranks in side_ranks),
        "guarded_side_kings": sum(1 for ranks in side_ranks if KING in ranks and len(ranks) >= 2),
        "side_queens": sum(ranks.count(QUEEN) for ranks in side_ranks),
        "voids": sum(1 for ranks in side_ranks if not ranks),
        "singletons": sum(1 for ranks in side_ranks if len(ranks) == 1),
        "longest_side_suit": max(len(ranks) for ranks in side_ranks),
        "high_card_points": sum(5 if c.is_joker else points.get(c.rank, 0) for c in cards),
    }
