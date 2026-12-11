"""Cards, the 43-card deck, and how strong each card is once trumps are known.

In plain words: a Card is just a rank (5..14, where 11=J, 12=Q, 13=K, 14=A)
and a suit letter (S, C, D, H). The joker has no suit. The functions at the
bottom answer two questions the rest of the game keeps asking:

* suit_of(card, trump):  which suit does this card count as right now?
  (the left bower counts as a trump; the joker counts as a trump)
* power(card, trump):    how strong is it inside that suit?
  (joker > right bower > left bower > A > K > Q > ...)

`trump` is a suit letter, or None for no trumps and misère.
"""

import random
from dataclasses import dataclass

SPADES, CLUBS, DIAMONDS, HEARTS = "S", "C", "D", "H"
SUITS = (SPADES, CLUBS, DIAMONDS, HEARTS)  # also the bidding order, low to high
SUIT_NAMES = {SPADES: "spades", CLUBS: "clubs", DIAMONDS: "diamonds", HEARTS: "hearts"}

JACK, QUEEN, KING, ACE = 11, 12, 13, 14
JOKER_RANK = 15
_RANK_TEXT = {JACK: "J", QUEEN: "Q", KING: "K", ACE: "A"}
_TEXT_RANK = {"J": JACK, "Q": QUEEN, "K": KING, "A": ACE, "T": 10}


@dataclass(frozen=True)
class Card:
    rank: int
    suit: str | None  # None only for the joker

    @property
    def is_joker(self) -> bool:
        return self.rank == JOKER_RANK

    def __str__(self) -> str:
        if self.is_joker:
            return "JK"
        return _RANK_TEXT.get(self.rank, str(self.rank)) + self.suit

    __repr__ = __str__


JOKER = Card(JOKER_RANK, None)


def make_deck() -> list[Card]:
    """5 to A in every suit, plus the 4 of hearts, the 4 of diamonds and the joker: 43 cards."""
    deck = [Card(rank, suit) for suit in SUITS for rank in range(5, ACE + 1)]
    deck += [Card(4, HEARTS), Card(4, DIAMONDS), JOKER]
    return deck


_DECK = frozenset(make_deck())


def parse_card(text: str) -> Card:
    """Turn text such as "JH", "10S", "AD" or "JK" (the joker) into a Card."""
    t = text.strip().upper()
    if t in ("JK", "JO", "JOKER"):
        return JOKER
    rank_text, suit = t[:-1], t[-1:]
    if suit not in SUITS:
        raise ValueError(f"{text!r}: unknown suit")
    rank = _TEXT_RANK.get(rank_text)
    if rank is None:
        try:
            rank = int(rank_text)
        except ValueError:
            raise ValueError(f"{text!r}: unknown rank") from None
    card = Card(rank, suit)
    if card not in _DECK:
        raise ValueError(f"{text!r} is not in the 500 deck")
    return card


def parse_cards(text: str) -> list[Card]:
    """"AS KS 10H JK" -> four Cards."""
    return [parse_card(part) for part in text.split()]


def deal(rng: random.Random) -> tuple[list[list[Card]], list[Card]]:
    """Shuffle and deal: four hands of 10 cards, and a 3-card kitty."""
    deck = make_deck()
    rng.shuffle(deck)
    hands = [deck[i * 10:(i + 1) * 10] for i in range(4)]
    return hands, deck[40:]


def same_colour_suit(suit: str) -> str:
    """The other suit of the same colour: spades<->clubs, diamonds<->hearts."""
    return {SPADES: CLUBS, CLUBS: SPADES, DIAMONDS: HEARTS, HEARTS: DIAMONDS}[suit]


def is_right_bower(card: Card, trump: str | None) -> bool:
    """The jack of trumps."""
    return trump is not None and card.rank == JACK and card.suit == trump


def is_left_bower(card: Card, trump: str | None) -> bool:
    """The other jack of the same colour as trumps."""
    return trump is not None and card.rank == JACK and card.suit == same_colour_suit(trump)


def suit_of(card: Card, trump: str | None) -> str | None:
    """The suit a card belongs to during play.

    The joker and the left bower are trumps. In no trumps / misère the joker
    belongs to no suit (None), so it can never be used to follow suit.
    """
    if card.is_joker or is_left_bower(card, trump):
        return trump
    return card.suit


def power(card: Card, trump: str | None) -> int:
    """Strength inside its own suit: bigger beats smaller."""
    if card.is_joker:
        return 100
    if is_right_bower(card, trump):
        return 99
    if is_left_bower(card, trump):
        return 98
    return card.rank


def sort_cards(cards, trump: str | None = None) -> list[Card]:
    """A tidy order for printing a hand: by suit, weakest first, joker last."""
    def key(card):
        suit = suit_of(card, trump)
        return (5 if suit is None else SUITS.index(suit), power(card, trump))
    return sorted(cards, key=key)
