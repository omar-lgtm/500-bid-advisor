"""The two rules of trick play: which cards you may play, and who wins a trick.

In plain words:
* If you can follow the suit that was led, you must. "Suit" here means the
  suit the card counts as (see cards.suit_of), so the left bower is a trump
  and not a card of its printed suit.
* The joker always wins. Otherwise the highest trump wins, and if nobody
  played a trump, the highest card of the suit that was led wins.
* In no trumps and misère the joker belongs to no suit, so you may only play
  it when you cannot follow suit. If you lead it, you name the suit everyone
  must follow, and it can't be a suit you have already shown you don't have.
"""

from dataclasses import dataclass

from .cards import SUITS, Card, power, suit_of


@dataclass(frozen=True)
class CardPlay:
    card: Card
    called_suit: str | None = None  # only when leading the joker in no trumps / misère

    def __str__(self) -> str:
        return f"{self.card}({self.called_suit})" if self.called_suit else str(self.card)

    __repr__ = __str__


def led_suit(lead: CardPlay, trump: str | None) -> str:
    """The suit everyone else must follow, from the first card of the trick."""
    if lead.card.is_joker and trump is None:
        return lead.called_suit
    return suit_of(lead.card, trump)


def legal_plays(hand: list[Card], trick: list[CardPlay], trump: str | None,
                shown_void: set[str] = frozenset()) -> list[CardPlay]:
    """Every play allowed from `hand`, given the cards already in this trick.

    shown_void: suits this player has already failed to follow this hand
    (only used when they lead the joker in no trumps / misère).
    """
    if not trick:
        plays = []
        for card in hand:
            if card.is_joker and trump is None:
                allowed = [s for s in SUITS if s not in shown_void] or list(SUITS)
                plays += [CardPlay(card, s) for s in allowed]
            else:
                plays.append(CardPlay(card))
        return plays
    suit = led_suit(trick[0], trump)
    following = [c for c in hand if suit_of(c, trump) == suit]
    return [CardPlay(c) for c in (following or hand)]


def trick_winner(trick: list[CardPlay], trump: str | None) -> int:
    """Index (0 = the leader) of the card that wins the trick."""
    for i, play in enumerate(trick):
        if play.card.is_joker:
            return i
    suit = led_suit(trick[0], trump)

    def strength(i):
        card = trick[i].card
        card_suit = suit_of(card, trump)
        if trump is not None and card_suit == trump:
            return (2, power(card, trump))
        if card_suit == suit:
            return (1, power(card, trump))
        return (0, 0)

    return max(range(len(trick)), key=strength)
