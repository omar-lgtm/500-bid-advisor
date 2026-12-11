"""Bids, their Avondale points, and the auction.

In plain words: a Bid is "this many tricks in this suit" (6 to 10, in S, C,
D, H or NT), or misère, or open misère. ALL_BIDS lists every bid from lowest
to highest, and a new bid must be further up that list than the current one.

Avondale points for trick bids:   6     7     8     9    10
                      spades     40   140   240   340   440
                      clubs      60   160   260   360   460
                      diamonds   80   180   280   380   480
                      hearts    100   200   300   400   500
                      no trumps 120   220   320   420   520
Misère is worth 250 and sits between 7NT and 8 spades (so 8 spades beats it).
Open misère is worth 500 and sits between 10 diamonds and 10 hearts.

The Auction class runs one round of bidding: it starts left of the dealer,
goes round the table, and a player who passes is out for the rest of it.
"""

from dataclasses import dataclass

from .cards import CLUBS, DIAMONDS, HEARTS, SPADES

NO_TRUMPS = "NT"
BID_SUITS = (SPADES, CLUBS, DIAMONDS, HEARTS, NO_TRUMPS)

TRICKS, MISERE, OPEN_MISERE = "tricks", "misere", "open_misere"
PASS = "PASS"


@dataclass(frozen=True)
class Bid:
    kind: str                 # TRICKS, MISERE or OPEN_MISERE
    tricks: int = 0           # 6..10 for trick bids
    suit: str | None = None   # S, C, D, H or NT for trick bids

    @property
    def value(self) -> int:
        """Avondale points: won if the bid is made, lost if it fails."""
        if self.kind == MISERE:
            return 250
        if self.kind == OPEN_MISERE:
            return 500
        return 40 + 100 * (self.tricks - 6) + 20 * BID_SUITS.index(self.suit)

    @property
    def trump(self) -> str | None:
        """The trump suit, or None for no trumps and both misères."""
        if self.kind == TRICKS and self.suit != NO_TRUMPS:
            return self.suit
        return None

    @property
    def is_misere(self) -> bool:
        return self.kind in (MISERE, OPEN_MISERE)

    @property
    def rank(self) -> int:
        """Position in the auction ladder: higher beats lower."""
        return _LADDER_POSITION[self]

    def __str__(self) -> str:
        if self.kind == MISERE:
            return "MISERE"
        if self.kind == OPEN_MISERE:
            return "OPEN MISERE"
        return f"{self.tricks}{self.suit}"

    __repr__ = __str__


def trick_bid(tricks: int, suit: str) -> Bid:
    if tricks not in range(6, 11) or suit not in BID_SUITS:
        raise ValueError(f"no such bid: {tricks}{suit}")
    return Bid(TRICKS, tricks, suit)


MISERE_BID = Bid(MISERE)
OPEN_MISERE_BID = Bid(OPEN_MISERE)


def _build_ladder() -> tuple[Bid, ...]:
    by_points = sorted((Bid(TRICKS, n, s) for n in range(6, 11) for s in BID_SUITS),
                       key=lambda b: b.value)
    ladder = []
    for bid in by_points:
        if bid == Bid(TRICKS, 8, SPADES):
            ladder.append(MISERE_BID)
        if bid == Bid(TRICKS, 10, HEARTS):
            ladder.append(OPEN_MISERE_BID)
        ladder.append(bid)
    return tuple(ladder)


ALL_BIDS = _build_ladder()  # lowest first: 6S, 6C, ..., 7NT, MISERE, 8S, ..., 10D, OPEN MISERE, 10H, 10NT
_LADDER_POSITION = {bid: i for i, bid in enumerate(ALL_BIDS)}


def parse_bid(text: str):
    """"7H", "10NT", "MISERE", "OPEN MISERE" or "PASS" -> a Bid (or PASS)."""
    t = " ".join(text.upper().split())
    if t in ("PASS", "P"):
        return PASS
    if t in ("MISERE", "MIS"):
        return MISERE_BID
    if t in ("OPEN MISERE", "OPEN MIS", "OM"):
        return OPEN_MISERE_BID
    for suit in BID_SUITS:
        if t.endswith(suit):
            try:
                return trick_bid(int(t[:-len(suit)]), suit)
            except ValueError:
                break
    raise ValueError(f"not a bid: {text!r}")


class Auction:
    """One round of bidding. Players are numbered 0-3 clockwise."""

    def __init__(self, first_bidder: int):
        self.current_player = first_bidder
        self.history: list[tuple[int, object]] = []  # (player, Bid or PASS)
        self.passed: set[int] = set()
        self.high_bid: Bid | None = None
        self.high_bidder: int | None = None

    @property
    def is_over(self) -> bool:
        return len(self.passed) == 4 or (len(self.passed) == 3 and self.high_bid is not None)

    @property
    def all_passed(self) -> bool:
        """Nobody bid: the cards are thrown in and redealt."""
        return len(self.passed) == 4

    def legal_calls(self) -> list:
        if self.is_over:
            return []
        start = 0 if self.high_bid is None else self.high_bid.rank + 1
        return [PASS, *ALL_BIDS[start:]]

    def call(self, call) -> None:
        """The current player passes or bids."""
        if call not in self.legal_calls():
            raise ValueError(f"player {self.current_player} cannot call {call} "
                             f"(the bid to beat is {self.high_bid})")
        player = self.current_player
        self.history.append((player, call))
        if call == PASS:
            self.passed.add(player)
        else:
            self.high_bid, self.high_bidder = call, player
        if not self.is_over:
            nxt = (player + 1) % 4
            while nxt in self.passed:
                nxt = (nxt + 1) % 4
            self.current_player = nxt
