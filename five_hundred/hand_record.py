"""One played hand, written down from your own seat: save it, load it, replay it, check it.

In plain words: after a real hand (or one against the computer) you only
know your own cards and what everyone played. A HandRecord holds exactly that:

* me, dealer       - your seat and the dealer's seat (0-3, clockwise)
* my_cards         - the 10 cards you were dealt
* auction          - every call in order, as (player, Bid or PASS)
* kitty, discards  - the 3 kitty cards you picked up and the 3 you threw
                     away, only if you were the bidder
* exposed          - open misère only, if you were a defender: the bidder's
                     9 cards, face up after trick 1 (optional)
* tricks           - each trick as a list of (player, CardPlay), leader first

The contract and the bidder come from the auction, so they can't disagree.

replay() walks through the hand card by card and returns a Replay: who won
each trick, the score, what you could see before every card (a PlayerView,
which the play checker will use later) and a list of Problems.

What can be checked depends on what you can see:
* Your own cards, and the open-misère bidder's face-up cards, are known, so
  every play from them is checked fully with legal_plays().
* Other players' cards are hidden. A card they play must still be one you
  haven't seen anywhere else. And if they didn't follow a suit, they had
  none of it, so if they later play that suit they revoked: "player 2
  didn't follow suit in trick 3". (In a hand that runs to 10 tricks every
  card a player held gets played, so this catches every revoke in the end.
  In a misère that stops early, a revoke with a card never played can't be
  seen.)
* Turn order, trick sizes (3 in misère, where the bidder's partner sits
  out), the joker lead in no trumps naming a suit, and play stopping when
  the misère bidder wins a trick.

The rules themselves aren't repeated here: they come from play.py.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from .bidding import OPEN_MISERE, PASS, Auction, Bid, parse_bid
from .cards import SUIT_NAMES, Card, make_deck, parse_card, suit_of
from .game import PLAY, next_player, partner_of
from .play import CardPlay, led_suit, legal_plays, trick_winner
from .scoring import score_hand, team_of
from .strategy import PlayerView

FORMAT_VERSION = 1
_DECK = frozenset(make_deck())

# Kinds of problem replay() can find.
ILLEGAL_PLAY = "illegal_play"      # a known hand (yours, or open misère's) broke the follow-suit rule
REVOKE = "revoke"                  # someone showed out of a suit, then played it later
CARD_NOT_HELD = "card_not_held"    # a card that player can't have had
OUT_OF_TURN = "out_of_turn"        # the wrong player played (includes the misère partner)
BAD_TRICK = "bad_trick"            # too many or too few cards in a trick
JOKER_CALL = "joker_call"          # joker led in no trumps / misère without naming a suit, or a suit named on any other card
PLAY_AFTER_END = "play_after_end"  # a trick recorded after the hand was over


@dataclass(frozen=True)
class Problem:
    kind: str
    trick: int    # counted from 1, like people do
    player: int
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass
class Step:
    """One card played, and what you could see just before it."""
    trick: int                         # counted from 1
    player: int
    play: CardPlay
    view: PlayerView                   # your view of the table before this card
    legal: list[CardPlay] | None       # every allowed play, when that player's cards are known


@dataclass
class Replay:
    steps: list[Step] = field(default_factory=list)
    problems: list[Problem] = field(default_factory=list)
    tricks: list[tuple] = field(default_factory=list)  # finished: (leader, players, plays, winner)
    tricks_won: list[int] = field(default_factory=lambda: [0, 0, 0, 0])
    finished: bool = False
    score_changes: tuple[int, int] | None = None       # (team 0, team 1), once finished

    @property
    def ok(self) -> bool:
        return not self.problems


# ---- turning cards, bids and plays into text and back -------------------------------

def _play_text(play: CardPlay) -> str:
    return str(play)  # "AS", or "JK(H)" for a joker led in no trumps calling hearts


def _parse_play(text: str) -> CardPlay:
    text = text.strip()
    if text.endswith(")") and "(" in text:
        card_text, called = text[:-1].split("(", 1)
        return CardPlay(parse_card(card_text), called.strip().upper())
    return CardPlay(parse_card(text))


def _to_play(value) -> CardPlay:
    if isinstance(value, CardPlay):
        return value
    if isinstance(value, Card):
        return CardPlay(value)
    return _parse_play(value)


def _to_cards(values) -> list[Card]:
    return [v if isinstance(v, Card) else parse_card(v) for v in values]


def _to_call(value):
    if value == PASS or isinstance(value, Bid):
        return value
    return parse_bid(value)


# ---- the record -----------------------------------------------------------------------

@dataclass
class HandRecord:
    me: int
    dealer: int
    my_cards: list[Card]
    auction: list[tuple[int, object]]
    tricks: list[list[tuple[int, CardPlay]]] = field(default_factory=list)
    kitty: list[Card] = field(default_factory=list)
    discards: list[Card] = field(default_factory=list)
    exposed: list[Card] | None = None

    def __post_init__(self):
        # Accept text ("AS", "7H", "JK(H)") as well as Card / Bid / CardPlay objects.
        self.my_cards = _to_cards(self.my_cards)
        self.kitty = _to_cards(self.kitty or [])
        self.discards = _to_cards(self.discards or [])
        if self.exposed is not None:
            self.exposed = _to_cards(self.exposed)
        self.auction = [(int(p), _to_call(c)) for p, c in self.auction]
        self.tricks = [[(int(p), _to_play(x)) for p, x in trick] for trick in self.tricks]
        self._check_setup()

    # ---- what the record says about the deal ----

    def _check_setup(self) -> None:
        """Things that must be right before the plays can mean anything. Raises ValueError."""
        if self.me not in range(4) or self.dealer not in range(4):
            raise ValueError("seats are numbered 0 to 3")
        _check_cards(self.my_cards, 10, "your hand")

        auction = Auction(first_bidder=next_player(self.dealer))
        for player, call in self.auction:
            if auction.is_over:
                raise ValueError(f"the bidding was already over before player {player} called {call}")
            if player != auction.current_player:
                raise ValueError(f"player {player} called {call} when it was "
                                 f"player {auction.current_player}'s turn to bid")
            auction.call(call)  # raises ValueError for a bid that's too low
        if not auction.is_over:
            raise ValueError("the bidding isn't finished")
        self._auction = auction

        if self.declarer == self.me:
            _check_cards(self.kitty, 3, "the kitty")
            if set(self.kitty) & set(self.my_cards):
                raise ValueError("a kitty card is also in your hand")
            _check_cards(self.discards, 3, "your discards")
            if not set(self.discards) <= set(self.my_cards) | set(self.kitty):
                raise ValueError("you can only discard cards from your hand or the kitty")
        elif self.kitty or self.discards:
            raise ValueError("the kitty and the discards are only known if you were the bidder")

        if self.exposed is not None:
            if not (self.contract and self.contract.kind == OPEN_MISERE and self.declarer != self.me):
                raise ValueError("an exposed hand only exists in open misère, when you're a defender")
            _check_cards(self.exposed, 9, "the open misère hand")
            if set(self.exposed) & set(self.my_cards):
                raise ValueError("a card in the open misère hand is also in your hand")

        if self.contract is None and self.tricks:
            raise ValueError("everybody passed, so no cards were played")

    @property
    def contract(self) -> Bid | None:
        return self._auction.high_bid if not self._auction.all_passed else None

    @property
    def declarer(self) -> int | None:
        return self._auction.high_bidder if self.contract else None

    @property
    def trump(self) -> str | None:
        return self.contract.trump if self.contract else None

    @property
    def starting_hand(self) -> list[Card]:
        """Your 10 cards at the first lead (after the kitty swap, if you were the bidder)."""
        if self.declarer == self.me:
            return [c for c in self.my_cards + self.kitty if c not in self.discards]
        return list(self.my_cards)

    def _who(self, player: int) -> str:
        return "you" if player == self.me else f"player {player}"

    # ---- replay -----------------------------------------------------------------

    def replay(self) -> Replay:
        """Play the record through card by card, checking everything that can be checked."""
        out = Replay()
        contract, declarer, trump = self.contract, self.declarer, self.trump
        if contract is None:  # all passed: a redeal, nothing to play
            out.finished, out.score_changes = True, (0, 0)
            return out

        trick_size = 3 if contract.is_misere else 4
        my_hand = self.starting_hand
        exposed_hand = None                              # the open misère hand, once it's face up
        shown_out = {p: {} for p in range(4)}            # player -> {suit: (trick, card)}
        revoked = set()                                  # (player, suit) already reported
        leader = declarer                                # the bidder leads the first trick

        def problem(kind, t, player, message):
            out.problems.append(Problem(kind, t, player, message))

        def next_in_turn(player):
            nxt = next_player(player)
            if contract.is_misere and nxt == partner_of(declarer):
                nxt = next_player(nxt)  # the misère partner sits out
            return nxt

        def check_revoke(t, player, card):
            suit = suit_of(card, trump)
            if suit in shown_out[player] and (player, suit) not in revoked:
                revoked.add((player, suit))
                t0, card0 = shown_out[player][suit]
                problem(REVOKE, t0, player,
                        f"{self._who(player)} didn't follow suit in trick {t0}: played {card0} on a "
                        f"{SUIT_NAMES[suit]} lead, but still had {card} (played in trick {t})")

        for t, trick in enumerate(self.tricks, start=1):
            if out.finished:
                first = trick[0][0] if trick else leader
                problem(PLAY_AFTER_END, t, first, f"trick {t} was recorded, but the hand was already over")
                break

            if contract.kind == OPEN_MISERE and t == 2 and self.exposed is not None:
                # Face up from the end of trick 1. (The bidder led trick 1, so they
                # can't have failed to follow in it.)
                exposed_hand = list(self.exposed)

            players, plays = [], []
            expected = leader
            for player, play in trick:
                if len(plays) == trick_size:
                    problem(BAD_TRICK, t, player, f"trick {t} has more than {trick_size} cards")
                    break
                if player != expected:
                    reason = (" (the misère bidder's partner sits out)"
                              if contract.is_misere and player == partner_of(declarer) else "")
                    problem(OUT_OF_TURN, t, player, f"{self._who(player)} played {play} in trick {t} "
                            f"when it was {self._who(expected)}'s turn{reason}")

                view = PlayerView(
                    me=self.me, phase=PLAY, my_cards=list(my_hand), auction=list(self.auction),
                    high_bid=contract, high_bidder=declarer, contract=contract, declarer=declarer,
                    trick_players=list(players), trick_plays=list(plays), tricks=list(out.tricks),
                    my_discards=list(self.discards) if declarer == self.me else [],
                    exposed=list(exposed_hand) if exposed_hand is not None else None)

                if player == self.me:
                    known = my_hand
                elif player == declarer and exposed_hand is not None:
                    known = exposed_hand
                else:
                    known = None

                legal = None
                if known is not None:
                    legal = legal_plays(known, plays, trump)
                    if play.card not in known:
                        problem(CARD_NOT_HELD, t, player,
                                f"{self._who(player)} played {play.card} in trick {t}, but "
                                f"{'you' if player == self.me else 'they'} didn't hold it")
                    elif play not in legal:
                        problem(ILLEGAL_PLAY, t, player, self._illegal_message(t, player, play, plays, legal))
                    if play.card in known:
                        known.remove(play.card)
                else:
                    if play.card not in view.unseen():
                        problem(CARD_NOT_HELD, t, player,
                                f"{self._who(player)} played {play.card} in trick {t}, but "
                                f"{self._where_seen(play.card, view)}")
                    elif play not in legal_plays([play.card], plays, trump):
                        problem(JOKER_CALL, t, player, _call_message(self._who(player), t, play, plays))

                if player != self.me:
                    check_revoke(t, player, play.card)
                    if plays and known is None:
                        led = led_suit(plays[0], trump)
                        if led is not None and suit_of(play.card, trump) != led:
                            shown_out[player].setdefault(led, (t, play.card))

                out.steps.append(Step(t, player, play, view, legal))
                players.append(player)
                plays.append(play)
                expected = next_in_turn(player)

            if len(plays) < trick_size:
                if t != len(self.tricks):
                    problem(BAD_TRICK, t, expected, f"trick {t} has only {len(plays)} of {trick_size} cards")
                break  # the last trick is still being played

            winner = players[trick_winner(plays, trump)]
            out.tricks.append((leader, tuple(players), tuple(plays), winner))
            out.tricks_won[winner] += 1
            leader = winner
            if (contract.is_misere and winner == declarer) or len(out.tricks) == 10:
                out.finished = True

        if out.finished:
            declarer_team = team_of(declarer)
            team_tricks = [out.tricks_won[0] + out.tricks_won[2], out.tricks_won[1] + out.tricks_won[3]]
            if contract.is_misere:
                team_tricks[declarer_team] = out.tricks_won[declarer]
            out.score_changes = score_hand(contract, declarer_team, team_tricks)
        return out

    def _illegal_message(self, t, player, play, plays, legal) -> str:
        who = self._who(player)
        if not plays:
            return _call_message(who, t, play, plays)
        led = led_suit(plays[0], self.trump)
        must = sorted({str(p.card) for p in legal})
        return (f"{who} played {play.card} in trick {t}, but had to follow "
                f"{SUIT_NAMES.get(led, led)} with {', '.join(must)}")

    def _where_seen(self, card: Card, view: PlayerView) -> str:
        if card in view.my_cards:
            return "you hold it"
        if card in view.my_discards:
            return "you discarded it"
        if view.exposed and card in view.exposed:
            return "it's in the face-up open misère hand"
        for i, (_, _, plays, _) in enumerate(view.tricks, start=1):
            if any(p.card == card for p in plays):
                return f"it was already played in trick {i}"
        return "it was already played in this trick"

    # ---- saving and loading -------------------------------------------------------

    def to_dict(self) -> dict:
        data = {
            "version": FORMAT_VERSION,
            "me": self.me,
            "dealer": self.dealer,
            "my_cards": [str(c) for c in self.my_cards],
            "auction": [[p, str(c)] for p, c in self.auction],
            "contract": str(self.contract) if self.contract else None,  # for people reading the file
            "declarer": self.declarer,
            "kitty": [str(c) for c in self.kitty],
            "discards": [str(c) for c in self.discards],
            "tricks": [[[p, _play_text(x)] for p, x in trick] for trick in self.tricks],
        }
        if self.exposed is not None:
            data["exposed"] = [str(c) for c in self.exposed]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "HandRecord":
        if data.get("version", FORMAT_VERSION) != FORMAT_VERSION:
            raise ValueError(f"unknown hand record version {data.get('version')}")
        record = cls(me=data["me"], dealer=data["dealer"], my_cards=data["my_cards"],
                     auction=data["auction"], tricks=data.get("tricks", []),
                     kitty=data.get("kitty", []), discards=data.get("discards", []),
                     exposed=data.get("exposed"))
        # contract and declarer are written for people; they must agree with the auction.
        if "contract" in data and data["contract"] != (str(record.contract) if record.contract else None):
            raise ValueError(f"the file says the contract was {data['contract']}, "
                             f"but the bidding gives {record.contract}")
        if "declarer" in data and data["declarer"] != record.declarer:
            raise ValueError(f"the file says player {data['declarer']} was the bidder, "
                             f"but the bidding gives player {record.declarer}")
        return record

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "HandRecord":
        return cls.from_dict(json.loads(text))

    def save(self, path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path) -> "HandRecord":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    # ---- from a computer-played hand ------------------------------------------------

    @classmethod
    def from_hand(cls, hand, me: int) -> "HandRecord":
        """What player `me` saw of a game.Hand (finished or still being played)."""
        if hand.auction.history and not hand.auction.is_over:
            raise ValueError("the bidding isn't finished yet")
        declarer = hand.declarer
        tricks = [list(zip(t.players, t.plays)) for t in hand.tricks]
        if hand.trick is not None and hand.trick.plays:
            tricks.append(list(zip(hand.trick.players, hand.trick.plays)))
        exposed = None
        open_misere = hand.contract is not None and hand.contract.kind == OPEN_MISERE
        if open_misere and declarer != me and len(tricks) >= 2:
            later = [p.card for trick in tricks[1:] for pl, p in trick if pl == declarer]
            exposed = later + list(hand.hands[declarer])
        mine = declarer == me
        return cls(me=me, dealer=hand.dealer, my_cards=list(hand.dealt_hands[me]),
                   auction=list(hand.auction.history), tricks=tricks,
                   kitty=list(hand.kitty) if mine else [],
                   discards=list(hand.discards) if mine else [], exposed=exposed)


def _check_cards(cards: list[Card], count: int, what: str) -> None:
    if len(cards) != count:
        raise ValueError(f"{what} should have {count} cards, not {len(cards)}")
    if len(set(cards)) != count:
        raise ValueError(f"{what} has the same card twice")
    if not set(cards) <= _DECK:
        raise ValueError(f"{what} has a card that isn't in the 500 deck")


def _call_message(who: str, t: int, play: CardPlay, plays: list) -> str:
    if play.card.is_joker and not plays and play.called_suit is None:
        return f"{who} led the joker in trick {t} without naming a suit"
    if play.called_suit is not None:
        return f"{who} named a suit with {play.card} in trick {t}, but only a joker lead in no trumps or misère names one"
    return f"{who} played {play} in trick {t}, which isn't allowed"
