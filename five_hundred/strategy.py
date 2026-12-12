"""A rule-based computer player: plays roughly like a sensible human.

In plain words, it has three jobs:

1. Bidding. estimate_tricks() counts how many tricks a hand is likely to take
   in each suit and in no trumps (trumps, bowers, joker, aces, guarded kings,
   short suits to trump in, long suits in no trumps). It adds 2.5 tricks for
   partner and the kitty, then bids the lowest legal bid it expects to make in
   its best suit, or passes. It never outbids its own partner. Hands with no
   high cards at all bid misère.

2. The kitty. After picking up the kitty the bidder throws away its 3 weakest
   cards: never trumps if it can help it, and preferably whole short side
   suits, so it can trump them later. In misère it throws away its 3 most
   dangerous cards instead (see misere_danger): the joker first, then high
   cards with no smaller cards of their own suit to protect them.

3. Card play.
   * The bidder draws trumps: while opponents may still hold trumps, it leads
     its top trump if nobody else can beat it.
   * Otherwise lead a card nobody can beat (like an ace), else a low card from
     your longest suit.
   * When following: if partner is already winning, play your cheapest card.
     Otherwise win as cheaply as you can, or throw your cheapest card.
   * Misère (the bidder must lose every trick; its partner sits out):
     - The bidder leads its safest card (fewest unseen cards that could go
       under it). When following suit it ducks with its highest card that
       still loses. When it can't follow, it throws its most dangerous card.
     - The defenders lead suits the bidder is likely long in, with their
       lowest card, so the bidder runs out of small cards and has to win.
       They never lead a suit the bidder has shown it's out of. They keep
       under the bidder's card when it's winning, and when they can't
       follow they throw high cards, keeping low ones for later leads.
     - Open misère: the same player, but from trick 2 the defenders can see
       the bidder's cards. A defender on lead looks for a suit where it holds
       a card lower than all of the bidder's cards in that suit: the bidder
       then has to win the trick. Otherwise it leads the suit the bidder
       holds most of.

The player only looks at a PlayerView: its own cards plus everything that is
public (bids, played cards, the exposed open-misère hand). It never sees
other players' cards.
"""

import math
from dataclasses import dataclass, field

from .bidding import (BID_SUITS, MISERE_BID, NO_TRUMPS, OPEN_MISERE_BID, PASS, TRICKS, Bid)
from .cards import ACE, KING, QUEEN, SUITS, Card, make_deck, power, suit_of
from .game import BIDDING, KITTY
from .play import CardPlay, led_suit, trick_winner
from .scoring import team_of

PARTNER_AND_KITTY_TRICKS = 2.5  # what a bidder expects partner + kitty to add, on average
DECK = tuple(make_deck())


# ---- what one player can see -------------------------------------------------------

@dataclass
class PlayerView:
    me: int
    phase: str = BIDDING
    my_cards: list = field(default_factory=list)
    auction: list = field(default_factory=list)       # (player, Bid or PASS)
    high_bid: Bid | None = None
    high_bidder: int | None = None
    contract: Bid | None = None
    declarer: int | None = None
    trick_players: list = field(default_factory=list)  # the trick being played
    trick_plays: list = field(default_factory=list)
    tricks: list = field(default_factory=list)         # finished: (leader, players, plays, winner)
    my_discards: list = field(default_factory=list)    # only the bidder knows these
    exposed: list | None = None                         # the open-misère hand, once shown

    @classmethod
    def of(cls, hand, me: int) -> "PlayerView":
        trick = hand.trick
        return cls(
            me=me, phase=hand.phase, my_cards=list(hand.hands[me]),
            auction=list(hand.auction.history),
            high_bid=hand.auction.high_bid, high_bidder=hand.auction.high_bidder,
            contract=hand.contract, declarer=hand.declarer,
            trick_players=list(trick.players) if trick else [],
            trick_plays=list(trick.plays) if trick else [],
            tricks=[(t.leader, tuple(t.players), tuple(t.plays), t.winner) for t in hand.tricks],
            my_discards=list(hand.discards) if hand.declarer == me else [],
            exposed=hand.exposed_cards if hand.declarer != me else None,
        )

    @property
    def trump(self) -> str | None:
        return self.contract.trump if self.contract else None

    def unseen(self) -> list[Card]:
        """Cards this player can't see: in other hands (or the discards, if not the bidder)."""
        seen = set(self.my_cards) | set(self.my_discards) | set(self.exposed or [])
        seen |= {p.card for _, _, plays, _ in self.tricks for p in plays}
        seen |= {p.card for p in self.trick_plays}
        return [c for c in DECK if c not in seen]


# ---- 1. bidding ---------------------------------------------------------------------

def _side_suit_tricks(cards: list[Card], no_trumps: bool) -> float:
    ranks = sorted((c.rank for c in cards), reverse=True)
    n, tricks = len(ranks), 0.0
    if ACE in ranks:
        tricks += 0.9
    if KING in ranks and n >= 2:
        tricks += 0.6 if ACE in ranks else 0.35
    if no_trumps:
        if QUEEN in ranks and n >= 3:
            tricks += 0.25
        if n >= 5 and ranks[0] >= KING:
            tricks += 0.6 * (n - 4)  # long suits run once the top cards are gone
    return tricks


def estimate_tricks(cards: list[Card], strain: str) -> float:
    """How many tricks these cards alone are likely to take with `strain` as trumps ("NT" = no trumps)."""
    trump = None if strain == NO_TRUMPS else strain
    groups = {s: [] for s in SUITS}
    tricks = 0.0
    for card in cards:
        if card.is_joker and trump is None:
            tricks += 1.0  # the joker always wins a trick in no trumps
        else:
            groups[suit_of(card, trump)].append(card)
    if trump is None:
        return round(tricks + sum(_side_suit_tricks(groups[s], True) for s in SUITS), 2)

    trumps = groups[trump]
    n = len(trumps)
    for card in trumps:
        p = power(card, trump)
        if p >= 99:                # joker, right bower
            tricks += 1.0
        elif p == 98:              # left bower
            tricks += 0.85
        elif card.rank == ACE:
            tricks += 0.75
        elif card.rank == KING:
            tricks += 0.5 if n >= 3 else 0.25
        else:                      # small trumps are worth more the more you have
            tricks += 0.55 if n >= 5 else 0.35 if n == 4 else 0.15
    spare_trumps = max(0, n - 2)
    for s in SUITS:
        if s == trump:
            continue
        tricks += _side_suit_tricks(groups[s], False)
        if spare_trumps and len(groups[s]) <= 1:  # a void or singleton to trump in
            tricks += 0.5 if not groups[s] else 0.25
            spare_trumps -= 1
    return round(tricks, 2)


def misere_strength(cards: list[Card]) -> str | None:
    """"open", "closed" or None: could this hand lose every trick?"""
    if any(c.is_joker for c in cards):
        return None
    by_suit = {}
    for card in cards:
        by_suit.setdefault(card.suit, []).append(card.rank)
    highest = max(c.rank for c in cards)
    if highest <= 9 and all(min(r) <= 6 for r in by_suit.values()):
        return "open"
    if highest <= 10 and all(min(r) <= 7 for r in by_suit.values()):
        return "closed"
    return None


def max_tricks(cards: list[Card], strain: str) -> int:
    """The most tricks this hand should bid in `strain`: own estimate plus partner and kitty."""
    return min(10, math.floor(estimate_tricks(cards, strain) + PARTNER_AND_KITTY_TRICKS))


def choose_bid(view: PlayerView, legal: list):
    if view.high_bidder is not None and team_of(view.high_bidder) == team_of(view.me):
        return PASS  # never outbid your partner
    bids = [b for b in legal if b != PASS]
    limits = {strain: max_tricks(view.my_cards, strain) for strain in BID_SUITS}
    # Best suit first: most tricks, then the higher-scoring suit.
    for strain in sorted(BID_SUITS, key=lambda s: (limits[s], BID_SUITS.index(s)), reverse=True):
        options = [b for b in bids if b.kind == TRICKS and b.suit == strain and b.tricks <= limits[strain]]
        if options:
            return min(options, key=lambda b: b.rank)
    misere = misere_strength(view.my_cards)
    if misere and MISERE_BID in bids:
        return MISERE_BID
    if misere == "open" and OPEN_MISERE_BID in bids:
        return OPEN_MISERE_BID
    return PASS


# ---- 2. the kitty -------------------------------------------------------------------

def choose_discards(cards: list[Card], contract: Bid) -> list[Card]:
    """The 3 cards the bidder throws away from its 13."""
    cards = list(cards)
    if contract.is_misere:
        return choose_misere_discards(cards)
    trump = contract.trump
    discards = []
    for _ in range(3):
        def keep_value(card):
            if card.is_joker:
                return 1000
            suit = suit_of(card, trump)
            if trump and suit == trump:
                return 500 + power(card, trump)
            length = sum(1 for c in cards if suit_of(c, trump) == suit)
            value = card.rank + 2 * length  # short suits go first
            if card.rank == ACE:
                value += 20
            elif card.rank == KING and length >= 2:
                value += 8
            return value
        worst = min(cards, key=keep_value)
        cards.remove(worst)
        discards.append(worst)
    return discards


def misere_danger(card: Card, my_cards, unseen) -> int:
    """How likely this card is to win a trick in misère: bigger is more dangerous.

    It's the number of cards other players might hold that are lower in the same
    suit (they could play under it), minus the number of my own lower cards in that
    suit (I can duck with those first). The joker always wins, so it's the worst.
    Example: a lone king is very dangerous; an ace with four small cards under it is not.
    """
    if card.is_joker:
        return 100
    below = lambda cards: sum(1 for c in cards if c.suit == card.suit and not c.is_joker and c.rank < card.rank)
    return below(unseen) - below(my_cards)


def choose_misere_discards(cards: list[Card]) -> list[Card]:
    """Misère: throw away 3 cards, one at a time, each time the one that leaves the rest safest.

    "Safest" means the smallest total danger of the cards kept. So a dangerous high
    card goes, but a small card that protects a high one in its suit stays.
    """
    cards = list(cards)
    unseen = [c for c in DECK if c not in cards]  # what's unseen doesn't change as I discard

    def danger_left(card):
        rest = [c for c in cards if c != card]
        dangers = [misere_danger(c, rest, unseen) for c in rest]
        return (sum(max(0, d) for d in dangers), sum(dangers), -card.rank)

    discards = []
    for _ in range(3):
        best = min(cards, key=danger_left)
        cards.remove(best)
        discards.append(best)
    return discards


# ---- 3. card play -------------------------------------------------------------------

def card_cost(card: Card, trump: str | None) -> int:
    """How much it hurts to give this card away: low off-suit cards are cheapest."""
    if card.is_joker:
        return 300
    if trump and suit_of(card, trump) == trump:
        return 100 + power(card, trump)
    return card.rank


def _cheapest(plays, trump):
    return min(plays, key=lambda p: card_cost(p.card, trump))


def _wins_now(view: PlayerView, play: CardPlay) -> bool:
    plays = view.trick_plays + [play]
    return trick_winner(plays, view.trump) == len(plays) - 1


def _is_boss(card: Card, trump, unseen) -> bool:
    """Nobody else can hold a higher card of this suit."""
    suit = suit_of(card, trump)
    return not any(suit_of(u, trump) == suit and power(u, trump) > power(card, trump) for u in unseen)


def _joker_lead(legal, unseen):
    """Leading the joker in no trumps: name the suit with the most cards still out."""
    joker_plays = [p for p in legal if p.card.is_joker]
    return max(joker_plays, key=lambda p: sum(1 for u in unseen if u.suit == p.called_suit))


def _lead(view: PlayerView, legal):
    trump, unseen = view.trump, view.unseen()
    if trump and view.me == view.declarer:
        my_trumps = [p for p in legal if suit_of(p.card, trump) == trump]
        trumps_out = [u for u in unseen if suit_of(u, trump) == trump]
        if my_trumps and trumps_out:  # draw trumps
            top = max(my_trumps, key=lambda p: power(p.card, trump))
            if _is_boss(top.card, trump, unseen):
                return top
            return min(my_trumps, key=lambda p: power(p.card, trump))
    side = [p for p in legal if not p.card.is_joker and suit_of(p.card, trump) != trump]
    bosses = [p for p in side if _is_boss(p.card, trump, unseen)]
    if bosses:
        return max(bosses, key=lambda p: p.card.rank)
    if side:
        length = lambda s: sum(1 for p in side if p.card.suit == s)
        longest = max({p.card.suit for p in side}, key=lambda s: (length(s), s))
        return min((p for p in side if p.card.suit == longest), key=lambda p: p.card.rank)
    choice = _cheapest(legal, trump)
    if choice.card.is_joker and trump is None:
        return _joker_lead(legal, unseen)
    return choice


def _follow(view: PlayerView, legal):
    trump = view.trump
    winner = view.trick_players[trick_winner(view.trick_plays, trump)]
    if team_of(winner) == team_of(view.me):
        return _cheapest(legal, trump)  # partner is winning: play low
    winners = [p for p in legal if _wins_now(view, p)]
    return _cheapest(winners or legal, trump)  # win as cheaply as possible, or throw the cheapest


def _open_misere_lead(view: PlayerView, plain):
    """A defender leading against a face-up hand: lead under all the bidder's cards in a suit.

    If the bidder holds only higher cards in that suit, they must follow and win the trick
    (partner stays under them). Pick the suit where the bidder's lowest card is highest.
    Returns None if no suit works.
    """
    bidder_low = {}
    for card in view.exposed:
        if not card.is_joker:
            bidder_low[card.suit] = min(card.rank, bidder_low.get(card.suit, 99))
    traps = [p for p in plain if p.card.suit in bidder_low and p.card.rank < bidder_low[p.card.suit]]
    if not traps:
        return None
    return min(traps, key=lambda p: (-bidder_low[p.card.suit], p.card.rank))


def _bidder_voids(view: PlayerView) -> set:
    """Suits the misère bidder has shown it's out of (it didn't follow when it could have had to)."""
    voids = set()
    tricks = [(players, plays) for _, players, plays, _ in view.tricks]
    tricks.append((view.trick_players, view.trick_plays))
    for players, plays in tricks:
        if not plays:
            continue
        suit = led_suit(plays[0], None)
        for player, play in zip(players[1:], plays[1:]):
            if player == view.declarer and play.card.suit != suit:
                voids.add(suit)
    return voids


def _defender_lead(view: PlayerView, plain):
    """A defender's lead: make the bidder use up its small cards in its long suits."""
    rank = lambda p: p.card.rank
    if view.exposed:  # open misère: the bidder's cards are face up
        trap = _open_misere_lead(view, plain)
        if trap:
            return trap
        held = lambda s: sum(1 for c in view.exposed if c.suit == s and not c.is_joker)
        suits = [p.card.suit for p in plain if held(p.card.suit)]
        if suits:
            longest = max(suits, key=held)
            return min((p for p in plain if p.card.suit == longest), key=rank)
        return min(plain, key=rank)
    # Closed misère: guess where the bidder is long. For my lowest card in each suit,
    # count the unseen cards above it (the bidder may have to play one) and below it
    # (the bidder could duck with one). Skip suits the bidder has shown it's out of.
    unseen, voids = view.unseen(), _bidder_voids(view)
    best, best_score = None, None
    for suit in {p.card.suit for p in plain} - voids:
        lead = min((p for p in plain if p.card.suit == suit), key=rank)
        above = sum(1 for u in unseen if u.suit == suit and u.rank > lead.card.rank)
        below = sum(1 for u in unseen if u.suit == suit and u.rank < lead.card.rank)
        score = (above - 2 * below, -lead.card.rank)
        if best_score is None or score > best_score:
            best, best_score = lead, score
    return best or min(plain, key=rank)


def _misere_play(view: PlayerView, legal):
    rank = lambda p: p.card.rank
    plain = [p for p in legal if not p.card.is_joker] or legal
    leading = not view.trick_plays
    if view.me == view.declarer:
        if leading:  # only ever trick 1: lead the card fewest unseen cards can go under
            unseen = view.unseen()
            under = lambda p: sum(1 for u in unseen if u.suit == p.card.suit and u.rank < p.card.rank)
            return min(plain, key=lambda p: (under(p), p.card.rank))
        losers = [p for p in legal if not _wins_now(view, p)]
        if not losers:
            return max(legal, key=rank)  # the bid is lost whatever happens
        suit = led_suit(view.trick_plays[0], None)
        if any(p.card.suit == suit for p in losers):
            return max(losers, key=rank)  # duck with the highest card that still loses
        unseen = view.unseen()  # can't follow: throw the most dangerous card
        return max(losers, key=lambda p: (misere_danger(p.card, view.my_cards, unseen), p.card.rank))
    if leading:
        return _defender_lead(view, plain)
    # Defenders: if the bidder is winning, stay under it with the highest card that does.
    winner = view.trick_players[trick_winner(view.trick_plays, None)]
    if winner == view.declarer:
        unders = [p for p in legal if not _wins_now(view, p)]
        if unders:
            return max(unders, key=rank)
    suit = led_suit(view.trick_plays[0], None)
    following = [p for p in plain if p.card.suit == suit]
    if following:
        return min(following, key=rank)  # keep the bar low for the bidder, who plays later
    return max(plain, key=rank)  # can't follow: throw a high card, keep small ones to lead


def choose_play(view: PlayerView, legal):
    if len(legal) == 1:
        return legal[0]
    if view.contract.is_misere:
        return _misere_play(view, legal)
    if not view.trick_plays:
        return _lead(view, legal)
    return _follow(view, legal)


class RuleBasedPlayer:
    """Plays by the rules of thumb above. Same choices every time for the same view."""

    def choose_action(self, hand, legal_actions):
        view = PlayerView.of(hand, hand.current_player)
        if view.phase == BIDDING:
            return choose_bid(view, legal_actions)
        if view.phase == KITTY:
            return tuple(choose_discards(view.my_cards, view.contract))
        return choose_play(view, legal_actions)
