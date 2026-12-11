"""One hand of 500 as a step-by-step machine, and a whole game to 500.

In plain words: a Hand always knows three things:
  * hand.phase           - "bidding", "kitty", "play" or "done"
  * hand.current_player  - whose turn it is (0-3)
  * hand.legal_actions() - everything that player is allowed to do now
and you move it forward with hand.apply(action). The actions are:
  * bidding: a Bid or PASS
  * kitty:   the 3 cards the bidder throws away (after picking up the kitty)
  * play:    a CardPlay (or just a Card, unless you're leading the joker in no trumps)

Anything illegal raises ValueError, so a computer player can never cheat on
the rules. This "state + legal actions + apply" shape is also what the ML
step will use later: a model looks at the state and scores the legal actions.

Game plays Hands one after another, adding up scores, until a team wins.
"""

import random
from itertools import combinations

from .bidding import OPEN_MISERE, PASS, Auction, Bid
from .cards import Card, deal, make_deck, suit_of
from .play import CardPlay, led_suit, legal_plays, trick_winner
from .scoring import add_scores, game_winner, score_hand, team_of

BIDDING, KITTY, PLAY, DONE = "bidding", "kitty", "play", "done"


def next_player(player: int) -> int:
    return (player + 1) % 4


def partner_of(player: int) -> int:
    return (player + 2) % 4


class Trick:
    def __init__(self, leader: int):
        self.leader = leader
        self.players: list[int] = []
        self.plays: list[CardPlay] = []
        self.winner: int | None = None

    def __repr__(self) -> str:
        cards = " ".join(f"P{p}:{c}" for p, c in zip(self.players, self.plays))
        return f"Trick({cards} -> P{self.winner})"


class Hand:
    def __init__(self, dealer: int, hands: list[list[Card]], kitty: list[Card]):
        cards = [c for h in hands for c in h] + list(kitty)
        if [len(h) for h in hands] != [10] * 4 or len(kitty) != 3 or set(cards) != set(make_deck()):
            raise ValueError("a hand needs four 10-card hands and a 3-card kitty using the whole deck")
        self.dealer = dealer
        self.dealt_hands = [list(h) for h in hands]  # kept for the record (and for ML later)
        self.hands = [list(h) for h in hands]          # the cards each player holds now
        self.kitty = list(kitty)
        self.auction = Auction(first_bidder=next_player(dealer))
        self.phase = BIDDING
        self.contract: Bid | None = None
        self.declarer: int | None = None
        self.discards: list[Card] = []
        self.tricks: list[Trick] = []       # finished tricks
        self.trick: Trick | None = None     # the trick being played
        self.tricks_won = [0, 0, 0, 0]
        self.shown_void: list[set[str]] = [set() for _ in range(4)]
        self.score_changes: tuple[int, int] | None = None
        self._turn: int | None = None

    @classmethod
    def deal(cls, dealer: int, rng: random.Random) -> "Hand":
        hands, kitty = deal(rng)
        return cls(dealer, hands, kitty)

    # ---- what the table looks like -------------------------------------------------

    @property
    def trump(self) -> str | None:
        return self.contract.trump if self.contract else None

    @property
    def is_redeal(self) -> bool:
        """Everybody passed: nothing is scored, and the next dealer deals again."""
        return self.phase == DONE and self.contract is None

    def is_active(self, player: int) -> bool:
        """In misère the bidder's partner puts their cards down and sits out."""
        return not (self.contract and self.contract.is_misere
                    and player == partner_of(self.declarer))

    @property
    def current_player(self) -> int | None:
        if self.phase == BIDDING:
            return self.auction.current_player
        if self.phase == KITTY:
            return self.declarer
        if self.phase == PLAY:
            return self._turn
        return None

    @property
    def exposed_cards(self) -> list[Card] | None:
        """Open misère: the bidder's cards are face up from the end of the first trick."""
        if self.contract and self.contract.kind == OPEN_MISERE and self.tricks:
            return list(self.hands[self.declarer])
        return None

    def team_tricks(self) -> list[int]:
        return [self.tricks_won[0] + self.tricks_won[2], self.tricks_won[1] + self.tricks_won[3]]

    # ---- the rules ----------------------------------------------------------------

    def legal_actions(self) -> list:
        if self.phase == BIDDING:
            return self.auction.legal_calls()
        if self.phase == KITTY:
            return [tuple(three) for three in combinations(self.hands[self.declarer], 3)]
        if self.phase == PLAY:
            return legal_plays(self.hands[self._turn], self.trick.plays, self.trump,
                               self.shown_void[self._turn])
        return []

    def apply(self, action) -> None:
        if self.phase == BIDDING:
            self._bid(action)
        elif self.phase == KITTY:
            self._discard(action)
        elif self.phase == PLAY:
            self._play(action)
        else:
            raise ValueError("the hand is over")

    def _bid(self, call) -> None:
        self.auction.call(call)
        if not self.auction.is_over:
            return
        if self.auction.all_passed:
            self.phase = DONE
            self.score_changes = (0, 0)
            return
        self.contract = self.auction.high_bid
        self.declarer = self.auction.high_bidder
        self.hands[self.declarer] += self.kitty  # the bidder picks up the kitty: 13 cards
        self.phase = KITTY

    def _discard(self, cards) -> None:
        cards = list(cards)
        hand = self.hands[self.declarer]
        if len(cards) != 3 or len(set(cards)) != 3 or any(c not in hand for c in cards):
            raise ValueError(f"the bidder must discard 3 different cards from their hand, not {cards}")
        for card in cards:
            hand.remove(card)
        self.discards = cards
        self.phase = PLAY
        self._start_trick(self.declarer)  # the bidder leads the first trick

    def _start_trick(self, leader: int) -> None:
        self.trick = Trick(leader)
        self._turn = leader

    def _play(self, action) -> None:
        play = action if isinstance(action, CardPlay) else CardPlay(action)
        player = self._turn
        if play not in self.legal_actions():
            raise ValueError(f"player {player} cannot play {play} now")
        if self.trick.plays:
            suit = led_suit(self.trick.plays[0], self.trump)
            if suit_of(play.card, self.trump) != suit:
                self.shown_void[player].add(suit)  # they couldn't follow suit
        self.hands[player].remove(play.card)
        self.trick.players.append(player)
        self.trick.plays.append(play)

        players_in_trick = 3 if self.contract.is_misere else 4
        if len(self.trick.plays) < players_in_trick:
            nxt = next_player(player)
            while not self.is_active(nxt):
                nxt = next_player(nxt)
            self._turn = nxt
            return

        winner = self.trick.players[trick_winner(self.trick.plays, self.trump)]
        self.trick.winner = winner
        self.tricks.append(self.trick)
        self.tricks_won[winner] += 1
        misere_lost = self.contract.is_misere and winner == self.declarer
        if misere_lost or len(self.tricks) == 10:
            self._finish()
        else:
            self._start_trick(winner)

    def _finish(self) -> None:
        self.phase = DONE
        self.trick = None
        self._turn = None
        declarer_team = team_of(self.declarer)
        tricks = self.team_tricks()
        if self.contract.is_misere:
            tricks[declarer_team] = self.tricks_won[self.declarer]
        self.score_changes = score_hand(self.contract, declarer_team, tricks)


class Game:
    """A whole game: hands are played until a team reaches 500 or falls to -500.

    players: four objects with a choose_action(hand, legal_actions) method.
    """

    def __init__(self, players, rng: random.Random | None = None, first_dealer: int = 0,
                 max_hands: int = 2000):
        if len(players) != 4:
            raise ValueError("500 needs four players")
        self.players = players
        self.rng = rng or random.Random()
        self.dealer = first_dealer
        self.scores = (0, 0)
        self.winner: int | None = None
        self.hands: list[Hand] = []
        self.max_hands = max_hands

    def play_hand(self) -> Hand:
        if self.winner is not None:
            raise ValueError("the game is already over")
        hand = Hand.deal(self.dealer, self.rng)
        while hand.phase != DONE:
            player = hand.current_player
            hand.apply(self.players[player].choose_action(hand, hand.legal_actions()))
        if not hand.is_redeal:
            declarer_team = team_of(hand.declarer)
            self.scores = add_scores(self.scores, hand.score_changes, declarer_team)
            self.winner = game_winner(self.scores, declarer_team)
        self.hands.append(hand)
        self.dealer = next_player(self.dealer)  # the deal passes to the left, redeal or not
        return hand

    def play(self) -> int:
        """Play to the end and return the winning team (0 or 1)."""
        while self.winner is None:
            if len(self.hands) >= self.max_hands:
                raise RuntimeError(f"no winner after {self.max_hands} hands")
            self.play_hand()
        return self.winner
