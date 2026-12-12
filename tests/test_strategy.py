"""Step 2: each rule the rule-based player follows."""

import random

from five_hundred.bidding import MISERE_BID, OPEN_MISERE_BID, PASS, Auction, parse_bid
from five_hundred.cards import JOKER, deal, parse_card, parse_cards
from five_hundred.game import KITTY, PLAY, Game, Hand
from five_hundred.play import CardPlay, legal_plays
from five_hundred.simulate import check_hand
from five_hundred.strategy import (PlayerView, RuleBasedPlayer, choose_bid, choose_discards,
                                   choose_play, estimate_tricks, misere_danger, misere_strength)


def bidding_view(cards, me=0, auction_calls=()):
    """A view at player `me`'s turn to bid, after the given calls."""
    auction = Auction(first_bidder=(me - len(auction_calls)) % 4)
    for call in auction_calls:
        auction.call(call)
    assert auction.current_player == me
    view = PlayerView(me=me, my_cards=parse_cards(cards), auction=list(auction.history),
                      high_bid=auction.high_bid, high_bidder=auction.high_bidder)
    return view, auction.legal_calls()


def play_view(me, cards, contract, declarer, trick=(), tricks=(), discards=()):
    """A view during play. trick: (player, card text) already played this trick."""
    players = [p for p, _ in trick]
    plays = [c if isinstance(c, CardPlay) else CardPlay(parse_card(c)) for _, c in trick]
    view = PlayerView(me=me, phase=PLAY, my_cards=parse_cards(cards), contract=parse_bid(contract)
                      if isinstance(contract, str) else contract, declarer=declarer,
                      trick_players=players, trick_plays=plays, tricks=list(tricks),
                      my_discards=parse_cards(discards) if isinstance(discards, str) else list(discards))
    legal = legal_plays(view.my_cards, plays, view.trump)
    return view, legal


def chosen_card(view, legal):
    return str(choose_play(view, legal).card)


# ---- hand estimates and bidding ---------------------------------------------------

STRONG_HEARTS = "JK JH JD AH KH 9H 6H AS AC 5D"


def test_trumps_bowers_joker_and_aces_count_as_tricks():
    assert estimate_tricks(parse_cards(STRONG_HEARTS), "H") >= 7
    assert estimate_tricks(parse_cards("5S 6S 7C 8C 5D 6D 7D 5H 6H 7H"), "H") < 1


def test_hand_is_worth_more_in_its_long_suit():
    cards = parse_cards(STRONG_HEARTS)
    assert estimate_tricks(cards, "H") > max(estimate_tricks(cards, s) for s in "SCD")


def test_no_trumps_counts_the_joker_and_aces():
    # joker 1 + four aces at 0.9 each
    assert estimate_tricks(parse_cards("JK AS AC AD AH 5S 6C 7D 8H 9H"), "NT") == 4.6


def test_strong_hand_bids_lowest_bid_in_its_best_suit():
    view, legal = bidding_view(STRONG_HEARTS)
    assert choose_bid(view, legal) == parse_bid("6H")


def test_strong_hand_outbids_an_opponent():
    view, legal = bidding_view(STRONG_HEARTS, me=1, auction_calls=[parse_bid("7S")])
    assert choose_bid(view, legal) == parse_bid("7H")


def test_stops_at_what_it_expects_to_make():
    view, legal = bidding_view("AH KH 9H 6H 5H AS 5C 6C 7D 8D", me=1, auction_calls=[parse_bid("9S")])
    assert choose_bid(view, legal) == PASS


def test_weak_hand_passes():
    view, legal = bidding_view("QS 9S 7C 8C KD 6D 7D QH 6H 7H")
    assert choose_bid(view, legal) == PASS


def test_never_outbids_partner():
    # Player 2 bid 6S; player 3 passed; player 0 is player 2's partner.
    view, legal = bidding_view(STRONG_HEARTS, me=0, auction_calls=[parse_bid("6S"), PASS])
    assert view.high_bidder == 2
    assert choose_bid(view, legal) == PASS


def test_hand_with_no_high_cards_bids_misere():
    cards = "5S 6S 7S 5C 6C 8C 4D 6D 10D 7H"
    assert misere_strength(parse_cards(cards)) == "closed"
    view, legal = bidding_view(cards)
    assert choose_bid(view, legal) == MISERE_BID


def test_joker_rules_out_misere():
    assert misere_strength([JOKER] + parse_cards("5S 6S 7S 5C 6C 8C 4D 6D 7H")) is None


# ---- the kitty ----------------------------------------------------------------------

def test_discards_keep_trumps_and_empty_short_suits():
    cards = parse_cards("JK JH JD AH KH 9H 6H 5H AS 7C 9D 5C 8S")
    discards = set(choose_discards(cards, parse_bid("8H")))
    # Empties clubs and diamonds (to trump them later), and keeps the ace of spades with its partner.
    assert discards == set(parse_cards("7C 5C 9D"))


def test_discards_keep_aces():
    cards = parse_cards("JH JD AH KH QH 10H 9H AS AC 5D 6D 7S 6C")
    assert not set(choose_discards(cards, parse_bid("8H"))) & set(parse_cards("AS AC"))


def test_misere_discards_the_highest_cards():
    cards = [JOKER] + parse_cards("AS KC 5S 6S 7S 5C 6C 8C 4D 6D 7D 5H")
    assert set(choose_discards(cards, MISERE_BID)) == {JOKER, parse_card("AS"), parse_card("KC")}


def test_misere_discards_a_lone_king_first_and_keeps_small_cards_that_protect():
    # The ace of spades has five small spades under it; the king of clubs has nothing.
    cards = parse_cards("AS 5S 6S 7S 8S 9S KC 4H 5H 6H 4D 5D 6D")
    discards = choose_discards(cards, MISERE_BID)
    assert discards[0] == parse_card("KC")
    assert not set(discards) & set(parse_cards("5S 6S 7S 8S 9S"))  # they keep the ace safe


def test_misere_danger():
    mine = parse_cards("AS 5S 6S 7S 8S QD")
    unseen = [c for c in parse_cards("9S 10S JS QS KS 5D 6D 7D 8D 9D 10D JD")]
    assert misere_danger(parse_card("AS"), mine, unseen) == 5 - 4   # 5 unseen spades under it, 4 of mine
    assert misere_danger(parse_card("QD"), mine, unseen) == 7       # 7 unseen diamonds under it, none mine
    assert misere_danger(JOKER, mine, unseen) == 100


# ---- card play --------------------------------------------------------------------

def test_bidder_draws_trumps_with_a_top_trump():
    view, legal = play_view(0, "JK JH 9H AS 5C 6D", "7H", declarer=0)
    assert chosen_card(view, legal) == "JK"


def test_bidder_stops_drawing_trumps_when_none_are_left_out():
    # Every other trump has been played, so lead the ace of spades instead.
    others = parse_cards("JH JD AH KH QH 10H 9H 8H 7H 6H 5H 4H")
    tricks = [(1, (1, 2, 3, 0), tuple(CardPlay(c) for c in others[i:i + 4]), 0) for i in range(0, 12, 4)]
    view, legal = play_view(0, "JK AS 5C 6D", "7H", declarer=0, tricks=tricks)
    assert chosen_card(view, legal) == "AS"


def test_leads_an_ace_nobody_can_beat():
    view, legal = play_view(1, "AC 5C 7D 8D 9D", "7H", declarer=0)
    assert chosen_card(view, legal) == "AC"


def test_otherwise_leads_low_from_longest_suit():
    view, legal = play_view(1, "KC 5C 7D 8D 9D", "7H", declarer=0)
    assert chosen_card(view, legal) == "7D"


def test_wins_as_cheaply_as_possible():
    view, legal = play_view(1, "AC QC 9C 5C", "7H", declarer=0, trick=[(0, "10C")])
    assert chosen_card(view, legal) == "QC"


def test_trumps_in_with_the_lowest_trump_when_void():
    view, legal = play_view(1, "JH 9H 5H 6D", "7H", declarer=0, trick=[(0, "AC")])
    assert chosen_card(view, legal) == "5H"


def test_plays_low_when_partner_is_winning():
    # Player 2's ace is winning; player 3 plays after; player 0 (partner) keeps the king.
    view, legal = play_view(0, "KC 9C 5C", "7H", declarer=0, trick=[(1, "10C"), (2, "AC"), (3, "6C")])
    assert chosen_card(view, legal) == "5C"


def test_does_not_trump_partners_winning_card():
    view, legal = play_view(0, "JH 9H 6D", "7H", declarer=0, trick=[(1, "10C"), (2, "AC"), (3, "6C")])
    assert chosen_card(view, legal) == "6D"


def test_throws_cheapest_card_when_it_cannot_win():
    view, legal = play_view(1, "9C 5C", "7H", declarer=0, trick=[(0, "AC")])
    assert chosen_card(view, legal) == "5C"


def test_misere_bidder_ducks_with_highest_losing_card():
    view, legal = play_view(0, "QC 9C 6C 5C", MISERE_BID, declarer=0, trick=[(3, "10C")])
    assert chosen_card(view, legal) == "9C"


def test_misere_bidder_leads_lowest_card():
    view, legal = play_view(0, "QC 9C 6D 4D", MISERE_BID, declarer=0)
    assert chosen_card(view, legal) == "4D"


def test_misere_defender_stays_under_the_bidders_winning_card():
    view, legal = play_view(3, "QC 8C 6C", MISERE_BID, declarer=1, trick=[(1, "9C")])
    assert chosen_card(view, legal) == "8C"


def test_misere_bidder_throws_its_most_dangerous_card_when_void():
    # No clubs: the queen of diamonds (nothing under it) is worse than the ace of spades (four under it).
    view, legal = play_view(0, "AS 5S 6S 7S 8S QD 4D", MISERE_BID, declarer=0, trick=[(3, "5C")])
    assert chosen_card(view, legal) == "QD"


def test_misere_defender_never_leads_a_suit_the_bidder_is_out_of():
    # Trick 1: player 1 led 6C, I (3) played 8C, the bidder (0) threw 9H: the bidder has no clubs.
    done = (1, (1, 3, 0), tuple(CardPlay(parse_card(c)) for c in ("6C", "8C", "9H")), 3)
    view, legal = play_view(3, "5C QC 6S 7S", MISERE_BID, declarer=0, tricks=[done])
    assert chosen_card(view, legal) == "6S"
    # Without that trick, 5C (nothing unseen under it) would be the better lead.
    view, legal = play_view(3, "5C QC 6S 7S", MISERE_BID, declarer=0)
    assert chosen_card(view, legal) == "5C"


def test_open_misere_defender_leads_under_all_the_bidders_cards():
    view, legal = play_view(1, "6C QC 7S 4D", OPEN_MISERE_BID, declarer=0)
    view.exposed = parse_cards("8C 9C 5S 6S")
    assert chosen_card(view, legal) == "6C"  # the bidder must win it with 8C or 9C


def test_open_misere_defender_without_a_trap_leads_the_bidders_longest_suit():
    # No card of mine is under all the bidder's cards in a suit; spades is its longest suit.
    view, legal = play_view(1, "10C QC 9S 9H", OPEN_MISERE_BID, declarer=0)
    view.exposed = parse_cards("8C 9C 5S 6S 8S 4H")
    assert chosen_card(view, legal) == "9S"


def test_misere_defender_who_cannot_follow_throws_a_high_card():
    # Player 1 led 7C and is winning; I can't follow, so I keep my small cards for later leads.
    view, legal = play_view(3, "AS 5S KD 4D", MISERE_BID, declarer=0, trick=[(1, "7C")])
    assert chosen_card(view, legal) == "AS"


# ---- fair play and whole hands ------------------------------------------------------

def test_view_hides_other_players_cards():
    """Two deals that differ only in cards player 0 can't see give player 0 the same view."""
    hands, kitty = deal(random.Random(4))
    swapped = [list(h) for h in hands]
    swapped[1][0], swapped[3][0] = hands[3][0], hands[1][0]   # swap two opponents' cards
    views = []
    for hs in (hands, swapped):
        hand = Hand(dealer=3, hands=hs, kitty=kitty)
        hand.apply(parse_bid("6S"))
        for _ in range(3):
            hand.apply(PASS)
        assert hand.phase == KITTY
        hand.apply(choose_discards(hand.hands[0], hand.contract))
        views.append(PlayerView.of(hand, 0))
    assert views[0] == views[1]
    assert set(views[0].unseen()) == set(c for h in hands[1:] for c in h)


def test_rule_based_players_play_legal_hands():
    rng = random.Random(7)
    players = [RuleBasedPlayer() for _ in range(4)]
    contracts = set()
    for i in range(300):
        hand = Hand.deal(i % 4, rng)
        while hand.phase != "done":
            hand.apply(players[hand.current_player].choose_action(hand, hand.legal_actions()))
        check_hand(hand)
        if hand.contract:
            contracts.add(hand.contract.kind)
    assert {"tricks", "misere"} <= contracts


def test_rule_based_game_ends_with_a_winner():
    game = Game([RuleBasedPlayer() for _ in range(4)], rng=random.Random(5))
    assert game.play() in (0, 1)
