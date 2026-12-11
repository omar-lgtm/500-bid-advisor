"""Rule 4 (kitty and the flow of a hand) and full games, using set-up hands."""

import random

import pytest

from five_hundred.bidding import MISERE_BID, OPEN_MISERE_BID, PASS, parse_bid
from five_hundred.cards import JOKER, make_deck, parse_cards
from five_hundred.game import BIDDING, DONE, KITTY, PLAY, Game, Hand
from five_hundred.play import CardPlay
from five_hundred.players import RandomPlayer

# A fixed deal. Dealer is player 3, so player 0 bids first.
P0 = parse_cards("JK JH JD AH KH QH 10H 9H 8H 7H")   # every top heart
P1 = parse_cards("AS KS QS JS 10S 9S 8S 7S 6S 5S")   # all spades
P2 = parse_cards("AC KC QC JC 10C 9C 8C 7C 6C 5C")   # all clubs
P3 = parse_cards("AD KD QD 10D 9D 8D 7D 6D 5D 4D")   # diamonds, no JD
KITTY_CARDS = parse_cards("6H 5H 4H")


def new_hand():
    return Hand(dealer=3, hands=[P0, P1, P2, P3], kitty=KITTY_CARDS)


def bid_and_pass(hand, bid):
    """Player 0 makes `bid`, the other three pass."""
    hand.apply(bid)
    for _ in range(3):
        hand.apply(PASS)


def test_hand_needs_the_whole_deck():
    with pytest.raises(ValueError):
        Hand(dealer=0, hands=[P0, P1, P2, P2], kitty=KITTY_CARDS)


def test_first_bidder_is_left_of_dealer():
    assert new_hand().current_player == 0
    assert Hand(dealer=0, hands=[P0, P1, P2, P3], kitty=KITTY_CARDS).current_player == 1


def test_all_pass_is_a_redeal():
    hand = new_hand()
    for _ in range(4):
        hand.apply(PASS)
    assert hand.phase == DONE and hand.is_redeal and hand.score_changes == (0, 0)


def test_bidder_picks_up_kitty_and_discards_three():
    hand = new_hand()
    bid_and_pass(hand, parse_bid("10H"))
    assert hand.phase == KITTY and hand.current_player == 0
    assert len(hand.hands[0]) == 13 and set(KITTY_CARDS) <= set(hand.hands[0])
    assert len(hand.legal_actions()) == 286  # 13 choose 3
    hand.apply(parse_cards("7H 8H 9H"))
    assert len(hand.hands[0]) == 10 and hand.discards == parse_cards("7H 8H 9H")
    assert hand.phase == PLAY


@pytest.mark.parametrize("bad", ["7H 8H", "7H 7H 8H", "7H 8H AS"])
def test_bad_discards_are_refused(bad):
    hand = new_hand()
    bid_and_pass(hand, parse_bid("10H"))
    with pytest.raises(ValueError):
        hand.apply(parse_cards(bad))


def test_bidder_leads_and_trick_winner_leads_next():
    hand = new_hand()
    hand.apply(PASS)                    # P0
    hand.apply(parse_bid("6S"))         # P1
    hand.apply(PASS)                    # P2
    assert hand.phase == BIDDING
    hand.apply(PASS)                    # P3: three passes, auction over
    assert hand.declarer == 1 and hand.phase == KITTY
    hand.apply(parse_cards("5S 6S 7S"))
    assert hand.current_player == 1     # the bidder leads
    hand.apply(parse_cards("AS")[0])
    assert hand.current_player == 2
    for _ in range(3):
        hand.apply(hand.legal_actions()[0])
    # P0 had to follow spades with the joker (it's a trump), so P0 wins and leads next.
    assert hand.tricks[0].winner == 0 and hand.current_player == 0


def test_illegal_card_is_refused():
    hand = new_hand()
    bid_and_pass(hand, parse_bid("10H"))
    hand.apply(parse_cards("KH QH 10H"))
    hand.apply(parse_cards("7H")[0])    # P0 leads a trump
    with pytest.raises(ValueError):
        hand.apply(parse_cards("AH")[0])  # P1 doesn't hold it
    # P1 has no hearts, so any spade is fine
    hand.apply(parse_cards("AS")[0])


def test_full_hand_10_hearts_made():
    hand = new_hand()
    bid_and_pass(hand, parse_bid("10H"))
    hand.apply(parse_cards("4H 5H 6H"))
    while hand.phase != DONE:
        hand.apply(hand.legal_actions()[0])
    assert hand.tricks_won[0] == 10
    assert hand.score_changes == (500, 0)


def test_misere_partner_sits_out_and_play_stops_when_bidder_wins_a_trick():
    hand = new_hand()
    bid_and_pass(hand, MISERE_BID)
    hand.apply(parse_cards("4H 5H 6H"))
    order = []
    # P0 leads 7H; P1 and P3 can't follow, so P0 wins the first trick.
    hand.apply(parse_cards("7H")[0]); order.append(0)
    order.append(hand.current_player); hand.apply(hand.legal_actions()[0])
    order.append(hand.current_player); hand.apply(hand.legal_actions()[0])
    assert order == [0, 1, 3]  # P2 (the partner) is skipped
    assert len(hand.tricks) == 1 and len(hand.tricks[0].plays) == 3
    assert hand.phase == DONE  # the bidder took a trick: misère lost
    assert hand.score_changes == (-250, 0)
    assert len(hand.hands[2]) == 10


def test_open_misere_hand_is_shown_after_the_first_trick():
    # Give P0 a low hand so open misère can be played for a while.
    p0 = parse_cards("5S 6S 7S 5C 6C 7C 5D 6D 7D 4D")
    p1 = parse_cards("AS KS QS JS 10S 9S 8S AC KC QC")
    p2 = parse_cards("JC 10C 9C 8C AD KD QD JD 10D 9D")
    p3 = parse_cards("8D AH KH QH JH 10H 9H 8H 7H 6H")
    kitty = [c for c in make_deck() if c not in set(p0 + p1 + p2 + p3)]
    assert len(kitty) == 3  # 5H 4H JK
    hand = Hand(dealer=3, hands=[p0, p1, p2, p3], kitty=kitty)
    bid_and_pass(hand, OPEN_MISERE_BID)
    hand.apply([JOKER, *parse_cards("5H 4H")])
    assert hand.exposed_cards is None
    hand.apply(parse_cards("5S")[0])    # P0
    hand.apply(parse_cards("AS")[0])    # P1 wins
    hand.apply(parse_cards("6H")[0])    # P3 (void in spades)
    assert hand.tricks[0].winner == 1
    assert hand.exposed_cards == hand.hands[0]


def test_misere_joker_wins_and_sinks_the_bidder():
    # P0 bids misère but keeps the joker: once void in the suit led, playing it wins.
    p0 = [JOKER] + parse_cards("5S 5C 6C 7C 8C 9C 10C JC QC")
    p1 = parse_cards("AS KS QS JS 10S 9S 8S 7S 6S KC")
    p2 = parse_cards("AH KH QH JH 10H 9H 8H 7H 6H 5H")
    p3 = parse_cards("AD KD QD JD 10D 9D 8D 7D 6D 5D")
    kitty = parse_cards("4H 4D AC")
    hand = Hand(dealer=3, hands=[p0, p1, p2, p3], kitty=kitty)
    bid_and_pass(hand, MISERE_BID)
    hand.apply(parse_cards("4H 4D AC"))
    hand.apply(parse_cards("5S")[0])    # P0 leads, P1 overtakes, P3 discards (P2 sits out)
    hand.apply(parse_cards("AS")[0])
    hand.apply(parse_cards("AD")[0])
    assert hand.tricks[0].winner == 1
    hand.apply(parse_cards("KS")[0])    # P1 leads spades again
    hand.apply(parse_cards("KD")[0])    # P3
    assert hand.current_player == 0     # P0 is now void in spades
    assert CardPlay(JOKER) in hand.legal_actions()
    hand.apply(JOKER)
    assert hand.tricks[-1].winner == 0 and hand.phase == DONE
    assert hand.score_changes == (-250, 0)


def test_joker_leader_can_name_a_suit_they_have_already_shown_out_of():
    p0 = [JOKER] + parse_cards("AC 10C 9C 8C 9S 8S 7S 6S 5S")   # no hearts
    p1 = parse_cards("AH KH QH JH 10H 9H 8H 7H 5C 6C")
    p2 = parse_cards("AS KS QS JS 10S KC QC JC 7C 6H")
    p3 = parse_cards("AD KD QD JD 10D 9D 8D 7D 6D 5D")
    hand = Hand(dealer=0, hands=[p0, p1, p2, p3], kitty=parse_cards("4D 5H 4H"))
    hand.apply(parse_bid("6NT"))                          # P1 bids, the rest pass
    for _ in range(3):
        hand.apply(PASS)
    hand.apply(parse_cards("4D 5H 4H"))
    for card in ["AH", "6H", "5D", "5S"]:                 # P0 can't follow hearts
        hand.apply(parse_cards(card)[0])
    for card in ["5C", "KC", "6D", "AC"]:                 # P0 wins with the ace of clubs
        hand.apply(parse_cards(card)[0])
    assert hand.current_player == 0
    assert {p.called_suit for p in hand.legal_actions() if p.card == JOKER} == {"S", "C", "D", "H"}
    hand.apply(CardPlay(JOKER, called_suit="H"))          # names hearts anyway
    assert {p.card for p in hand.legal_actions()} == set(parse_cards("KH QH JH 10H 9H 8H 7H"))


def test_dealer_moves_left_every_hand_including_redeals():
    players = [RandomPlayer(random.Random(i)) for i in range(4)]
    game = Game(players, rng=random.Random(3), first_dealer=2)
    dealers = [game.play_hand().dealer for _ in range(6)]
    assert dealers == [2, 3, 0, 1, 2, 3]


def test_a_random_game_finishes_with_a_winner():
    players = [RandomPlayer(random.Random(i)) for i in range(4)]
    game = Game(players, rng=random.Random(11))
    winner = game.play()
    assert winner in (0, 1)
    assert max(game.scores) >= 500 or min(game.scores) <= -500
    with pytest.raises(ValueError):
        game.play_hand()
