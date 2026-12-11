"""Rule 1 and 2: the deck, the deal, and the order of cards."""

import random

from five_hundred.cards import (CLUBS, DIAMONDS, HEARTS, JOKER, SPADES, deal, make_deck,
                                parse_card, parse_cards, power, sort_cards, suit_of)

import pytest


def test_deck_has_43_different_cards():
    deck = make_deck()
    assert len(deck) == 43
    assert len(set(deck)) == 43


def test_deck_is_5_to_ace_plus_red_fours_plus_joker():
    deck = set(make_deck())
    for suit in "SCDH":
        for rank in ["5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]:
            assert parse_card(rank + suit) in deck
    assert parse_card("4H") in deck and parse_card("4D") in deck
    assert JOKER in deck
    assert not any(c.rank < 4 for c in deck)


@pytest.mark.parametrize("text", ["4S", "4C", "3H", "2D", "1S", "XS", "10X"])
def test_cards_not_in_the_deck_are_rejected(text):
    with pytest.raises(ValueError):
        parse_card(text)


def test_card_text_round_trip():
    for card in make_deck():
        assert parse_card(str(card)) == card


def test_deal_gives_four_hands_of_10_and_kitty_of_3():
    hands, kitty = deal(random.Random(5))
    assert [len(h) for h in hands] == [10, 10, 10, 10]
    assert len(kitty) == 3
    everything = [c for h in hands for c in h] + kitty
    assert sorted(everything, key=str) == sorted(make_deck(), key=str)


def test_trump_order_hearts():
    # joker, right bower (JH), left bower (JD), then A K Q 10 ... 4
    expected = parse_cards("JK JH JD AH KH QH 10H 9H 8H 7H 6H 5H 4H")
    trumps = [c for c in make_deck() if suit_of(c, HEARTS) == HEARTS]
    assert sorted(trumps, key=lambda c: -power(c, HEARTS)) == expected


def test_trump_order_spades_uses_jack_of_clubs_as_left_bower():
    expected = parse_cards("JK JS JC AS KS QS 10S 9S 8S 7S 6S 5S")
    trumps = [c for c in make_deck() if suit_of(c, SPADES) == SPADES]
    assert sorted(trumps, key=lambda c: -power(c, SPADES)) == expected


def test_left_bower_leaves_its_own_suit():
    # With hearts trumps, diamonds has no jack: JD is a heart.
    diamonds = [c for c in make_deck() if suit_of(c, HEARTS) == DIAMONDS]
    assert parse_card("JD") not in diamonds
    assert len(diamonds) == 10  # 4 5 6 7 8 9 10 Q K A


def test_jacks_are_ordinary_outside_trumps():
    # Clubs trumps: the red jacks are just jacks, between 10 and Q.
    assert suit_of(parse_card("JH"), CLUBS) == HEARTS
    assert power(parse_card("10H"), CLUBS) < power(parse_card("JH"), CLUBS) < power(parse_card("QH"), CLUBS)


def test_no_trumps_has_no_bowers_and_a_suitless_joker():
    assert suit_of(parse_card("JH"), None) == HEARTS
    assert power(parse_card("JH"), None) < power(parse_card("QH"), None)
    assert suit_of(JOKER, None) is None


def test_sort_cards_puts_bowers_with_trumps():
    hand = parse_cards("JD 5H AS JK 9C")
    assert sort_cards(hand, HEARTS) == parse_cards("AS 9C 5H JD JK")
