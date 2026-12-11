"""Rule 3: bids, their points, their order, and the auction."""

import pytest

from five_hundred.bidding import (ALL_BIDS, MISERE_BID, OPEN_MISERE_BID, PASS, Auction,
                                  parse_bid, trick_bid)

AVONDALE = {  # tricks: spades, clubs, diamonds, hearts, no trumps
    6: [40, 60, 80, 100, 120],
    7: [140, 160, 180, 200, 220],
    8: [240, 260, 280, 300, 320],
    9: [340, 360, 380, 400, 420],
    10: [440, 460, 480, 500, 520],
}


def test_avondale_table():
    for tricks, values in AVONDALE.items():
        for suit, value in zip(["S", "C", "D", "H", "NT"], values):
            assert trick_bid(tricks, suit).value == value


def test_misere_values():
    assert MISERE_BID.value == 250
    assert OPEN_MISERE_BID.value == 500


def test_there_are_27_bids_and_they_climb():
    assert len(ALL_BIDS) == 27  # 25 trick bids + misère + open misère
    trick_bids = [b for b in ALL_BIDS if not b.is_misere]
    assert [b.value for b in trick_bids] == sorted(b.value for b in trick_bids)


def test_misere_beats_7nt_but_8_spades_beats_misere():
    assert MISERE_BID.rank > parse_bid("7NT").rank
    assert parse_bid("8S").rank > MISERE_BID.rank


def test_open_misere_beats_10_diamonds_but_not_10_hearts():
    assert OPEN_MISERE_BID.rank > parse_bid("10D").rank
    assert parse_bid("10H").rank > OPEN_MISERE_BID.rank


def test_parse_bid():
    assert parse_bid("7h") == trick_bid(7, "H")
    assert parse_bid("10NT") == trick_bid(10, "NT")
    assert parse_bid("misere") == MISERE_BID
    assert parse_bid("open misere") == OPEN_MISERE_BID
    assert parse_bid("pass") == PASS
    for bad in ["5S", "11H", "7X", ""]:
        with pytest.raises(ValueError):
            parse_bid(bad)


def test_trumps_of_each_bid():
    assert parse_bid("7H").trump == "H"
    assert parse_bid("7NT").trump is None
    assert MISERE_BID.trump is None and OPEN_MISERE_BID.trump is None


def test_misere_can_be_the_first_bid():
    auction = Auction(first_bidder=1)
    auction.call(MISERE_BID)
    assert auction.high_bid == MISERE_BID
    open_auction = Auction(first_bidder=1)
    open_auction.call(OPEN_MISERE_BID)
    assert open_auction.high_bid == OPEN_MISERE_BID


def test_bidding_goes_clockwise_from_left_of_dealer():
    auction = Auction(first_bidder=1)
    order = []
    for call in [parse_bid("6S"), parse_bid("6C"), parse_bid("6D"), parse_bid("6H")]:
        order.append(auction.current_player)
        auction.call(call)
    assert order == [1, 2, 3, 0]
    assert auction.current_player == 1


def test_each_bid_must_beat_the_last():
    auction = Auction(first_bidder=0)
    auction.call(parse_bid("7H"))
    for too_low in ["7H", "7D", "6NT"]:
        with pytest.raises(ValueError):
            auction.call(parse_bid(too_low))
    auction.call(parse_bid("7NT"))
    assert auction.high_bid == parse_bid("7NT") and auction.high_bidder == 1


def test_a_player_who_passes_is_out():
    auction = Auction(first_bidder=0)
    auction.call(parse_bid("6S"))  # P0
    auction.call(PASS)             # P1 out
    auction.call(parse_bid("6C"))  # P2
    auction.call(parse_bid("6D"))  # P3
    assert auction.current_player == 0  # P1 is skipped from now on
    auction.call(parse_bid("6H"))  # P0
    assert auction.current_player == 2


def test_auction_ends_when_three_have_passed_after_a_bid():
    auction = Auction(first_bidder=1)
    auction.call(parse_bid("6S"))
    auction.call(PASS)
    auction.call(PASS)
    assert not auction.is_over
    auction.call(PASS)
    assert auction.is_over and not auction.all_passed
    assert auction.high_bidder == 1
    assert auction.legal_calls() == []


def test_last_player_can_still_bid_after_three_passes():
    auction = Auction(first_bidder=1)
    for _ in range(3):
        auction.call(PASS)
    assert not auction.is_over and auction.current_player == 0
    auction.call(MISERE_BID)
    assert auction.is_over and auction.high_bidder == 0


def test_everyone_passing_means_redeal():
    auction = Auction(first_bidder=1)
    for _ in range(4):
        auction.call(PASS)
    assert auction.is_over and auction.all_passed and auction.high_bid is None
