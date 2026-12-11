"""Rule 4 (play): follow suit, who wins a trick, and the joker in no trumps."""

from five_hundred.cards import JOKER, parse_card, parse_cards
from five_hundred.play import CardPlay, legal_plays, trick_winner


def plays(text):
    return [CardPlay(c) for c in parse_cards(text)]


def cards_of(legal):
    return {p.card for p in legal}


# ---- following suit -----------------------------------------------------------------

def test_must_follow_suit_when_you_can():
    hand = parse_cards("5S 9C AC KH")
    assert cards_of(legal_plays(hand, plays("10C"), "H")) == set(parse_cards("9C AC"))


def test_can_play_anything_when_void():
    hand = parse_cards("5S KH 6D")
    assert cards_of(legal_plays(hand, plays("10C"), "H")) == set(hand)


def test_left_bower_must_follow_trumps_not_its_own_suit():
    # Hearts trumps. JD is a heart.
    hand = parse_cards("JD 5S 9S")
    assert cards_of(legal_plays(hand, plays("4H"), "H")) == {parse_card("JD")}
    # A diamond is led and JD is the only "diamond" in hand: the player is void in diamonds.
    assert cards_of(legal_plays(hand, plays("AD"), "H")) == set(hand)


def test_joker_must_follow_when_trumps_are_led():
    hand = [JOKER] + parse_cards("5S 9C")
    assert cards_of(legal_plays(hand, plays("QS"), "S")) == {JOKER, parse_card("5S")}
    assert cards_of(legal_plays(hand, plays("QC"), "C")) == {JOKER, parse_card("9C")}


def test_joker_cannot_be_played_on_another_suit_when_you_can_follow():
    hand = [JOKER] + parse_cards("5S 9C")
    assert cards_of(legal_plays(hand, plays("KC"), "S")) == {parse_card("9C")}


def test_leader_can_lead_anything():
    hand = parse_cards("5S 9C JD")
    assert cards_of(legal_plays(hand, [], "H")) == set(hand)


# ---- winning tricks -------------------------------------------------------------------

def test_highest_card_of_led_suit_wins_without_trumps():
    assert trick_winner(plays("10C AD QC KH"), "S") == 2


def test_any_trump_beats_the_led_suit():
    assert trick_winner(plays("AC 5S KC QC"), "S") == 1


def test_highest_trump_wins():
    assert trick_winner(plays("AC 5S 9S KC"), "S") == 2


def test_bowers_beat_the_ace_of_trumps():
    assert trick_winner(plays("AH JD KH 5S"), "H") == 1       # left beats ace
    assert trick_winner(plays("AH JD JH 5S"), "H") == 2       # right beats left


def test_joker_beats_everything():
    trick = [CardPlay(parse_card("JH")), CardPlay(parse_card("JD")), CardPlay(JOKER), CardPlay(parse_card("AH"))]
    assert trick_winner(trick, "H") == 2


def test_off_suit_card_cannot_win():
    assert trick_winner(plays("5C AD AH AS"), None) == 0


# ---- the joker in no trumps and misère ----------------------------------------------

def test_no_trumps_joker_only_when_you_cannot_follow():
    hand = [JOKER] + parse_cards("5C KH")
    assert cards_of(legal_plays(hand, plays("AC"), None)) == {parse_card("5C")}
    assert cards_of(legal_plays(hand, plays("AS"), None)) == set(hand)


def test_no_trumps_joker_wins_when_played_off_suit():
    trick = [CardPlay(parse_card("AS")), CardPlay(parse_card("KS")), CardPlay(JOKER), CardPlay(parse_card("QS"))]
    assert trick_winner(trick, None) == 2


def test_leading_the_joker_in_no_trumps_names_a_suit():
    hand = [JOKER, parse_card("5C")]
    joker_leads = {p.called_suit for p in legal_plays(hand, [], None) if p.card == JOKER}
    assert joker_leads == {"S", "C", "D", "H"}


def test_joker_lead_cannot_name_a_suit_you_have_shown_out_of():
    hand = [JOKER, parse_card("5C")]
    joker_leads = {p.called_suit for p in legal_plays(hand, [], None, shown_void={"H", "S"}) if p.card == JOKER}
    assert joker_leads == {"C", "D"}


def test_others_follow_the_suit_named_for_the_joker():
    lead = CardPlay(JOKER, called_suit="D")
    hand = parse_cards("5D AS KC")
    assert cards_of(legal_plays(hand, [lead], None)) == {parse_card("5D")}
    assert trick_winner([lead, *plays("AD KD QD")], None) == 0


def test_leading_the_joker_with_trumps_needs_no_suit():
    joker_leads = [p for p in legal_plays([JOKER, parse_card("5C")], [], "S") if p.card == JOKER]
    assert joker_leads == [CardPlay(JOKER)]
    # and everyone must follow with trumps (including the left bower)
    assert cards_of(legal_plays(parse_cards("JC 5H"), [CardPlay(JOKER)], "S")) == {parse_card("JC")}
