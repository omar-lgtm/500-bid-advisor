"""Hand records: save/load, replay, and catching illegal plays from one seat."""

import json
import random

import pytest

from five_hundred.bidding import MISERE, OPEN_MISERE, PASS
from five_hundred.cards import JOKER, parse_cards
from five_hundred.game import DONE, Hand
from five_hundred.hand_record import (BAD_TRICK, CARD_NOT_HELD, ILLEGAL_PLAY, JOKER_CALL,
                                      OUT_OF_TURN, PLAY_AFTER_END, REVOKE, HandRecord)
from five_hundred.play import CardPlay
from five_hundred.players import RandomPlayer
from five_hundred.strategy import RuleBasedPlayer


def play_out(seed, players=None, dealer=0):
    rng = random.Random(seed)
    players = players or [RuleBasedPlayer() for _ in range(4)]
    hand = Hand.deal(dealer, rng)
    while hand.phase != DONE:
        hand.apply(players[hand.current_player].choose_action(hand, hand.legal_actions()))
    return hand


def first_contract_hand(start_seed=0):
    seed = start_seed
    while True:
        hand = play_out(seed)
        if hand.contract is not None:
            return hand
        seed += 1


def kinds(replay):
    return [p.kind for p in replay.problems]


def defender_record(tricks, bid="7S", my_cards="QH 9D 5S 6S 7S 8S 9C 10C JC QC", **extra):
    """Dealer 0, player 1 wins the bidding with `bid`, you are player 0 (a defender)."""
    return HandRecord(me=0, dealer=0, my_cards=parse_cards(my_cards),
                      auction=[(1, bid), (2, "PASS"), (3, "PASS"), (0, "PASS")],
                      tricks=tricks, **extra)


# ---- save, load, replay ----------------------------------------------------------------

def test_save_and_load_round_trip(tmp_path):
    hand = first_contract_hand()
    for me in range(4):
        record = HandRecord.from_hand(hand, me)
        path = tmp_path / f"hand_{me}.json"
        record.save(path)
        loaded = HandRecord.load(path)
        assert loaded == record
        assert loaded.contract == hand.contract and loaded.declarer == hand.declarer
        assert loaded.replay().tricks == record.replay().tricks


def test_json_is_plain_text_a_person_can_read():
    hand = first_contract_hand()
    data = json.loads(HandRecord.from_hand(hand, hand.declarer).to_json())
    assert data["contract"] == str(hand.contract)
    assert data["declarer"] == hand.declarer
    assert len(data["my_cards"]) == 10 and all(isinstance(c, str) for c in data["my_cards"])
    assert len(data["kitty"]) == 3 and len(data["discards"]) == 3
    assert data["tricks"][0][0] == [hand.declarer, str(hand.tricks[0].plays[0])]


def test_replay_of_a_legal_hand_matches_the_game():
    hand = first_contract_hand()
    for me in range(4):
        replay = HandRecord.from_hand(hand, me).replay()
        assert replay.ok, replay.problems
        assert replay.finished
        assert replay.tricks_won == hand.tricks_won
        assert replay.score_changes == hand.score_changes
        assert [t[3] for t in replay.tricks] == [t.winner for t in hand.tricks]


def test_replay_gives_your_view_before_each_card():
    hand = first_contract_hand()
    me = hand.declarer
    replay = HandRecord.from_hand(hand, me).replay()
    first = replay.steps[0]
    assert first.player == me and first.trick == 1
    assert sorted(map(str, first.view.my_cards)) == sorted(
        str(c) for c in hand.dealt_hands[me] + hand.kitty if c not in hand.discards)
    assert first.play in first.legal
    # Another player's cards are hidden, so there's no list of their legal plays.
    assert all(s.legal is None for s in replay.steps if s.player != me
               and not (hand.contract.kind == OPEN_MISERE and s.player == hand.declarer))


def test_many_random_hands_replay_cleanly_from_every_seat():
    """Random bidding reaches misère and open misère too; none of these hands may be flagged."""
    seen = set()
    rng = random.Random(7)
    for seed in range(400):
        players = [RandomPlayer(rng, pass_chance=0.5, bid_window=30) for _ in range(4)]
        hand = play_out(seed, players, dealer=seed % 4)
        if hand.contract is None:
            continue
        seen.add(hand.contract.kind)
        for me in range(4):
            record = HandRecord.from_json(HandRecord.from_hand(hand, me).to_json())
            replay = record.replay()
            assert replay.ok, (seed, me, replay.problems)
            assert replay.score_changes == hand.score_changes
    assert {MISERE, OPEN_MISERE} <= seen


def test_a_hand_still_being_played_replays_without_finishing():
    rng = random.Random(3)
    players = [RuleBasedPlayer() for _ in range(4)]
    hand = Hand.deal(0, rng)
    while hand.phase != DONE and not (len(hand.tricks) == 4 and hand.trick and len(hand.trick.plays) == 2):
        hand.apply(players[hand.current_player].choose_action(hand, hand.legal_actions()))
    replay = HandRecord.from_hand(hand, 0).replay()
    assert replay.ok and not replay.finished and replay.score_changes is None


def test_all_passed_has_nothing_to_play():
    record = HandRecord(me=2, dealer=0, my_cards=parse_cards("5S 6S 7S 8S 9S 5C 6C 7C 8C 9C"),
                        auction=[(1, PASS), (2, PASS), (3, PASS), (0, PASS)])
    assert record.contract is None
    assert record.replay().score_changes == (0, 0)


# ---- the record must make sense --------------------------------------------------------

def test_bad_records_are_refused():
    cards = "5S 6S 7S 8S 9S 5C 6C 7C 8C 9C"
    with pytest.raises(ValueError, match="turn to bid"):
        HandRecord(me=0, dealer=0, my_cards=parse_cards(cards), auction=[(2, "7S")])
    with pytest.raises(ValueError):  # 6S doesn't beat 7S
        HandRecord(me=0, dealer=0, my_cards=parse_cards(cards), auction=[(1, "7S"), (2, "6S")])
    with pytest.raises(ValueError, match="10 cards"):
        HandRecord(me=0, dealer=0, my_cards=parse_cards("5S 6S"),
                   auction=[(1, "7S"), (2, PASS), (3, PASS), (0, PASS)])
    with pytest.raises(ValueError, match="only known if you were the bidder"):
        defender_record([], kitty=parse_cards("AS KS QS"))


def test_file_contract_must_match_the_bidding():
    data = defender_record([]).to_dict()
    data["contract"] = "8H"
    with pytest.raises(ValueError, match="contract"):
        HandRecord.from_dict(data)


# ---- your own plays: checked fully ----------------------------------------------------------

def test_your_own_revoke_is_illegal():
    # Spades trumps. Hearts led; you hold QH but play 5S.
    record = defender_record([[(1, "AH"), (2, "6H"), (3, "KH"), (0, "5S")]])
    problems = record.replay().problems
    assert [p.kind for p in problems] == [ILLEGAL_PLAY]
    assert problems[0].trick == 1 and "QH" in problems[0].message


def test_you_cannot_play_a_card_you_dont_hold():
    record = defender_record([[(1, "AH"), (2, "6H"), (3, "KH"), (0, "JH")]])
    assert kinds(record.replay()) == [CARD_NOT_HELD]


def test_other_player_cannot_play_a_card_you_hold_or_one_already_played():
    record = defender_record([[(1, "AH"), (2, "QH"), (3, "KH"), (0, "8S")]])  # you hold QH
    assert CARD_NOT_HELD in kinds(record.replay())
    record = defender_record([[(1, "AH"), (2, "6H"), (3, "KH"), (0, "QH")],
                              [(1, "AH"), (2, "7H"), (3, "8H"), (0, "9D")]])
    problems = record.replay().problems
    assert problems[0].kind == CARD_NOT_HELD and "trick 1" in problems[0].message


def test_out_of_turn_play_is_flagged():
    record = defender_record([[(1, "AH"), (3, "6H"), (2, "KH"), (0, "QH")]])
    assert OUT_OF_TURN in kinds(record.replay())


def test_kitty_cards_are_yours_and_discards_are_gone():
    # Dealer 3, you (player 0) bid first and win 7S.
    common = dict(me=0, dealer=3, my_cards=parse_cards("5S 6S 7S 8S 9S 5C 6C 7C 8C 9C"),
                  auction=[(0, "7S"), (1, PASS), (2, PASS), (3, PASS)],
                  kitty=parse_cards("AS KS QS"), discards=parse_cards("5C 6C 7C"))
    good = HandRecord(**common, tricks=[[(0, "AS"), (1, "10S"), (2, "JS"), (3, "4H")]])
    replay = good.replay()
    assert replay.ok and replay.tricks[0][3] == 2  # right bower JS wins
    bad = HandRecord(**common, tricks=[[(0, "5C"), (1, "10C"), (2, "JC"), (3, "4H")]])
    assert kinds(bad.replay()) == [CARD_NOT_HELD]
    # And nobody else can play a card you threw away.
    bad = HandRecord(**common, tricks=[[(0, "8C"), (1, "6C"), (2, "JD"), (3, "4H")]])
    problems = bad.replay().problems
    assert [p.kind for p in problems] == [CARD_NOT_HELD] and "discarded" in problems[0].message


# ---- other players: revokes seen later ------------------------------------------------------

def test_revoke_by_another_player_is_flagged_once_they_play_the_suit():
    # Spades trumps. Player 2 throws 5C on a hearts lead (no hearts, apparently),
    # then plays 7H in trick 2.
    record = defender_record([
        [(1, "AH"), (2, "5C"), (3, "KH"), (0, "QH")],
        [(1, "6D"), (2, "7H"), (3, "10D"), (0, "9D")],
    ])
    replay = record.replay()
    assert kinds(replay) == [REVOKE]
    problem = replay.problems[0]
    assert problem.player == 2 and problem.trick == 1
    assert "player 2 didn't follow suit in trick 1" in problem.message
    assert "7H" in problem.message


def test_showing_out_is_not_a_revoke_on_its_own():
    record = defender_record([
        [(1, "AH"), (2, "5C"), (3, "KH"), (0, "QH")],
        [(1, "6D"), (2, "7D"), (3, "10D"), (0, "9D")],
    ])
    assert record.replay().ok


# ---- the left bower --------------------------------------------------------------------------

def test_left_bower_must_follow_trumps():
    # Hearts trumps: JD is a heart. 4H led and JD is your only heart.
    mine = "JD 5S 6S 7S 8S 9S 5C 6C 7C 8C"
    ok = defender_record([[(1, "4H"), (2, "5H"), (3, "6H"), (0, "JD")]], bid="7H", my_cards=mine)
    assert ok.replay().ok
    assert ok.replay().tricks[0][3] == 0  # the left bower wins
    bad = defender_record([[(1, "4H"), (2, "5H"), (3, "6H"), (0, "5S")]], bid="7H", my_cards=mine)
    assert kinds(bad.replay()) == [ILLEGAL_PLAY]


def test_left_bower_need_not_follow_its_printed_suit():
    mine = "JD 5S 6S 7S 8S 9S 5C 6C 7C 8C"
    record = defender_record([[(1, "AD"), (2, "5D"), (3, "6D"), (0, "5S")]], bid="7H", my_cards=mine)
    assert record.replay().ok


def test_other_player_playing_the_left_bower_after_showing_out_of_trumps_revoked():
    # Hearts trumps. Player 2 throws a spade on a trump lead, then plays JD (a trump) later.
    record = defender_record([
        [(1, "4H"), (2, "10S"), (3, "6H"), (0, "7H")],
        [(0, "QC"), (1, "AC"), (2, "JD"), (3, "KC")],  # you won trick 1 with 7H
    ], bid="7H", my_cards="7H QC 5S 6S 7S 8S 9S 5C 6C 7C")
    assert [(p.kind, p.player, p.trick) for p in record.replay().problems] == [(REVOKE, 2, 1)]


def test_left_bower_on_its_printed_suit_lead_shows_out():
    # Hearts trumps. Player 2 plays JD (a trump) on a diamond lead, then a diamond later.
    record = defender_record([
        [(1, "AD"), (2, "JD"), (3, "6D"), (0, "7D")],
        [(2, "5D"), (3, "KC"), (0, "QC"), (1, "AC")],  # player 2 won trick 1 with JD
    ], bid="7H", my_cards="7D QC 5S 6S 7S 8S 9S 5C 6C 7C")
    assert [(p.kind, p.player, p.trick) for p in record.replay().problems] == [(REVOKE, 2, 1)]


# ---- the joker in no trumps and misère ---------------------------------------------------------

def test_joker_in_trumps_counts_as_a_trump():
    # Spades trumps. Player 2 throws a heart on a trump lead, then plays the joker later.
    record = defender_record([
        [(1, "KS"), (2, "5H"), (3, "10S"), (0, "5S")],
        [(1, "AD"), (2, "JK"), (3, "6D"), (0, "9D")],
    ])
    assert [(p.kind, p.player) for p in record.replay().problems] == [(REVOKE, 2)]


def test_joker_in_no_trumps_only_when_you_cant_follow():
    mine = "QH 9D 5S 6S 7S 8S 9C 10C JC QC"
    # Player 2 plays the joker on a heart lead, then plays a heart: revoke.
    record = defender_record([
        [(1, "AH"), (2, "JK"), (3, "KH"), (0, "QH")],
        [(2, "7H"), (3, "6H"), (0, "9D"), (1, "AD")],  # player 2 won trick 1 with the joker
    ], bid="7NT", my_cards=mine)
    replay = record.replay()
    assert replay.tricks[0][3] == 2  # the joker still wins
    assert [(p.kind, p.player, p.trick) for p in replay.problems] == [(REVOKE, 2, 1)]


def test_you_cannot_play_the_joker_when_you_can_follow_in_no_trumps():
    mine = "QH 9D 5S 6S 7S 8S 9C 10C JC"
    record = HandRecord(me=0, dealer=0, my_cards=parse_cards(mine) + [JOKER],
                        auction=[(1, "7NT"), (2, PASS), (3, PASS), (0, PASS)],
                        tricks=[[(1, "AH"), (2, "5H"), (3, "KH"), (0, "JK")]])
    assert kinds(record.replay()) == [ILLEGAL_PLAY]


def test_joker_lead_in_no_trumps_names_the_suit_to_follow():
    mine = "QH 9D 5S 6S 7S 8S 9C 10C JC QC"
    good = defender_record([[(1, "JK(H)"), (2, "5H"), (3, "KH"), (0, "QH")]], bid="7NT", my_cards=mine)
    assert good.replay().ok
    # Hearts were called: you hold QH, so a spade is illegal.
    bad = defender_record([[(1, "JK(H)"), (2, "5H"), (3, "KH"), (0, "5S")]], bid="7NT", my_cards=mine)
    assert kinds(bad.replay()) == [ILLEGAL_PLAY]
    # Leading the joker without naming a suit isn't allowed.
    bad = defender_record([[(1, "JK"), (2, "5H"), (3, "KH"), (0, "QH")]], bid="7NT", my_cards=mine)
    assert JOKER_CALL in kinds(bad.replay())
    # And other players following the called suit get remembered as shown out.
    record = defender_record([
        [(1, "JK(H)"), (2, "5C"), (3, "KH"), (0, "QH")],
        [(1, "AD"), (2, "6H"), (3, "6D"), (0, "9D")],
    ], bid="7NT", my_cards=mine)
    assert [(p.kind, p.player) for p in record.replay().problems] == [(REVOKE, 2)]


def test_your_joker_lead_must_name_a_suit():
    mine = parse_cards("QH 9D 5S 6S 7S 8S 9C 10C JC") + [JOKER]
    common = dict(me=0, dealer=3, my_cards=mine, auction=[(0, "7NT"), (1, PASS), (2, PASS), (3, PASS)],
                  kitty=parse_cards("AS KS QS"), discards=parse_cards("5S 6S 7S"))
    assert HandRecord(**common, tricks=[[(0, CardPlay(JOKER, "C")), (1, "5C"), (2, "6C"), (3, "7C")]]).replay().ok
    assert kinds(HandRecord(**common, tricks=[[(0, "JK"), (1, "5C"), (2, "6C"), (3, "7C")]]).replay()) \
        == [ILLEGAL_PLAY]


def test_a_named_suit_on_a_normal_card_is_flagged():
    record = defender_record([[(1, "AH(C)"), (2, "5H"), (3, "KH"), (0, "QH")]])
    assert kinds(record.replay()) == [JOKER_CALL]


# ---- misère -------------------------------------------------------------------------------

MISERE_CARDS = "7S 9C 4H 5H 6H 7H 4D 5D 6D 7D"


def misere_record(tricks, me=0, **extra):
    """Dealer 0, player 1 bids misère: player 3 sits out. Order from 1 is 1, 2, 0."""
    return HandRecord(me=me, dealer=0, my_cards=parse_cards(MISERE_CARDS),
                      auction=[(1, "MISERE"), (2, PASS), (3, PASS), (0, PASS)], tricks=tricks, **extra)


def test_misere_tricks_have_three_cards_and_partner_sits_out():
    replay = misere_record([[(1, "5S"), (2, "6S"), (0, "7S")]]).replay()
    assert replay.ok and replay.tricks[0][3] == 0 and not replay.finished
    bad = misere_record([[(1, "5S"), (2, "6S"), (3, "8S"), (0, "7S")]]).replay()
    assert kinds(bad)[0] == OUT_OF_TURN and "sits out" in bad.problems[0].message


def test_misere_stops_when_the_bidder_wins_a_trick():
    tricks = [[(1, "5S"), (2, "6S"), (0, "7S")],
              [(0, "9C"), (1, "10C"), (2, "5C")]]  # the bidder wins trick 2
    replay = misere_record(tricks).replay()
    assert replay.ok and replay.finished
    assert replay.score_changes == (0, -250)  # defenders get nothing in misère
    late = misere_record(tricks + [[(1, "8S"), (2, "9S"), (0, "4H")]]).replay()
    assert kinds(late) == [PLAY_AFTER_END]


def test_misere_has_no_trumps_so_the_joker_follows_no_trump_rules():
    # A diamond lead: the joker can only go on it when you're out of diamonds.
    mine = parse_cards("7S 9C 4H 5H 6H 7H 4D 5D 6D") + [JOKER]
    record = HandRecord(me=0, dealer=0, my_cards=mine,
                        auction=[(1, "MISERE"), (2, PASS), (3, PASS), (0, PASS)],
                        tricks=[[(1, "8D"), (2, "9D"), (0, "JK")]])
    assert kinds(record.replay()) == [ILLEGAL_PLAY]


# ---- open misère --------------------------------------------------------------------------

OPEN_CARDS = "7S 9C 4H 5H 7H 4D 6D 7D 8D KS"
EXPOSED = "5C 6C 8C 10C 5D 9D 6H 8H 9H"


def open_record(tricks, exposed=EXPOSED):
    return HandRecord(me=0, dealer=0, my_cards=parse_cards(OPEN_CARDS),
                      auction=[(1, "OPEN MISERE"), (2, PASS), (3, PASS), (0, PASS)],
                      tricks=tricks, exposed=parse_cards(exposed) if exposed else None)


def test_open_misere_face_up_hand_is_checked_like_your_own():
    trick1 = [(1, "5S"), (2, "6S"), (0, "7S")]
    good = open_record([trick1, [(0, "9C"), (1, "8C"), (2, "QC")]]).replay()
    assert good.ok
    assert good.steps[4].legal is not None  # the bidder's face-up cards are known from trick 2
    assert good.steps[5].view.exposed == parse_cards("5C 6C 10C 5D 9D 6H 8H 9H")
    bad = open_record([trick1, [(0, "9C"), (1, "9H"), (2, "QC")]]).replay()
    assert kinds(bad) == [ILLEGAL_PLAY]
    assert "player 1 played 9H in trick 2, but had to follow clubs" in bad.problems[0].message
    bad = open_record([trick1, [(0, "9C"), (1, "QC"), (2, "JC")]]).replay()
    assert kinds(bad) == [CARD_NOT_HELD]


def test_open_misere_other_players_cant_play_face_up_cards():
    trick1 = [(1, "5S"), (2, "6S"), (0, "7S")]
    bad = open_record([trick1, [(0, "9C"), (1, "8C"), (2, "10C")]]).replay()
    assert kinds(bad) == [CARD_NOT_HELD] and "face-up" in bad.problems[0].message


def test_open_misere_without_the_face_up_hand_falls_back_to_revoke_checks():
    # The bidder (player 1) leads 10D; player 2 wins with JD. In trick 2 the bidder
    # throws QS on a club lead, then plays a club in trick 3: a revoke.
    record = open_record([[(1, "10D"), (2, "JD"), (0, "4D")],
                          [(2, "AC"), (0, "9C"), (1, "QS")],
                          [(2, "KC"), (0, "KS"), (1, "5C")]], exposed=None)
    replay = record.replay()
    assert replay.steps[5].legal is None  # the bidder's cards weren't recorded
    assert [(p.kind, p.player, p.trick) for p in replay.problems] == [(REVOKE, 1, 2)]


def test_open_misere_hand_must_fit():
    with pytest.raises(ValueError, match="open misère"):
        defender_record([], exposed=parse_cards(EXPOSED))  # 7S isn't open misère
    with pytest.raises(ValueError, match="9 cards"):
        open_record([], exposed="5C 6C")


def test_a_short_trick_in_the_middle_is_flagged():
    record = defender_record([[(1, "AH"), (2, "6H"), (3, "KH")],
                              [(1, "AD"), (2, "7D"), (3, "6D"), (0, "9D")]])
    assert BAD_TRICK in kinds(record.replay())
