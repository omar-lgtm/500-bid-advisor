"""Play lots of random hands and games, checking that nothing breaks.

Run it with:  py -m five_hundred.simulate --hands 1000 --games 100 --seed 1

After every hand, check_hand() replays the hand from the dealt cards and
checks the bookkeeping: every card is in exactly one place, every play was
legal when it was made, every trick went to the right player, and the score
matches the bid. If anything is off it raises AssertionError with details.
"""

import argparse
import random
from collections import Counter

from .bidding import OPEN_MISERE, PASS
from .cards import make_deck, suit_of
from .game import DONE, Game, Hand, partner_of
from .play import led_suit, legal_plays, trick_winner
from .players import RandomPlayer
from .scoring import DEFENDER_CAP, LOSE_SCORE, POINTS_PER_DEFENDING_TRICK, WIN_SCORE, team_of


def random_players(rng: random.Random) -> list[RandomPlayer]:
    return [RandomPlayer(random.Random(rng.random())) for _ in range(4)]


def play_random_hand(dealer: int, rng: random.Random, players=None) -> Hand:
    players = players or random_players(rng)
    hand = Hand.deal(dealer, rng)
    while hand.phase != DONE:
        hand.apply(players[hand.current_player].choose_action(hand, hand.legal_actions()))
    return hand


def check_hand(hand: Hand) -> None:
    assert hand.phase == DONE
    deck = set(make_deck())
    dealt = [c for h in hand.dealt_hands for c in h]
    assert len(dealt) == 40 and set(dealt) | set(hand.kitty) == deck

    # Bidding: every call beat the one before, and passed players stayed out.
    passed, high = set(), None
    for player, call in hand.auction.history:
        assert player not in passed, f"player {player} bid after passing"
        if call == PASS:
            passed.add(player)
        else:
            assert high is None or call.rank > high.rank, f"{call} does not beat {high}"
            high = call

    if hand.is_redeal:
        assert len(passed) == 4 and not hand.tricks and hand.score_changes == (0, 0)
        assert hand.hands == hand.dealt_hands
        return

    contract, declarer = hand.contract, hand.declarer
    assert contract == high and len(hand.discards) == 3
    assert set(hand.discards) <= set(hand.dealt_hands[declarer]) | set(hand.kitty)

    # Replay the tricks from the starting hands, checking every play.
    holding = [set(h) for h in hand.dealt_hands]
    holding[declarer] = (holding[declarer] | set(hand.kitty)) - set(hand.discards)
    assert all(len(h) == 10 for h in holding)
    voids = [set() for _ in range(4)]
    misere = contract.is_misere
    sitting_out = partner_of(declarer) if misere else None
    leader = declarer
    won = [0, 0, 0, 0]
    for i, trick in enumerate(hand.tricks):
        assert trick.leader == leader
        assert len(trick.plays) == (3 if misere else 4)
        assert sitting_out not in trick.players
        assert len(set(trick.players)) == len(trick.players)
        for j, (player, play) in enumerate(zip(trick.players, trick.plays)):
            legal = legal_plays(sorted(holding[player], key=str), trick.plays[:j], hand.trump, voids[player])
            assert play in legal, f"trick {i}: P{player} played {play}, legal were {legal}"
            if j > 0:
                suit = led_suit(trick.plays[0], hand.trump)
                if suit_of(play.card, hand.trump) != suit:
                    assert not any(suit_of(c, hand.trump) == suit for c in holding[player])
                    voids[player].add(suit)
            holding[player].remove(play.card)
        winner = trick.players[trick_winner(trick.plays, hand.trump)]
        assert trick.winner == winner
        won[winner] += 1
        leader = winner
    assert won == hand.tricks_won
    assert holding == [set(h) for h in hand.hands]

    # How the hand ended.
    if misere:
        bidder_won = won[declarer]
        assert bidder_won in (0, 1)
        if bidder_won:
            assert hand.tricks[-1].winner == declarer, "misère must stop when the bidder wins a trick"
        else:
            assert len(hand.tricks) == 10
        assert len(hand.hands[sitting_out]) == 10
    else:
        assert len(hand.tricks) == 10 and sum(won) == 10
        assert all(not h for h in hand.hands)
    if contract.kind == OPEN_MISERE:
        assert hand.exposed_cards == hand.hands[declarer]

    # Every card is in exactly one place.
    played = [p.card for t in hand.tricks for p in t.plays]
    left = [c for h in hand.hands for c in h]
    everything = played + left + hand.discards
    assert len(everything) == 43 and set(everything) == deck

    # Score.
    d_team = team_of(declarer)
    team_won = [won[0] + won[2], won[1] + won[3]]
    if misere:
        made = won[declarer] == 0
        expected_defence = 0
    else:
        made = team_won[d_team] >= contract.tricks
        expected_defence = POINTS_PER_DEFENDING_TRICK * team_won[1 - d_team]
    assert hand.score_changes[d_team] == (contract.value if made else -contract.value)
    assert hand.score_changes[1 - d_team] == expected_defence


def simulate_hands(n: int, seed: int = 0) -> Counter:
    """Play n random hands, check each one, and return counts of what happened."""
    rng = random.Random(seed)
    players = random_players(rng)
    stats = Counter()
    for i in range(n):
        hand = play_random_hand(dealer=i % 4, rng=rng, players=players)
        check_hand(hand)
        stats["hands"] += 1
        if hand.is_redeal:
            stats["redeals"] += 1
            continue
        c = hand.contract
        kind = c.kind if c.is_misere else ("no trumps" if c.trump is None else "trump suit")
        stats[kind] += 1
        d_team = team_of(hand.declarer)
        if hand.score_changes[d_team] > 0:
            stats["bids made"] += 1
    return stats


def check_game(game: Game) -> None:
    for hand in game.hands:
        check_hand(hand)
    assert game.winner in (0, 1)
    last = game.hands[-1]
    d_team = team_of(last.declarer)
    s = game.scores
    assert (s[d_team] >= WIN_SCORE and game.winner == d_team) or \
           (s[d_team] <= LOSE_SCORE and game.winner == 1 - d_team)
    # Replay the score and the cap: no defending team ever reached 500.
    scores = [0, 0]
    for hand in game.hands:
        if hand.is_redeal:
            continue
        d = team_of(hand.declarer)
        for team in (0, 1):
            scores[team] += hand.score_changes[team]
        if scores[1 - d] >= WIN_SCORE:
            scores[1 - d] = DEFENDER_CAP
        assert scores[1 - d] < WIN_SCORE
    assert tuple(scores) == s


def simulate_games(n: int, seed: int = 0) -> Counter:
    rng = random.Random(seed)
    stats = Counter()
    for i in range(n):
        game = Game(random_players(rng), rng=random.Random(rng.random()), first_dealer=i % 4)
        game.play()
        check_game(game)
        stats["games"] += 1
        stats[f"team {game.winner} won"] += 1
        stats["hands"] += len(game.hands)
        if max(game.scores) < WIN_SCORE:
            stats["ended at -500"] += 1
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stress-test the 500 rules with random players.")
    parser.add_argument("--hands", type=int, default=1000)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    print(f"{args.hands} random hands, all checked:")
    for key, value in sorted(simulate_hands(args.hands, args.seed).items()):
        print(f"  {key:12} {value}")
    print(f"{args.games} random games to 500 / -500, all checked:")
    for key, value in sorted(simulate_games(args.games, args.seed).items()):
        print(f"  {key:14} {value}")


if __name__ == "__main__":
    main()
