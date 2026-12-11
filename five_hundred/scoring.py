"""Scoring one hand, adding it to the game score, and deciding when the game ends.

In plain words:
* The bidding team wins the bid's Avondale points if they make it, and loses
  them if they don't.
* The defenders get 10 points for every trick they take (nothing in misère).
* Must bid to win: you can only reach 500 by making a bid. If defending
  tricks would take a team to 500 or more, their score stops at 490.
* The game ends when the bidding team reaches 500 (they win) or falls to
  -500 (they lose).

Teams: players 0 and 2 are team 0, players 1 and 3 are team 1.
"""

from .bidding import Bid

WIN_SCORE = 500
LOSE_SCORE = -500
DEFENDER_CAP = 490
POINTS_PER_DEFENDING_TRICK = 10


def team_of(player: int) -> int:
    return player % 2


def bid_made(contract: Bid, declarer_tricks: int) -> bool:
    """declarer_tricks: tricks taken by the bidding team (by the bidder alone in misère)."""
    if contract.is_misere:
        return declarer_tricks == 0
    return declarer_tricks >= contract.tricks


def score_hand(contract: Bid, declarer_team: int, team_tricks: list[int]) -> tuple[int, int]:
    """Points each team gets from one hand: (team 0, team 1). Before the 490 cap."""
    changes = [0, 0]
    defenders = 1 - declarer_team
    made = bid_made(contract, team_tricks[declarer_team])
    changes[declarer_team] = contract.value if made else -contract.value
    if not contract.is_misere:
        changes[defenders] = POINTS_PER_DEFENDING_TRICK * team_tricks[defenders]
    return changes[0], changes[1]


def add_scores(scores, changes, declarer_team: int) -> tuple[int, int]:
    """New game score, applying the must-bid-to-win cap to the defenders."""
    new = [scores[0] + changes[0], scores[1] + changes[1]]
    defenders = 1 - declarer_team
    if new[defenders] >= WIN_SCORE:
        new[defenders] = DEFENDER_CAP
    return new[0], new[1]


def game_winner(scores, declarer_team: int) -> int | None:
    """The winning team after a hand, or None if the game goes on."""
    if scores[declarer_team] >= WIN_SCORE:
        return declarer_team
    if scores[declarer_team] <= LOSE_SCORE:
        return 1 - declarer_team
    return None
