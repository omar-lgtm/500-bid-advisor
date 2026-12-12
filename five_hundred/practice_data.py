"""Make the practice data the bid model will learn from.

Run it with:  py -m five_hundred.practice_data --deals 5000 --seed 1

In plain words: deal a hand, pick a bidder, and play the hand out five
times, with spades, clubs, diamonds, hearts and then no trumps as the
contract, using the rule-based players for all four seats. Each time, count
the tricks the bidder's side won. From that, a 7-hearts bid was made if
the bidder's side took 7 or more tricks with hearts as trumps. Then play
it twice more as misère and open misère: made if the bidder took no tricks.

Each row of the CSV is one hand plus one contract:
  deal, seat         which deal, and where the bidder sat (0-3)
  hand               the bidder's 10 cards, before the kitty (all the bidder knows when bidding)
  strain             S, C, D, H or NT, or MIS (misère) or OMIS (open misère)
  tricks_bid         6 to 10 (0 for misère: the bidder must take no tricks)
  points             Avondale points for that bid
  rule_estimate      tricks the rule-based player thinks the hand is worth, on its own
                     (empty for misère)
  tricks_won         tricks the bidder's side actually took (in misère: the bidder alone,
                     as partner sits out; play stops once the bidder wins a trick)
  made               1 if tricks_won >= tricks_bid, else 0 (misère: 1 if tricks_won == 0)

The players play the same way whatever the number bid, so one play-out per
suit gives the answer for all five levels: 5 suits x 5 levels = 25 rows, plus
the 2 misère rows = 27 rows a deal.
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from .bidding import BID_SUITS, MISERE_BID, OPEN_MISERE_BID, PASS, Bid, trick_bid
from .cards import deal, sort_cards
from .game import DONE, Hand
from .scoring import team_of
from .strategy import RuleBasedPlayer, estimate_tricks

FIELDS = ["deal", "seat", "hand", "strain", "tricks_bid", "points", "rule_estimate", "tricks_won", "made"]
DEFAULT_PATH = Path("data") / "practice_hands.csv"
MISERE_STRAINS = {"MIS": MISERE_BID, "OMIS": OPEN_MISERE_BID}


def play_out(hands, kitty, bidder: int, contract: str | Bid, players) -> Hand:
    """Play one deal with `bidder` holding `contract` (a strain such as "H" means 6 of it).

    Returns the finished Hand.
    """
    if isinstance(contract, str):
        contract = trick_bid(6, contract)
    hand = Hand(dealer=(bidder - 1) % 4, hands=hands, kitty=kitty)  # the bidder speaks first
    hand.apply(contract)
    for _ in range(3):
        hand.apply(PASS)
    while hand.phase != DONE:
        hand.apply(players[hand.current_player].choose_action(hand, hand.legal_actions()))
    return hand


def generate(n_deals: int, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    players = [RuleBasedPlayer() for _ in range(4)]
    rows = []
    for d in range(n_deals):
        hands, kitty = deal(rng)
        bidder = d % 4
        cards = hands[bidder]
        hand_text = " ".join(str(c) for c in sort_cards(cards))
        for strain in BID_SUITS:
            played = play_out(hands, kitty, bidder, strain, players)
            won = played.team_tricks()[team_of(bidder)]
            estimate = estimate_tricks(cards, strain)
            for level in range(6, 11):
                rows.append({
                    "deal": d, "seat": bidder, "hand": hand_text, "strain": strain,
                    "tricks_bid": level, "points": trick_bid(level, strain).value,
                    "rule_estimate": estimate, "tricks_won": won, "made": int(won >= level),
                })
        for strain, bid in MISERE_STRAINS.items():
            won = play_out(hands, kitty, bidder, bid, players).tricks_won[bidder]
            rows.append({
                "deal": d, "seat": bidder, "hand": hand_text, "strain": strain,
                "tricks_bid": 0, "points": bid.value, "rule_estimate": "",
                "tricks_won": won, "made": int(won == 0),
            })
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def summarise(rows: list[dict]) -> str:
    """Two sanity tables: how often each level is made, and tricks by the rule estimate."""
    lines = ["How often each bid level was made:"]
    by_level = defaultdict(list)
    for r in rows:
        by_level[r["strain"] if r["strain"] in MISERE_STRAINS else r["tricks_bid"]].append(r["made"])
    names = {"MIS": "misère", "OMIS": "open misère"}
    for level in sorted(by_level, key=lambda k: (isinstance(k, str), k)):
        made = by_level[level]
        label = names.get(level, f"{level} tricks")
        lines.append(f"  {label:11}: {100 * sum(made) / len(made):5.1f}%")
    lines.append("Average tricks won, by the rule-based estimate of the bidder's own hand:")
    by_estimate = defaultdict(list)
    for r in rows:
        if r["tricks_bid"] == 6:  # one row per trick play-out
            by_estimate[min(int(r["rule_estimate"]), 7)].append(r["tricks_won"])
    for bucket in sorted(by_estimate):
        won = by_estimate[bucket]
        label = f"{bucket}+" if bucket == 7 else f"{bucket}-{bucket + 1}"
        lines.append(f"  estimate {label:4}: {sum(won) / len(won):4.2f} tricks  ({len(won)} play-outs)")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make practice data for the bid model.")
    parser.add_argument("--deals", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args()
    rows = generate(args.deals, args.seed)
    write_csv(rows, args.out)
    print(f"Wrote {len(rows)} rows ({args.deals} deals) to {args.out}")
    print(summarise(rows))


if __name__ == "__main__":
    main()
