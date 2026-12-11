# 500 Bid Advisor

A machine-learning helper for the card game 500 (the Australian / New Zealand version): given a hand, it should suggest what to bid. This is step 1: the rules of the game in Python, with tests, so a computer can play complete hands correctly. The model comes later.

## The rules this code uses

- **Deck:** 5 to A in all four suits, plus the 4 of hearts, the 4 of diamonds and the joker (43 cards). Four players in two teams (partners sit opposite), 10 cards each, 3 in the kitty.
- **Card order in trumps:** joker, then the jack of trumps (right bower), then the other jack of the same colour (left bower, which counts as a trump), then A, K, Q, 10 and down.
- **Bidding:** starts left of the dealer and goes round. Each bid must beat the last; once you pass you are out. Bids are 6 to 10 tricks in a suit or no trumps, misère (250, between 7NT and 8♠, so 8♠ beats it) and open misère (500, between 10♦ and 10♥). Misère can be bid at any time. If everyone passes, the cards are redealt.
- **Kitty and play:** the winning bidder picks up the kitty, throws away 3 cards and leads the first trick. You must follow suit if you can. The highest trump wins, or the highest card of the suit led.
- **Joker in no trumps and misère:** it can only be played when you can't follow suit, and it wins the trick. If you lead it, you name any suit, and everyone else must follow that suit.
- **Misère:** the bidder's partner sits out. The bidder must lose every trick, and play stops as soon as they win one. In open misère the bidder's cards go face up after the first trick.
- **Scoring (Avondale):** the bidders win or lose the bid's points. Defenders get 10 per trick (nothing in misère). You can only reach 500 by making a bid, so defending tricks stop at 490. The game ends when the bidding team reaches 500 (win) or falls to −500 (lose).

|           |   6 |   7 |   8 |   9 |  10 |
| --------- | --: | --: | --: | --: | --: |
| Spades    |  40 | 140 | 240 | 340 | 440 |
| Clubs     |  60 | 160 | 260 | 360 | 460 |
| Diamonds  |  80 | 180 | 280 | 380 | 480 |
| Hearts    | 100 | 200 | 300 | 400 | 500 |
| No trumps | 120 | 220 | 320 | 420 | 520 |

Misère 250, open misère 500.

## How the code is organised

| File | What it does |
| --- | --- |
| `five_hundred/cards.py` | The deck, and how strong each card is once trumps are known |
| `five_hundred/bidding.py` | Bids, their points, their order, and the auction |
| `five_hundred/play.py` | Which cards you may play, and who wins a trick |
| `five_hundred/scoring.py` | Hand scores, the 490 cap, and when the game ends |
| `five_hundred/game.py` | `Hand` runs one deal step by step; `Game` plays hands until someone wins |
| `five_hundred/players.py` | A computer player that picks random legal moves |
| `five_hundred/simulate.py` | Plays thousands of random hands and checks every one |
| `five_hundred/strategy.py` | A rule-based player that bids, discards and plays like a sensible human |
| `five_hundred/evaluate.py` | Checks that the rule-based player beats random play |
| `five_hundred/practice_data.py` | Plays out thousands of deals and writes the practice data CSV for the bid model |

The key idea is in `game.py`. At any moment a `Hand` can tell you whose turn it is (`hand.current_player`) and every move they're allowed to make (`hand.legal_actions()`), and you play a move with `hand.apply(move)`. Illegal moves are refused. A player is anything with a `choose_action(hand, legal_actions)` method, so the random player and the future ML bid advisor plug in the same way.

## Step 2: smarter players and practice data

The bid model needs examples to learn from: hands, and whether a bid with that hand was made. Those examples only mean something if the hands are played sensibly, so `strategy.py` has a rule-based player:

- **Bidding:** it estimates the tricks a hand is worth in each suit and in no trumps, adds 2.5 for partner and the kitty, and bids the lowest legal bid it expects to make in its best suit. It never outbids its partner, and it bids misère with no high cards.
- **Kitty:** it throws away its 3 weakest cards, keeping trumps and aces and emptying short side suits.
- **Play:** the bidder draws trumps. Players lead cards nobody can beat, play low when partner is winning, and otherwise win as cheaply as possible.

It only sees what a real player at that seat would see: its own cards and what has been bid and played. A test checks that changing the hidden cards doesn't change what it sees.

`practice_data.py` deals hands and plays each one out five times, once with each suit and once with no trumps as trumps, and records how many tricks the bidder's side won. One play-out answers all five bid levels, so each deal gives 25 rows. With `--deals 5000` that's 125,000 rows in `data/practice_hands.csv` (not stored in git; the command recreates exactly the same file).

| Bid level | 6 | 7 | 8 | 9 | 10 |
| --- | --: | --: | --: | --: | --: |
| Made (5,000 deals, all suits) | 51% | 34% | 19% | 8% | 2% |

The rule-based team beat random players in 200 of 200 games. On the same deals and contracts, rule-based card play took 6.36 tricks on average against 5.11 for random play.

## Run it

Needs Python 3 (I used 3.13). From the project folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                      # the rule tests, plus 1,000 random hands
python -m five_hundred.simulate       # print a summary of random hands and games
python -m five_hundred.evaluate       # rule-based players against random ones
python -m five_hundred.practice_data  # write data/practice_hands.csv (5,000 deals, about 30 seconds)
```
