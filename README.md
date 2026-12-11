# 500 Bid Advisor

A machine-learning helper for the card game 500 (the Australian / New Zealand version). Give it your 10 cards and it tells you the chance of making each bid, and which bid has the best expected score. It's built in three steps: the rules of the game (step 1), computer players that make practice data (step 2), and a model trained on that data, with a small web app (step 3).

**Headline result:** on 1,000 deals it never saw while learning, the model predicts whether a bid is made 82.2% of the time. The step 2 rule of thumb manages 80.6%. Following the model's advice scores +43.6 points per deal against +35.0 for the rule of thumb.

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
| `five_hundred/features.py` | Turns a hand into numbers a model can read |
| `five_hundred/bid_model.py` | Trains and tests the bid model, and turns its chances into advice |
| `models/bid_model.joblib` | The trained model (3 KB) |
| `app.py` | The Streamlit page: pick 10 cards, see the odds |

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

## Step 3: the bid model

The model answers one question: *with this hand, what's the chance my side makes, say, 7 hearts?*

**Hand to numbers.** A model only reads numbers, so `features.py` describes a hand, for a given trump suit, by 17 counts a player would look at. Examples: how many trumps, whether you hold the joker and each bower, side-suit aces and kings, voids and singletons, the longest side suit, and a high-card point count. The number of tricks bid is added as one more input. Everything is counted relative to trumps, so the model learns from all five suits at once.

**A fair test.** 20% of the deals (1,000 of 5,000) were held back. The models never saw them while learning, so the scores below show how they do on new hands. All 25 rows of a deal stay together, so a test hand is never one the model has already seen.

**Two models.**
- *Logistic regression* gives each input a weight, adds them up and turns the total into a chance between 0 and 1.
- *Gradient-boosted trees* are hundreds of small yes/no trees, each correcting the ones before, so they can pick up combinations of inputs. They're told that bidding more tricks can never make a bid more likely.

The trees are kept only if they're clearly better, judged on part of the training deals (not the held-back ones). They weren't: the two tied, so the simpler, readable logistic regression is the bid advisor. That suggests that, with these inputs, the effects mostly just add up.

| On the 1,000 held-back deals | Accuracy | Log loss | Points per deal following its advice |
| --- | --: | --: | --: |
| Step 2 rule of thumb | 80.6% | n/a | +35.0 |
| Logistic regression (used) | 82.2% | 0.380 | +43.6 |
| Gradient-boosted trees | 82.2% | 0.380 | +42.4 |

*Log loss* is lower-is-better and punishes confident wrong answers. *Points per deal* means: bid what each method recommends (or pass), and score + the bid's value if made, − if not.

**Calibration.** When the model says 20–30%, the bid was made 25% of the time. At 70–80% it was 73%, and at 80–90% it was 85%. Between 40% and 70% it's a few points too hopeful (it says 55%, the real rate is 52%).

**What it thinks matters most** (logistic regression weights, + helps make a bid): number of trumps (+0.90), side aces (+0.29), high-card points (+0.23), the joker (+0.21), the right bower (+0.17), guarded side kings (+0.12). Bidding one more trick weighs −1.39. Some small weights, like the ace of trumps, come out slightly negative only because that card is already counted by the trumps and high-card-point inputs.

**The advice.** For any hand, every bid's *expected score* is points × chance made − points × chance not made. The app suggests the highest, or a pass if none is above zero.

**Limits:**
- The practice hands were played by rule-based computer players, so the model learns how *they* play. Better players would make more bids.
- It assumes you get the contract. It ignores what others bid, the game score and the defenders' points.
- Misère isn't covered yet.

## Run it

Needs Python 3 (I used 3.13). From the project folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                      # all the tests
streamlit run app.py                  # the bid advisor page, at http://localhost:8501
python -m five_hundred.simulate       # print a summary of random hands and games
python -m five_hundred.evaluate       # rule-based players against random ones
python -m five_hundred.practice_data  # write data/practice_hands.csv (5,000 deals, about 30 seconds)
python -m five_hundred.bid_model      # retrain the model from that file and print the test report
```

On Windows without activating, put `.venv\Scripts\` in front instead: `.venv\Scripts\python -m pytest`.
