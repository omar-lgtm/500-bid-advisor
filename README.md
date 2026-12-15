# 500 Bid Advisor

A machine-learning helper for the card game 500 (the Australian / New Zealand version). Give it your 10 cards and it tells you the chance of making each bid, including misère and open misère, and which bid has the best expected score. It's built in steps: the rules of the game (step 1), computer players that make practice data (step 2), a model trained on that data, with a small web app (step 3), misère (step 4), and reading your hand from a photo (step 5).

**Try it online:** [500-bid-advisor.streamlit.app](https://500-bid-advisor.streamlit.app/) (Streamlit Community Cloud, no install needed).

**Headline result:** on 1,000 deals it never saw while learning, the model predicts whether a bid is made 82.2% of the time. The step 2 rule of thumb manages 80.6%. Following the model's advice scores +43.6 points per deal against +35.0 for the rule of thumb. Adding misère and open misère to the advice raises that to +54.2.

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
| `five_hundred/misere_model.py` | Trains and tests the misère and open misère models |
| `models/bid_model.joblib` | The trained trick-bid model (3 KB) |
| `models/misere_model.joblib` | The two trained misère models (4 KB) |
| `five_hundred/photo_reader.py` | Reads a hand from a photo with the card detector |
| `models/card_detector.onnx` | The trained card-corner detector (11 MB) |
| `vision/` | Makes the training pictures, trains the detector, scores it on photos (not used by the app) |
| `app.py` | The Streamlit page: pick 10 cards or upload a photo, check them, see the odds |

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

## Step 4: misère and open misère

In misère you bid to lose **every** trick (250 points). Your partner puts their cards down and sits out, there are no trumps, and play stops the moment you win a trick. Open misère is the same, for 500 points, but your cards go face up after the first trick so the defenders can aim at your weak spots.

**How the computer plays it** (`strategy.py`):
- *Bidder's discards:* every card gets a "danger" score: how many unseen cards could go under it in its suit, minus how many of your own smaller cards can go first. A lone king is very dangerous, and an ace with five small cards under it isn't. The joker always wins a trick, so it's the most dangerous card of all. The bidder throws away the 3 cards that leave the rest of the hand safest.
- *Bidder's play:* lead the card fewest unseen cards can go under. When following, duck with the highest card that still loses. When out of a suit, throw the most dangerous card.
- *Defenders:* lead suits the bidder is probably long in (lots of unseen cards above your lead, few below), with your lowest card, so the bidder runs out of small cards. Never lead a suit the bidder has shown it's out of. Stay under the bidder's card when it's winning, and when you can't follow, throw a high card and keep the small ones for later leads.
- *Open misère:* once the bidder's hand is face up, a defender looks for a suit where it holds a card lower than *all* the bidder's cards in that suit. Leading it forces the bidder to win. Otherwise it leads the bidder's longest suit.

| Share of misères made, same 1,000 deals | All rule-based | Bidder plays randomly | Defenders play randomly |
| --- | --: | --: | --: |
| Misère | 28.3% | 9.0% | 51.1% |
| Open misère | 24.8% | 8.3% | 49.4% |

So the rule-based bidder makes three times as many misères as a random one, and the rule-based defenders let half as many through as random ones.

**Practice data.** Every practice deal is also played out as misère and as open misère, giving 27 rows a deal (the trick-bid rows are unchanged). Made means the bidder took no tricks: 27.5% of misères and 25.1% of open misères.

**Hand to numbers.** Misère needs different features (`misere_features` in `features.py`), counted over the whole hand because there are no trumps. Examples: holding the joker (bad), low cards (7 or under), high cards (10 and up) in a suit with no low card to protect them, suits with no low card, the 4th-highest card (the top 3 can go in the kitty), voids, and the total danger left after the 3 discards.

**Two models.** A separate logistic regression for each, because what makes a good open misère isn't quite what makes a good misère. They use the same 1,000 held-back deals as the trick model.

| On the 1,000 held-back deals | Made | Log loss (guessing the average) | AUC | Bids it on | Made when it bids |
| --- | --: | --: | --: | --: | --: |
| Misère | 27.8% | 0.509 (0.591) | 0.75 | 13.7% of deals | 62% |
| Open misère | 26.0% | 0.485 (0.573) | 0.76 | 9.8% of deals | 65% |

*Guessing the average* means giving every hand the same 27% chance; the model's lower log loss shows it has learned which hands are good misère hands. *AUC* (0.5 is a coin toss, 1.0 is perfect) is the chance that a random misère that was made gets a higher score than a random one that failed. The step 2 rule of thumb (nothing above 10 and a low card in every suit) almost never says yes: 1 deal in 1,000.

**What matters most:** by far the danger left after discards (−0.74 per standard deviation for misère), then high cards with no low card under them (−0.19), the 4th-highest card (−0.16) and the joker (−0.09). Low cards (+0.12) and voids (+0.12) help. A few weights look odd on their own (more cards above 9 is very slightly *positive*) only because the danger input already counts those cards.

**Calibration.** On 3,000 fresh deals the average predicted chance matched how often misère was really made (27.8% vs 27.7%; open 25.2% vs 24.9%), and each range from 0% to 60% was within a few points. For the best misère hands the model is cautious: when it says over 60% (65% on average), they were made 68–75% of the time.

**The advice.** Misère and open misère join the 25 trick bids. The app works out every bid's expected score and suggests the best, or a pass. Seeing your cards can only help the defenders, so open misère is never given a better chance than misère. The two models are trained separately and can disagree by a few points on the best hands. On the held-back deals, following the full advice scores **+54.2 points per deal**, against +43.6 with trick bids only.

**Limits:**
- The defenders are simple rule-based players. Open misère is only about 2 points harder for them than misère, where good human defenders would gain much more from seeing the cards. Treat open misère chances as optimistic.
- It doesn't know the kitty: the 3 cards you pick up could add danger or remove it.
- 500 points is a lot to lose: the app's expected score treats a 500-point loss as just −500, whatever the game score.

## Step 5: reading your hand from a photo

Instead of picking 10 cards, you can upload a photo (or use your phone's camera) and the app reads the cards.

**How it works.** A *detector* (YOLO11n, a small model already trained on everyday photos) was fine-tuned to find the **corner index** of a card: the rank and suit printed in the corner. It learns all 52 cards and the joker, so a 2 or a black 4 is recognised and set aside rather than mistaken for a 500 card. Then `five_hundred/photo_reader.py` turns the corners into a hand with three rules:

- **Your hand, not the table.** Corners close together form groups, and the biggest, surest group is the fanned hand. A card found only away from it (one lying on the table, or something on a laptop screen) is used only if the hand itself doesn't give 10 cards.
- **One deck.** Both corners of one card count as one card, because a 500 deck has only one of each. But two corners *side by side* with the same name must be two different cards, so the weaker one was misread.
- **The 10-card rule.** A hand is exactly 10 different cards from the 43-card deck. If fewer than 10 are read surely, the gaps are filled with the detector's next-best guesses for the boxes it was unsure about: never a card already in the hand, never a card outside the 500 deck (so a box that looks most like a 2 can still give its next guess). If the 10♦ is already read and another box is torn between 10♦ and Q♦, it's the Q♦. Guessed cards show in orange on the photo and the app asks you to check them first.

**Training pictures.** There's no free, labelled set of photos of 500 hands, so `vision/make_dataset.py` makes them: card faces (the public-domain Vector Playing Cards deck, plus faces drawn with different fonts) laid out as a fan or a row on random tables, then tilted, shadowed, blurred and saved as rough JPEGs like phone photos. Because the computer placed each card it knows where every corner is. 3,000 training and 400 check pictures, kept outside the repo (never in git). Training on a laptop CPU took about 12 hours for 30 passes. The second training (with the real deck) started from the first detector and took about 15 hours for 30 passes, including about 1.5 hours the laptop spent asleep.

**The fix-up step.** One wrong card changes the advice, so the app never goes straight to the odds from a photo. It shows the photo with a box on each corner it read, fills in the card picker, and waits until you've compared them with your real cards, fixed any mistakes and pressed *These are my 10 cards*.

**How good is it?** Scored on computer-made hands and on 31 real phone photos (each card with a corner showing). The detector has been trained twice: first only on computer-made card faces, then again with Omar's own deck added (see *Training on your own deck* below):

| Hands | All 10 right | Cards found | Cards read that were right | Mistakes per hand |
| --- | --: | --: | --: | --: |
| **Real photos, 31 hands: trained with own deck** | **74%** (23 of 31) | **96.8%** | **97.4%** | **0.6** |
| Synthetic, 300 hands: trained with own deck | 54% | 89.6% | 91.0% | 1.9 |
| Real photos: first detector + hand and 10-card rules | 19% (6 of 31) | 83.9% | 83.9% | 3.2 |
| Synthetic: first detector + hand and 10-card rules | 40% | 84.6% | 85.9% | 2.9 |
| Real photos: first detector alone | 16% (5 of 31) | 78.1% | 85.8% | 3.5 |
| Synthetic: first detector alone | 37% | 81.3% | 90.0% | 2.8 |

A card missed or a card misread each count as one mistake.

- **The hand and 10-card rules** (no retraining) found more of the cards, but some gaps were filled with wrong guesses where there used to be an empty slot: about half the guesses were right. A wrong guess takes the same one fix as an empty slot, and it's marked orange so you know where to look.
- **Retraining with the real deck** did most of the work. With these cards in the practice pictures, the detector reads whole hands right three times out of four, with less than one card to fix per photo on average. It got better on the synthetic hands too (37–40% to 54%), so it didn't just learn one deck.

**Real photos.** 31 hands, fanned in one hand over a table, taken on an iPhone in ordinary indoor light (some quite dim). The 31 photos were never used for training; the deck's cards were photographed separately, one at a time, lying flat.

- **Before retraining,** the first detector had only seen computer-made faces and missed 16 of the 30 queens and 11 of the 28 kings. A missed queen was often read as a 10 of the same suit (Q♦ as 10♦). The picture-card corners on this deck look different from the ones it was trained on.
- **After retraining,** it misses 1 queen and 3 kings. The 18 cards still wrong are spread over 8 photos, mostly a card read as a neighbour of the same shape (K♥ as A♥, J♣ as J♠ or 7♣, 5♦ as 8♦).
- **Fair test:** the 10-card rules were set using hands 1–15, and the retrained detector is about as good on hands 16–31 (11 of 16 right) as on 1–15 (12 of 15).
- **Limit:** it's now tuned to this deck. Another deck with different picture cards would probably score lower until its cards are photographed and added the same way.
- **Table cards:** cards lying on the table behind the hand used to get read too: in hand 1, both wrong cards were a K♦ on the table. The hand rule now leaves those out.

The fix-up step is still there, because a quarter of hands still need a card or two fixed.

**Scoring it on real photos** (to re-score after retraining, or with another deck):

```bash
# put the photos in photos/ (gitignored), then:
python vision/evaluate_photos.py --photos photos --template   # writes photos/hands.csv
# type each photo's 10 cards into hands.csv, e.g. "AS KH 10D JK ...", then:
python vision/evaluate_photos.py --photos photos              # reads every photo and scores it
```

Take them the way you'd really use the app: cards fanned in your hand or laid on the table, normal light. It prints the share of photos read exactly right and lists every mistake.

**Retraining the detector** needs PyTorch, so it uses its own environment outside OneDrive (see `vision/requirements.txt`): `python vision/make_dataset.py --train 3000 --val 400`, then `python vision/train.py` (`--resume` to carry on after an interruption, `--export-only` to rewrite `models/card_detector.onnx`). The app itself only needs the small `onnxruntime` package.

**Training on your own deck.** The first detector had never seen a real card. To teach it the deck you actually play with, photograph each of its 43 cards lying flat, one card a photo, and list them in `deck_photos/cards.csv` (file name and card, e.g. `IMG_4616.JPG,5C`). `deck_photos/` is gitignored like `photos/`. Then, in the training environment:

```bash
python vision/crop_deck.py --photos deck_photos --sheet check.jpg   # cut out each card, find its corners
python vision/make_dataset.py --train 3000 --val 400 --own-deck      # 40% of pictures use your cards
python vision/train.py --weights <first detector's best.pt>         # start from the first detector
```

`crop_deck.py` finds the card in each photo: of the bright, colourless, smooth shapes, the one most like a card-shaped rectangle. Glare on a shiny table is bright too, but speckled, so it's left out. The script straightens the card and finds both corner indexes. A deck prints every index the same size, so a box that comes out a very different size is retried, or replaced by the mirror of the card's other corner. The `--sheet` picture shows every card with its boxes: check it before training. The real-photo test (the 31 hands) is never used for training.

## Run it

Needs Python 3 (I used 3.13). From the project folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest                      # all the tests
streamlit run app.py                  # the bid advisor page, at http://localhost:8501
python -m five_hundred.simulate       # print a summary of random hands and games
python -m five_hundred.evaluate       # rule-based players against random ones, including misère
python -m five_hundred.practice_data  # write data/practice_hands.csv (5,000 deals, about 2 minutes)
python -m five_hundred.bid_model      # retrain the trick-bid model from that file and print the test report
python -m five_hundred.misere_model   # retrain the misère models and print their test report
```

On Windows without activating, put `.venv\Scripts\` in front instead: `.venv\Scripts\python -m pytest`.

## Licence

AGPL-3.0 (see `LICENSE`). The card detector is fine-tuned from Ultralytics YOLO11n, which is AGPL-3.0, so the project uses the same licence.
