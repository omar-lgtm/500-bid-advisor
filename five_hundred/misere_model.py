"""Train and test the misère models: what's the chance this hand loses every trick?

Run it with:  py -m five_hundred.misere_model
(after making the practice data with py -m five_hundred.practice_data)

In plain words:
1. Every practice deal was also played as misère and as open misère (rows
   "MIS" and "OMIS" in the practice data). Made means the bidder took no tricks.
2. The hand is turned into misère numbers (features.misere_features): low
   cards, high cards with nothing under them, voids, the joker, and so on.
3. One logistic regression per contract, because what makes a good open
   misère (cards face up, so the defenders can aim at your weak spots) isn't
   quite what makes a good misère.
4. The same fair test as the trick model: the same 20% of deals are held
   back. Checks: is it better than knowing nothing about the hand (always
   guessing the average success rate)? Is it better than step 2's rule of
   thumb (bid misère with no card above 10 and a low card in every suit)?
   And calibration: when it says 30%, does misère succeed about 30% of the time?
5. The real question: do you score more per deal following the full advice
   (25 trick bids plus the two misères) than following trick bids alone?
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .bid_model import (MODEL_PATH as TRICK_MODEL_PATH, add_features, calibration_table, predict,
                        scores, split_by_deal)
from .bidding import MISERE_BID, OPEN_MISERE_BID, trick_bid
from .cards import parse_cards
from .features import MISERE_FEATURE_NAMES, misere_features
from .practice_data import DEFAULT_PATH as DATA_PATH
from .strategy import misere_strength

MISERE_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "misere_model.joblib"
KINDS = {"MIS": MISERE_BID, "OMIS": OPEN_MISERE_BID}
NAMES = {"MIS": "misère", "OMIS": "open misère"}


# ---- data ---------------------------------------------------------------------------

def add_misere_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep the misère rows and add a column for every misère feature."""
    rows = rows[rows["strain"].isin(list(KINDS))].reset_index(drop=True)
    hands = rows["hand"].drop_duplicates()
    feats = pd.DataFrame([misere_features(parse_cards(h)) for h in hands])
    feats.insert(0, "hand", hands.to_numpy())
    return rows.merge(feats, on="hand", how="left")


def rule_says(hands: pd.Series, kind: str) -> np.ndarray:
    """Step 2's rule of thumb: would the rule-based player bid this misère?"""
    wanted = ("open",) if kind == "OMIS" else ("open", "closed")
    return np.array([misere_strength(parse_cards(h)) in wanted for h in hands])


# ---- model --------------------------------------------------------------------------

def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def predict_misere(model, frame: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(frame[MISERE_FEATURE_NAMES])[:, 1]


def best_bid_points(options: pd.DataFrame) -> float:
    """Average points per deal from bidding the option with the best expected score (or passing).

    options: one row per deal and bid, with deal, value, made and chance.
    """
    options = options.assign(expected=options["value"] * (2 * options["chance"] - 1),
                             points=np.where(options["made"] == 1, options["value"], -options["value"]))
    best = options.loc[options.groupby("deal")["expected"].idxmax()]
    return float(best.loc[best["expected"] > 0, "points"].sum() / options["deal"].nunique())


def train_and_report(rows: pd.DataFrame, seed: int = 0, trick_model=None):
    """Train one model per misère kind and test it on held-back deals.

    rows: the practice data (trick rows are only used for the combined advice check,
    with `trick_model`). Returns ({kind: model}, report text).
    """
    data = add_misere_features(rows)
    train, test = split_by_deal(data, seed=seed)
    lines = [f"Trained on {train['deal'].nunique()} deals; tested on {test['deal'].nunique()} held-back deals.", ""]
    models, test_chances = {}, {}
    for kind in KINDS:
        tr, te = train[train["strain"] == kind], test[test["strain"] == kind]
        model = make_model().fit(tr[MISERE_FEATURE_NAMES], tr["made"])
        models[kind] = model
        y, chance = te["made"].to_numpy(), predict_misere(model, te)
        test_chances[kind] = (te, chance)
        s = scores(y, chance)
        base = np.full(len(y), tr["made"].mean())  # knows nothing about the hand
        rule = rule_says(te["hand"], kind)
        value = KINDS[kind].value
        model_bids = chance > 0.5  # bid it only if the expected score is positive
        lines += [
            f"{NAMES[kind].capitalize()} ({value} points): made in {y.mean():.1%} of held-back deals.",
            f"  model: log loss {s['log loss']:.3f} (guessing the average: {log_loss(y, base):.3f}), "
            f"Brier {s['Brier score']:.3f}, AUC {s['AUC']:.3f}, accuracy {s['accuracy']:.3f} "
            f"(always saying 'no': {1 - y.mean():.3f})",
            f"  model would bid it on {model_bids.mean():.1%} of deals and make it {_rate(y, model_bids)}; "
            f"average predicted {chance.mean():.1%} vs actual {y.mean():.1%}",
            f"  rule of thumb would bid it on {rule.mean():.1%} of deals and make it {_rate(y, rule)}",
            "  Calibration (predicted vs actual):",
            calibration_table(y, chance).to_string(float_format=lambda x: f"{x:.3f}"),
            "  Weights (per standard deviation; + helps lose every trick):",
            pd.Series(model[-1].coef_[0], index=MISERE_FEATURE_NAMES).sort_values()
            .to_string(float_format=lambda x: f"{x:+.2f}"), ""]

    if trick_model is not None:
        trick_rows = add_features(rows)
        _, trick_test = split_by_deal(trick_rows, seed=seed)
        trick_options = trick_test.assign(
            value=[trick_bid(t, s).value for t, s in zip(trick_test["tricks_bid"], trick_test["strain"])],
            chance=predict(trick_model, trick_test))[["deal", "value", "made", "chance"]]
        mis, omis = (pd.Series(c, index=te["deal"].to_numpy()) for te, c in test_chances.values())
        capped = {"MIS": mis, "OMIS": omis.clip(upper=mis.reindex(omis.index))}  # as in misere_chances()
        misere_options = pd.concat([te.assign(value=KINDS[k].value, chance=capped[k].reindex(te["deal"]).to_numpy())
                                    [["deal", "value", "made", "chance"]] for k, (te, _) in test_chances.items()])
        misere_options = misere_options[misere_options["deal"].isin(trick_options["deal"])]
        lines += ["Points per held-back deal following the advice (bid the best expected score, or pass;",
                  "open misère's chance capped at misère's, as in the app):",
                  f"  trick bids only:          {best_bid_points(trick_options):+.1f}",
                  f"  trick bids and misères:   "
                  f"{best_bid_points(pd.concat([trick_options, misere_options], ignore_index=True)):+.1f}"]
    return models, "\n".join(lines)


def _rate(made: np.ndarray, bid: np.ndarray) -> str:
    return f"{made[bid].mean():.0%} of those times" if bid.any() else "(never bids it)"


# ---- saving -------------------------------------------------------------------------

def save_models(models: dict, path=MISERE_MODEL_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "columns": MISERE_FEATURE_NAMES}, path)


def load_models(path=MISERE_MODEL_PATH) -> dict:
    saved = joblib.load(path)
    if saved["columns"] != MISERE_FEATURE_NAMES:
        raise ValueError("the saved misère model was trained on different features: retrain it")
    return saved["models"]


def misere_chances(models: dict, cards) -> dict[str, float]:
    """{"MIS": chance, "OMIS": chance} of losing every trick with these 10 cards.

    Showing your cards can only help the defenders, so open misère is never given
    a better chance than misère (the two models are trained separately and can
    disagree by a few points on the best hands).
    """
    frame = pd.DataFrame([misere_features(cards)])
    found = {kind: float(predict_misere(model, frame)[0]) for kind, model in models.items()}
    found["OMIS"] = min(found["OMIS"], found["MIS"])
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and test the 500 misère models.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--out", type=Path, default=MISERE_MODEL_PATH)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.data.exists():
        raise SystemExit(f"No practice data at {args.data}. Make it first with: py -m five_hundred.practice_data")
    trick_model = joblib.load(TRICK_MODEL_PATH)["model"] if TRICK_MODEL_PATH.exists() else None
    models, report = train_and_report(pd.read_csv(args.data), seed=args.seed, trick_model=trick_model)
    print(report)
    save_models(models, args.out)
    print(f"\nSaved the misère models to {args.out}")


if __name__ == "__main__":
    main()
