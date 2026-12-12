"""Train the bid model, test it fairly, and turn its chances into bid advice.

Run it with:  py -m five_hundred.bid_model
(after making the practice data with py -m five_hundred.practice_data)

In plain words:
1. Load the practice data and turn every hand into numbers (features.py),
   plus the number of tricks bid.
2. Fair test: put 20% of the deals aside. The models never see them while
   learning, so how well they do on those deals is how well they'd do on
   new hands. (All 25 rows of a deal go to the same side, otherwise the
   model would have already seen that exact hand.)
3. Train two models that each answer "what's the chance this bid is made?":
   * logistic regression: gives every feature a weight, adds them up and
     squashes the total into a chance between 0 and 1. Easy to read.
   * gradient-boosted trees: hundreds of small yes/no trees, each fixing
     the mistakes of the ones before. It can learn combinations, like a
     void only being useful when you have trumps. We're told it can only
     get *less* likely to make a bid as the number of tricks goes up.
   The trees are only kept if they're clearly better, judged on a slice of
   the training deals (so the held-back deals stay a fair final test).
4. Checks: log loss and Brier score (lower is better, both punish
   confident wrong answers), accuracy, calibration (when it says 70%, is
   it right about 70% of the time?), and comparison with the step 2 rule
   of thumb, including how many points per hand you'd score following
   each one's advice.
"""

import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .bidding import BID_SUITS, parse_bid, trick_bid
from .cards import parse_cards
from .features import FEATURE_NAMES, hand_features
from .practice_data import DEFAULT_PATH as DATA_PATH
from .strategy import PARTNER_AND_KITTY_TRICKS

# scikit-learn 1.6 passes an old option to a newer SciPy; it's harmless, so hide the warning.
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "bid_model.joblib"
COLUMNS = FEATURE_NAMES + ["tricks_bid"]
LEVELS = range(6, 11)
SUIT_LABELS = {"S": "Spades", "C": "Clubs", "D": "Diamonds", "H": "Hearts", "NT": "No trumps"}


# ---- data ---------------------------------------------------------------------------

def add_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Keep the trick-bid rows and add a column for every feature.

    Misère rows are left out here: misere_model.py has its own features and models.
    Each hand+suit is worked out once, then shared by its 5 rows.
    """
    rows = rows[rows["strain"].isin(BID_SUITS)].astype({"rule_estimate": float, "tricks_bid": int})
    pairs = rows[["hand", "strain"]].drop_duplicates()
    feats = pd.DataFrame([hand_features(parse_cards(h), s) for h, s in zip(pairs["hand"], pairs["strain"])],
                         index=pairs.index)
    pairs = pd.concat([pairs, feats], axis=1)
    return rows.merge(pairs, on=["hand", "strain"], how="left")


def load_data(path=DATA_PATH) -> pd.DataFrame:
    return add_features(pd.read_csv(path))


def split_by_deal(data: pd.DataFrame, test_share: float = 0.2, seed: int = 0):
    """Hold back `test_share` of the deals (all their rows) for the fair test."""
    deals = data["deal"].unique()
    rng = np.random.default_rng(seed)
    test_deals = set(rng.choice(deals, size=round(len(deals) * test_share), replace=False))
    is_test = data["deal"].isin(test_deals)
    return data[~is_test].reset_index(drop=True), data[is_test].reset_index(drop=True)


# ---- models -------------------------------------------------------------------------

def make_models() -> dict:
    tricks_column = COLUMNS.index("tricks_bid")
    monotonic = [0] * len(COLUMNS)
    monotonic[tricks_column] = -1  # bidding more tricks can never make a bid more likely
    return {
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        # Settings chosen on a slice of the training deals (small trees, learning slowly);
        # bigger trees over-fitted.
        "gradient-boosted trees": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=7, l2_regularization=1.0,
            monotonic_cst=monotonic, early_stopping=False, random_state=0),
    }


def predict(model, data: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(data[COLUMNS])[:, 1]


def rule_limit(estimate) -> np.ndarray:
    """Step 2's rule of thumb: the most tricks it would bid, from its own estimate."""
    return np.minimum(10, np.floor(np.asarray(estimate) + PARTNER_AND_KITTY_TRICKS))


def scores(made: np.ndarray, chance: np.ndarray) -> dict:
    return {
        "log loss": log_loss(made, chance),
        "Brier score": brier_score_loss(made, chance),
        "accuracy": float(np.mean((chance >= 0.5) == made)),
        "AUC": roc_auc_score(made, chance),
    }


def calibration_table(made: np.ndarray, chance: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Group predictions into 0-10%, 10-20%, ... and compare with how often those bids were made."""
    which = np.minimum((chance * bins).astype(int), bins - 1)
    table = pd.DataFrame({"bin": which, "chance": chance, "made": made}).groupby("bin").agg(
        predicted=("chance", "mean"), actual=("made", "mean"), rows=("made", "size"))
    table.index = [f"{10 * b}-{10 * (b + 1)}%" for b in table.index]
    return table


def advice_points(test: pd.DataFrame, chance: np.ndarray | None) -> float:
    """Average points per deal from following the advice on the held-back deals.

    With `chance` (a model): bid whatever has the best expected score, or pass if none is positive.
    Without (the rule of thumb): bid the most tricks it expects to make in its best suit, or pass.
    Points are + the bid's value if made, - if not, 0 for a pass (defenders' points ignored).
    """
    test = test.assign(value=[trick_bid(t, s).value for t, s in zip(test["tricks_bid"], test["strain"])])
    test["points"] = np.where(test["made"] == 1, test["value"], -test["value"])
    if chance is not None:
        test["expected"] = test["value"] * (2 * chance - 1)
        best = test.loc[test.groupby("deal")["expected"].idxmax()]
        best = best[best["expected"] > 0]
    else:
        test["limit"] = rule_limit(test["rule_estimate"])
        test["suit_order"] = test["strain"].map(BID_SUITS.index)
        options = test[test["tricks_bid"] == test["limit"]]  # the rule's top bid in each suit
        best = options.sort_values(["limit", "suit_order"]).groupby("deal").tail(1)
    return float(best["points"].sum() / test["deal"].nunique())


CLEAR_WIN = 0.002  # the trees must beat logistic regression's log loss by this much to be kept


def choose_model(train: pd.DataFrame, seed: int = 0) -> tuple[str, dict]:
    """Pick the model using a slice of the *training* deals, so the held-back test stays untouched.

    The simpler logistic regression is kept unless the trees are clearly better.
    """
    fit, check = split_by_deal(train, test_share=0.25, seed=seed + 1)
    losses = {}
    for name, model in make_models().items():
        model.fit(fit[COLUMNS], fit["made"])
        losses[name] = log_loss(check["made"], predict(model, check))
    trees_win = losses["gradient-boosted trees"] < losses["logistic regression"] - CLEAR_WIN
    return ("gradient-boosted trees" if trees_win else "logistic regression"), losses


def train_and_report(data: pd.DataFrame, seed: int = 0):
    """Train both models, test them on held-back deals, and return (chosen name, chosen model, report)."""
    train, test = split_by_deal(data, seed=seed)
    y_test = test["made"].to_numpy()
    lines = [f"Trained on {train['deal'].nunique()} deals ({len(train)} rows); "
             f"tested on {test['deal'].nunique()} held-back deals ({len(test)} rows).", ""]
    best_name, choice_losses = choose_model(train, seed)

    rule_says = test["tricks_bid"].to_numpy() <= rule_limit(test["rule_estimate"])
    lines.append(f"Step 2 rule of thumb: accuracy {np.mean(rule_says == y_test):.3f}, "
                 f"{advice_points(test, None):+.1f} points per deal following its bids")

    results = {}
    for name, model in make_models().items():
        model.fit(train[COLUMNS], train["made"])
        chance = predict(model, test)
        results[name] = (model, chance, scores(y_test, chance))
        s = results[name][2]
        lines.append(f"{name}: log loss {s['log loss']:.3f}, Brier {s['Brier score']:.3f}, "
                     f"accuracy {s['accuracy']:.3f}, AUC {s['AUC']:.3f}, "
                     f"{advice_points(test, chance):+.1f} points per deal following its advice")

    best_model, best_chance, _ = results[best_name]
    picked_on = ", ".join(f"{n} {v:.4f}" for n, v in choice_losses.items())
    lines += ["", f"Chosen model: {best_name} (log loss on a slice of the training deals: {picked_on})",
              "", "Calibration on held-back deals (predicted vs actual):",
              calibration_table(y_test, best_chance).to_string(float_format=lambda x: f"{x:.3f}")]

    lr = results["logistic regression"][0]
    weights = pd.Series(lr[-1].coef_[0], index=COLUMNS).sort_values()
    lines += ["", "Logistic regression weights (per standard deviation; + helps make the bid):",
              weights.to_string(float_format=lambda x: f"{x:+.2f}")]
    return best_name, best_model, "\n".join(lines)


# ---- advice -------------------------------------------------------------------------

class BidAdvisor:
    """Chances of making each bid with a hand, and the bid with the best expected score.

    model: the trick-bid model. misere_models: {"MIS": model, "OMIS": model} from
    misere_model.py, or None to leave misère out.
    """

    def __init__(self, model, name: str = "model", misere_models: dict | None = None):
        self.model, self.name, self.misere_models = model, name, misere_models

    def chances(self, cards) -> dict[tuple[str, int], float]:
        """{(strain, tricks): chance of making it} for all 25 trick bids."""
        rows = []
        for strain in BID_SUITS:
            feats = hand_features(cards, strain)
            rows += [{**feats, "tricks_bid": level, "strain": strain} for level in LEVELS]
        frame = pd.DataFrame(rows)
        chance = predict(self.model, frame)
        return {(r["strain"], r["tricks_bid"]): float(p) for r, p in zip(rows, chance)}

    def misere_chances(self, cards) -> dict[str, float]:
        """{"MISERE": chance, "OPEN MISERE": chance} of taking no tricks ({} without misère models)."""
        if not self.misere_models:
            return {}
        from .misere_model import misere_chances  # imported here: misere_model imports this file
        found = misere_chances(self.misere_models, cards)
        return {"MISERE": found["MIS"], "OPEN MISERE": found["OMIS"]}

    def advise(self, cards) -> list[dict]:
        """Every bid (25 trick bids, plus both misères) with its chance and expected score, best first."""
        options = []
        for (strain, level), p in self.chances(cards).items():
            value = trick_bid(level, strain).value
            options.append({"bid": f"{level}{strain}", "strain": strain, "tricks": level,
                            "chance": p, "points": value, "expected": value * (2 * p - 1)})
        for bid, p in self.misere_chances(cards).items():
            value = parse_bid(bid).value
            options.append({"bid": bid, "strain": None, "tricks": 0,
                            "chance": p, "points": value, "expected": value * (2 * p - 1)})
        return sorted(options, key=lambda o: o["expected"], reverse=True)

    def save(self, path=MODEL_PATH) -> None:
        """Saves the trick model only; misere_model.save_models saves the misère ones."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "name": self.name, "columns": COLUMNS}, path)

    @classmethod
    def load(cls, path=MODEL_PATH, misere_path=None) -> "BidAdvisor":
        """Load the trick model, and the misère models if they've been trained."""
        from .misere_model import MISERE_MODEL_PATH, load_models
        saved = joblib.load(path)
        if saved["columns"] != COLUMNS:
            raise ValueError("the saved model was trained on different features: retrain it")
        misere_path = Path(misere_path or MISERE_MODEL_PATH)
        misere = load_models(misere_path) if misere_path.exists() else None
        return cls(saved["model"], saved["name"], misere)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and test the 500 bid model.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--out", type=Path, default=MODEL_PATH)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.data.exists():
        raise SystemExit(f"No practice data at {args.data}. Make it first with: py -m five_hundred.practice_data")
    name, model, report = train_and_report(load_data(args.data), seed=args.seed)
    print(report)
    BidAdvisor(model, name).save(args.out)
    print(f"\nSaved the {name} model to {args.out}")


if __name__ == "__main__":
    main()
