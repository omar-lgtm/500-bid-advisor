"""500 Bid Advisor: pick 10 cards and see the chance of making each bid.

Run it with:  streamlit run app.py
"""

import random

import pandas as pd
import streamlit as st

from five_hundred.bid_model import LEVELS, MODEL_PATH, SUIT_LABELS, BidAdvisor
from five_hundred.bidding import BID_SUITS
from five_hundred.cards import make_deck, parse_cards, sort_cards

SYMBOLS = {"S": "♠", "C": "♣", "D": "♦", "H": "♥", "NT": "NT"}
DECK = [str(c) for c in sort_cards(make_deck())]


@st.cache_resource
def load_advisor() -> BidAdvisor:
    return BidAdvisor.load(MODEL_PATH)


def bid_label(option: dict) -> str:
    if option["strain"] is None:  # misère or open misère
        return option["bid"].title().replace("Misere", "Misère")
    return f"{option['tricks']}{SYMBOLS[option['strain']]}"


def deal_random_hand() -> None:
    st.session_state.hand = sorted(random.sample(DECK, 10), key=DECK.index)


st.set_page_config(page_title="500 Bid Advisor", page_icon="🃏")
st.title("500 Bid Advisor")
st.write("Pick the 10 cards you were dealt. The model gives the chance that you and your partner "
         "make each bid, and the chance of losing every trick in misère and open misère, learned "
         "from 5,000 computer-played practice deals.")

st.multiselect("Your 10 cards", DECK, key="hand", max_selections=10,
               placeholder="Choose cards, e.g. JK, JH, AS ...")
st.button("Deal me a random hand", on_click=deal_random_hand)

cards = st.session_state.get("hand", [])
if len(cards) < 10:
    st.info(f"Pick {10 - len(cards)} more card{'s' if 10 - len(cards) != 1 else ''}.")
    st.stop()

advisor = load_advisor()
hand = parse_cards(" ".join(cards))
options = advisor.advise(hand)
best = options[0]

if best["expected"] > 0:
    st.success(f"**Suggested bid: {bid_label(best)}**: "
               f"{best['chance']:.0%} chance of making it, worth {best['points']} points, "
               f"expected score {best['expected']:+.0f}.")
else:
    st.warning("**Suggested: pass.** No bid has a positive expected score with this hand.")

chances = advisor.chances(hand)
table = pd.DataFrame(
    [[f"{chances[(s, n)]:.0%}" for n in LEVELS] for s in BID_SUITS],
    index=[SUIT_LABELS[s] for s in BID_SUITS], columns=[f"{n} tricks" for n in LEVELS])
st.subheader("Chance of making each bid")
st.dataframe(table, use_container_width=True)

misere = advisor.misere_chances(hand)
if misere:
    st.subheader("Chance of losing every trick")
    st.dataframe(pd.DataFrame({"Bid": ["Misère (250)", "Open misère (500)"],
                               "Chance": [f"{misere['MISERE']:.0%}", f"{misere['OPEN MISERE']:.0%}"]}),
                 hide_index=True, use_container_width=True)

st.subheader("Best bids by expected score")
top = pd.DataFrame([{"Bid": bid_label(o), "Chance": f"{o['chance']:.0%}",
                     "Points": o["points"], "Expected score": round(o["expected"])} for o in options[:5]])
st.dataframe(top, hide_index=True, use_container_width=True)

with st.expander("How to read this"):
    st.write(
        "Expected score = points × chance of making it − points × chance of going down. "
        "It assumes you get the contract and ignores the defenders' 10 points a trick, "
        "what the other players bid, and the score of the game. In misère your partner sits out "
        "and you must lose every trick; in open misère your cards go face up after the first trick. "
        "The chances come from computer players following simple rules, so treat them as a "
        "guide, not gospel.")
