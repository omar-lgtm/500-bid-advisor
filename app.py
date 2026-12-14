"""500 Bid Advisor: pick 10 cards (or take a photo of them) and see the chance of making each bid.

Run it with:  streamlit run app.py
"""

import hashlib
import io
import random

import pandas as pd
import streamlit as st
from PIL import Image

from five_hundred.bid_model import LEVELS, MODEL_PATH, SUIT_LABELS, BidAdvisor
from five_hundred.bidding import BID_SUITS
from five_hundred.cards import make_deck, parse_cards, sort_cards
from five_hundred.photo_reader import MODEL_PATH as DETECTOR_PATH
from five_hundred.photo_reader import PhotoReader, draw_reading

SYMBOLS = {"S": "♠", "C": "♣", "D": "♦", "H": "♥", "NT": "NT"}
DECK = [str(c) for c in sort_cards(make_deck())]


@st.cache_resource
def load_advisor() -> BidAdvisor:
    return BidAdvisor.load(MODEL_PATH)


@st.cache_resource
def load_reader() -> PhotoReader | None:
    return PhotoReader(DETECTOR_PATH) if DETECTOR_PATH.exists() else None


def bid_label(option: dict) -> str:
    if option["strain"] is None:  # misère or open misère
        return option["bid"].title().replace("Misere", "Misère")
    return f"{option['tricks']}{SYMBOLS[option['strain']]}"


def deal_random_hand() -> None:
    st.session_state.hand = sorted(random.sample(DECK, 10), key=DECK.index)
    st.session_state.check_photo = False


def cards_checked() -> None:
    st.session_state.check_photo = False


st.set_page_config(page_title="500 Bid Advisor", page_icon="🃏")
st.title("500 Bid Advisor")
st.write("Pick the 10 cards you were dealt, or read them from a photo. The model gives the chance that you and your partner "
         "make each bid, and the chance of losing every trick in misère and open misère, learned "
         "from 5,000 computer-played practice deals.")

reader = load_reader()
if reader is not None:
    with st.expander("📷 Read your hand from a photo", expanded=True):
        st.caption("Fan your cards or lay them on the table so the top-left corner of each card shows. "
                   "Check the cards it reads below and fix any mistakes.")
        photo = st.file_uploader("Photo of your 10 cards", type=["jpg", "jpeg", "png", "webp"])
        if st.toggle("Use this device's camera instead"):
            photo = st.camera_input("Take a photo of your cards") or photo
        if photo is not None:
            data = photo.getvalue()
            photo_id = hashlib.sha1(data).hexdigest()
            image = Image.open(io.BytesIO(data))
            if st.session_state.get("photo_id") != photo_id:  # a new photo: read it once
                reading = reader.read(image)
                st.session_state.photo_id, st.session_state.reading = photo_id, reading
                st.session_state.hand = sorted(reading.cards, key=DECK.index)
                st.session_state.check_photo = True  # the fix-up step: no odds until the cards are checked
            reading = st.session_state.reading
            st.image(draw_reading(image, reading),
                     caption="Green: corners read for your hand. Orange: best guesses to make 10 cards.",
                     width="stretch")
            found = len(reading.cards)
            note = (f"Read {found} cards." if found == 10 else
                    f"Read only {found} card{'s' if found != 1 else ''}: add the missing ones below.")
            if reading.guessed:
                note += (f" {', '.join(reading.guessed)} {'is a guess' if len(reading.guessed) == 1 else 'are guesses'}"
                         " to make 10 different cards: check them first.")
            if reading.not_in_deck:
                note += f" Ignored {', '.join(reading.not_in_deck)}: not in the 500 deck."
            if reading.extra:
                note += (f" Also saw {', '.join(reading.extra)} (less sure, or away from your hand):"
                         " swap them in below if needed.")
            st.info(note)

st.multiselect("Your 10 cards", DECK, key="hand", max_selections=10,
               placeholder="Choose cards, e.g. JK, JH, AS ...")
st.button("Deal me a random hand", on_click=deal_random_hand)

cards = st.session_state.get("hand", [])
if st.session_state.get("check_photo"):
    st.warning("**Check the cards read from your photo.** Compare them with your real cards, remove any "
               "wrong ones (click ×) and add any missing ones in the box above. The odds appear once you confirm.")
    st.button("These are my 10 cards: show the odds", type="primary", on_click=cards_checked,
              disabled=len(cards) != 10)
    if len(cards) != 10:
        st.info(f"Pick {10 - len(cards)} more card{'s' if 10 - len(cards) != 1 else ''}.")
    st.stop()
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
st.dataframe(table, width="stretch")

misere = advisor.misere_chances(hand)
if misere:
    st.subheader("Chance of losing every trick")
    st.dataframe(pd.DataFrame({"Bid": ["Misère (250)", "Open misère (500)"],
                               "Chance": [f"{misere['MISERE']:.0%}", f"{misere['OPEN MISERE']:.0%}"]}),
                 hide_index=True, width="stretch")

st.subheader("Best bids by expected score")
top = pd.DataFrame([{"Bid": bid_label(o), "Chance": f"{o['chance']:.0%}",
                     "Points": o["points"], "Expected score": round(o["expected"])} for o in options[:5]])
st.dataframe(top, hide_index=True, width="stretch")

with st.expander("How to read this"):
    st.write(
        "Expected score = points × chance of making it − points × chance of going down. "
        "It assumes you get the contract and ignores the defenders' 10 points a trick, "
        "what the other players bid, and the score of the game. In misère your partner sits out "
        "and you must lose every trick; in open misère your cards go face up after the first trick. "
        "The chances come from computer players following simple rules, so treat them as a "
        "guide, not gospel.")
