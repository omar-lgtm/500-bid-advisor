"""Step 3: the Streamlit page, run headless."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_page_asks_for_ten_cards():
    at = AppTest.from_file(APP).run(timeout=30)
    assert not at.exception
    assert "Pick 10 more cards" in at.info[0].value


def test_strong_hand_gets_a_hearts_bid():
    at = AppTest.from_file(APP)
    at.session_state["hand"] = "JK JH JD AH KH QH 10H AS AC 5D".split()
    at.run(timeout=30)
    assert not at.exception
    assert "Suggested bid" in at.success[0].value and "♥" in at.success[0].value
    assert len(at.dataframe) == 3  # trick bids, misère chances, best bids


def test_all_low_hand_gets_a_misere_bid():
    at = AppTest.from_file(APP)
    at.session_state["hand"] = "5S 6S 7C 8C 5D 6D 9D 4H 6H 7H".split()
    at.run(timeout=30)
    assert not at.exception
    assert "Suggested bid" in at.success[0].value and "Misère" in at.success[0].value


def test_middling_hand_is_told_to_pass():
    at = AppTest.from_file(APP)
    at.session_state["hand"] = "KS 10S 8C QC 9D 10D 6H 9H QD 7S".split()
    at.run(timeout=30)
    assert not at.exception
    assert "pass" in at.warning[0].value


def test_random_hand_button_deals_ten_cards():
    at = AppTest.from_file(APP).run(timeout=30)
    at.button[0].click().run(timeout=30)
    assert not at.exception
    assert len(at.session_state["hand"]) == 10


# Step 5: cards read from a photo must be checked before the odds appear.
PHOTO_HAND = "JK JH JD AH KH QH 10H AS AC KC".split()


def test_cards_read_from_a_photo_wait_for_a_check():
    at = AppTest.from_file(APP)
    at.session_state["hand"] = PHOTO_HAND
    at.session_state["check_photo"] = True  # what the app sets after reading a new photo
    at.run(timeout=30)
    assert not at.exception
    assert not at.success and not at.dataframe  # no odds yet
    confirm = [b for b in at.button if "show the odds" in b.label]
    assert confirm and not confirm[0].disabled
    confirm[0].click().run(timeout=30)
    assert "Suggested bid" in at.success[0].value and len(at.dataframe) == 3


def test_a_photo_hand_with_missing_cards_cannot_be_confirmed():
    at = AppTest.from_file(APP)
    at.session_state["hand"] = PHOTO_HAND[:8]
    at.session_state["check_photo"] = True
    at.run(timeout=30)
    confirm = [b for b in at.button if "show the odds" in b.label]
    assert confirm[0].disabled
    assert any("Pick 2 more cards" in i.value for i in at.info)


def test_dealing_a_random_hand_skips_the_photo_check():
    at = AppTest.from_file(APP)
    at.session_state["check_photo"] = True
    at.run(timeout=30)
    [b for b in at.button if "random hand" in b.label][0].click().run(timeout=30)
    assert not at.exception and at.session_state["check_photo"] is False and at.dataframe
