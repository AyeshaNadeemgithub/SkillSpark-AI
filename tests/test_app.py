import pytest
from streamlit.testing.v1 import AppTest

from skillspark import config, db

TEXT = "Main ghar par ladies suit ki silai karti hoon aur kadhai bhi aati hai. 6 saal ka tajurba hai, roz 4 ghante kaam karti hoon."


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "app.db")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "app.db")
    return AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def analyse(at, text=TEXT):
    at.session_state["desc"] = text
    _button(at, "Find my skills").click()
    return at.run()


def metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_start_page_without_input(app):
    assert not app.exception and "Start in the sidebar" in app.info[0].value


def test_empty_description_shows_a_warning(app):
    at = analyse(app, "   ")
    assert not at.exception and any("Write a few words" in w.value for w in at.warning)


def test_full_workflow(app):
    at = analyse(app)
    assert not at.exception
    assert metric(at, "Skills found") == "3"
    assert metric(at, "Estimated monthly income").startswith("Rs ")


def test_own_income_numbers_change_the_estimate(app):
    at = analyse(app)
    before = metric(at, "Estimated monthly income")
    at.toggle(key="inc_custom").set_value(True).run()
    at.number_input(key="inc_price").set_value(5000.0).run()
    assert not at.exception and metric(at, "Estimated monthly income") != before


def test_save_profile_stores_user_and_prediction(app):
    at = analyse(app)
    _button(at, "Save my profile").click()
    at.run()
    (uid, _, _), = db.list_profiles()
    assert len(db.list_predictions(uid)) == 1


def test_new_description_resets_the_chosen_opportunity(app):
    at = analyse(app, "mai khana banati hoon")
    at.selectbox(key="opp").set_value("O13").run()
    at = analyse(at, TEXT)
    box = at.selectbox(key="opp")
    assert box.value != "O13" and box.options[box.index].endswith("best match")


def test_unknown_work_shows_a_clear_warning(app):
    at = analyse(app, "mai parlour mein makeup karti houn 10 saal ka tajarba hy")
    assert not at.exception
    assert metric(at, "Skills found") == "0"
    assert any("No skill was recognised" in w.value for w in at.warning)


def test_changed_text_asks_to_analyse_again(app):
    at = analyse(app)
    at.session_state["desc"] = "I make beaded jewellery at home."
    at.run()
    assert any("You changed the text" in i.value for i in at.info)


def test_urdu_labels(app):
    at = analyse(app)
    at.radio(key="lang").set_value("اردو").run()
    assert not at.exception
    assert any(m.label == "اندازاً ماہانہ آمدن" for m in at.metric)


def test_impossible_deadline_is_reported(app):
    at = analyse(app, "I make beaded jewellery at home.")
    at.selectbox(key="opp").set_value("O05").run()
    at.number_input(key="deadline").set_value(2).run()
    assert not at.exception and any("Not possible in 2 weeks" in e.value for e in at.error)


def test_mehndi_is_recognised_and_matched(app):
    at = analyse(app, "mai mehndi lagati houn 10 saal ka tajarba hy")
    assert not at.exception and metric(at, "Skills found") == "1"
    assert at.session_state["opp"] in {"O31", "O32"}
