"""SkillSpark AI - Streamlit dashboard.  Run with:  streamlit run app.py

This file only does layout and calls `SkillSparkPipeline`. Put model logic in /skillspark, not here.
"""
import pandas as pd
import streamlit as st

from skillspark import db
from skillspark.config import STUDY_HOURS_PER_WEEK
from skillspark.pipeline import SkillSparkPipeline

st.set_page_config(page_title="SkillSpark AI", page_icon="🧵", layout="wide")


@st.cache_resource
def get_pipeline() -> SkillSparkPipeline:
    return SkillSparkPipeline()


pipe = get_pipeline()
VOCAB = pipe.vocab
SKILL_OPTIONS = sorted(VOCAB, key=lambda s: VOCAB[s]["label_en"])

EXAMPLES = {
    "Urdu": "میں گھر پر لیڈیز سوٹ کی سلائی کرتی ہوں اور ناپ بھی خود لیتی ہوں۔ ۵ سال کا تجربہ ہے۔ روزانہ 4 گھنٹے کام کرتی ہوں۔",
    "Roman Urdu": "Main ghar par ladies suit ki silai karti hoon aur kadhai bhi aati hai. 6 saal ka tajurba hai, roz 4 ghante kaam karti hoon.",
    "English": "I stitch bridal dresses and do hand embroidery at home. I also take orders on WhatsApp. 8 years of experience.",
}

# ------------------------------------------------------------------ state
for key, default in {"name": "", "desc": "", "exp": 0.0, "hours": 15, "machine": False, "phone": False,
                     "skills": [], "extraction": None, "analysed": False, "empty_warning": False}.items():
    st.session_state.setdefault(key, default)


def label(skill_id: str) -> str:
    return f"{VOCAB[skill_id]['label_en']} / {VOCAB[skill_id]['label_ur']}"


def rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def weeks(w: float) -> str:
    return f"about {w:g} week" + ("" if w == 1 else "s")


def analyse() -> None:
    text = st.session_state.desc.strip()
    st.session_state.empty_warning = not text
    if not text:
        return
    result = pipe.analyse_text(text)
    st.session_state.extraction = result
    st.session_state.skills = result.skill_ids
    if result.experience_years is not None:
        st.session_state.exp = float(min(result.experience_years, 40))
    if result.hours_per_week is not None:
        st.session_state.hours = int(min(result.hours_per_week, 60))
    st.session_state.analysed = True


def use_example(text: str) -> None:
    st.session_state.desc = text
    analyse()


def load_saved(profile_id: int) -> None:
    p = db.load_profile(profile_id)
    if p is None:
        return
    st.session_state.update(name=p.name, desc=p.description, exp=float(p.experience_years),
                            hours=int(p.hours_per_week), machine=p.has_sewing_machine, phone=p.has_smartphone,
                            skills=p.skills, analysed=True,
                            extraction=pipe.analyse_text(p.description) if p.description else None)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("About you")
    st.text_input("Name (optional)", key="name")
    st.text_area("What work can you do?", key="desc", height=150,
                 placeholder="Write in Urdu, Roman Urdu or English. For example: Main silai aur kadhai karti hoon, 5 saal ka tajurba hai.")
    st.button("Find my skills", type="primary", on_click=analyse, use_container_width=True)
    if st.session_state.empty_warning:
        st.warning("Write a few words about your work first.")
    st.caption("Or try an example")
    for lang, text in EXAMPLES.items():
        st.button(lang, key=f"ex_{lang}", on_click=use_example, args=(text,), use_container_width=True)

    st.divider()
    st.number_input("Years of experience", min_value=0.0, max_value=40.0, step=0.5, key="exp")
    st.slider("Hours you can work per week", 1, 60, key="hours")
    st.checkbox("I own a sewing machine", key="machine")
    st.checkbox("I have a smartphone", key="phone")

# ------------------------------------------------------------------ header
st.title("SkillSpark AI")
st.write("Describe what you can already do. SkillSpark suggests ways to earn from it, what to learn next, and a rough idea of monthly income.")

if not st.session_state.analysed:
    st.info("Start in the sidebar: write a few sentences about your work, then select **Find my skills**. "
            "You can also try one of the examples.")
    st.stop()

profile, rule_notes = pipe.build_profile(
    st.session_state.name, st.session_state.desc, st.session_state.skills, st.session_state.exp,
    st.session_state.hours, st.session_state.machine, st.session_state.phone)

ranked = pipe.recommend(profile, k=len(pipe.opportunities))
opp_ids = [r.opportunity_id for r in ranked]
by_id = {r.opportunity_id: r for r in ranked}
if st.session_state.get("opp") not in opp_ids:
    st.session_state.opp = opp_ids[0]

st.selectbox("Opportunity to explore", opp_ids, key="opp",
             format_func=lambda i: f"{by_id[i].title} ({by_id[i].score:.0f}% match)")
chosen = by_id[st.session_state.opp]
plan = pipe.plan_learning(profile, chosen.opportunity_id)
income = pipe.estimate_income(profile, chosen.opportunity_id)

tab_dash, tab_skills, tab_opps, tab_learn, tab_income = st.tabs(
    ["Dashboard", "My skills", "Opportunities", "Learning path", "Income estimate"])

# ------------------------------------------------------------------ dashboard
with tab_dash:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Skills found", len(profile.skills))
    c2.metric("Best match", f"{ranked[0].score:.0f}%", ranked[0].title, delta_color="off")
    c3.metric("Time to learn for this opportunity", f"{plan.total_hours:g} h" if plan.steps else "Ready now",
              f"{weeks(plan.weeks)} at {STUDY_HOURS_PER_WEEK} h/week" if plan.steps else None, delta_color="off")
    c4.metric("Estimated monthly income", rs(income.monthly_income), f"{rs(income.low)} to {rs(income.high)}", delta_color="off")

    left, right = st.columns(2)
    with left:
        st.subheader("Your skills")
        st.write(", ".join(VOCAB[s]["label_en"] for s in profile.skills) or "No skills selected yet.")
        st.subheader("Top opportunities")
        st.dataframe(pd.DataFrame([{"Opportunity": r.title, "Match %": r.score,
                                    "Missing skills": len(r.missing_skills)} for r in ranked[:5]]), hide_index=True)
    with right:
        st.subheader(f"Next steps for: {chosen.title}")
        if plan.steps:
            for s in plan.steps:
                st.write(f"{s.order}. {VOCAB[s.skill_id]['label_en']} ({s.hours:g} h)")
        else:
            st.success("You already have every skill this opportunity asks for.")
    st.caption("SkillSpark gives guidance and estimates. It does not arrange jobs or guarantee income.")

# ------------------------------------------------------------------ skills
with tab_skills:
    st.subheader("Skills found in your description")
    ex = st.session_state.extraction
    if ex is None or not (ex.matches or ex.negated):
        st.write("No skills were detected automatically. Add them from the list below.")
    else:
        st.caption(f"Language detected: {ex.language.replace('_', ' ')}")
        how = {"exact": "Found in your text", "fuzzy": "Found (spelling matched)", "rule": "Inferred from another skill"}
        st.dataframe(pd.DataFrame([{"Skill": label(m.skill_id), "How found": how[m.method],
                                    "Confidence": f"{m.confidence:.0%}", "Matched text": m.matched_text}
                                   for m in ex.matches]), hide_index=True)
        if ex.negated:
            st.info("You said you do not do: " + ", ".join(VOCAB[m.skill_id]["label_en"] for m in ex.negated))
    for note in rule_notes:
        st.caption(note)
    st.multiselect("Check and correct your skills", SKILL_OPTIONS, key="skills", format_func=label,
                   help="Remove anything that is wrong and add anything we missed. Everything else updates automatically.")

# ------------------------------------------------------------------ opportunities
with tab_opps:
    st.subheader("Opportunities that fit you")
    st.caption("Ranked by K-nearest-neighbour similarity between your profile and what each opportunity needs.")
    for r in ranked[:5]:
        with st.container(border=True):
            st.markdown(f"**{r.title}**  \n{pipe.opportunities.loc[r.opportunity_id, 'description']}")
            st.progress(min(max(r.score / 100, 0.0), 1.0), text=f"{r.score:.0f}% match")
            have = ", ".join(VOCAB[s]["label_en"] for s in r.matched_skills) or "none yet"
            need = ", ".join(VOCAB[s]["label_en"] for s in r.missing_skills) or "nothing"
            st.write(f"**You have:** {have}  \n**You still need:** {need}")
            st.caption(" ".join(r.notes))
            for b in r.blockers:
                st.warning(b)

# ------------------------------------------------------------------ learning path
with tab_learn:
    st.subheader(f"Learning path for: {chosen.title}")
    if not plan.steps:
        st.success("You already have every skill this opportunity asks for.")
    else:
        a, b, c = st.columns(3)
        a.metric("Skills to learn", len(plan.steps))
        b.metric("Estimated effort", f"{plan.total_hours:g} hours")
        c.metric("At your study pace", weeks(plan.weeks), f"{STUDY_HOURS_PER_WEEK} h/week", delta_color="off")
        st.dataframe(pd.DataFrame([{
            "Order": s.order, "Learn": label(s.skill_id), "Hours": s.hours,
            "Needs first": ", ".join(VOCAB[p]["label_en"] for p in s.prerequisites) or "-",
            "Note": s.note} for s in plan.steps]), hide_index=True)

        learn_order = {s.skill_id: s.order for s in plan.steps}
        shown = set(learn_order)
        for s in plan.steps:
            shown.update(p for p in s.prerequisites)
        lines = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];']
        for sid in shown:
            if sid in learn_order:
                lines.append(f'"{sid}" [label="{learn_order[sid]}. {VOCAB[sid]["label_en"]}", fillcolor="#F2C9CC"];')
            else:
                lines.append(f'"{sid}" [label="{VOCAB[sid]["label_en"]}\\n(you have this)", fillcolor="#DDE1F3"];')
        for sid in shown:
            for p in pipe.graph.prereqs(sid):
                if p in shown:
                    lines.append(f'"{p}" -> "{sid}";')
        lines.append("}")
        st.graphviz_chart("\n".join(lines))
        st.caption("Pink = learn in the numbered order. Blue = you already have it.")

        with st.expander("How A* compares with other search methods"):
            rows = [plan.astar] + plan.baselines
            st.dataframe(pd.DataFrame([{"Algorithm": r.algorithm, "Total effort (h)": r.cost_hours,
                                        "States expanded": r.expanded, "States generated": r.generated} for r in rows]),
                         hide_index=True)

# ------------------------------------------------------------------ income
with tab_income:
    st.subheader(f"Income estimate for: {chosen.title}")
    a, b = st.columns(2)
    a.metric("Estimated monthly income", rs(income.monthly_income))
    b.metric("Likely range", f"{rs(income.low)} to {rs(income.high)}")
    st.dataframe(pd.DataFrame([
        {"Factor": "Orders you could complete per month", "Value": f"{income.tasks_per_month:g}"},
        {"Factor": "Average price per order", "Value": rs(income.avg_price)},
        {"Factor": "Monthly material and running costs", "Value": rs(income.monthly_cost)}]), hide_index=True)
    st.write("**What this estimate assumes**")
    for line in income.assumptions:
        st.write(f"- {line}")
    with st.expander("How accurate is the model?"):
        m = pipe.income_model.metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", rs(m["MAE"]))
        m2.metric("RMSE", rs(m["RMSE"]))
        m3.metric("R²", f"{m['R2']:.2f}")
        st.caption(f"Measured on {m['n_test']} held-out sample records. The training data is sample data, so treat this as a demonstration.")
        st.dataframe(pipe.income_model.coefficients().round(2), hide_index=True)

# ------------------------------------------------------------------ save / load
with st.sidebar:
    st.divider()
    if st.button("Save my profile", use_container_width=True):
        db.save_profile(profile)
        st.success("Profile saved.")
    saved = db.list_profiles()
    if saved:
        choice = st.selectbox("Saved profiles", [s[0] for s in saved],
                              format_func=lambda i: next(f"{n} ({t[:10]})" for pid, n, t in saved if pid == i))
        st.button("Load profile", on_click=load_saved, args=(choice,), use_container_width=True)
