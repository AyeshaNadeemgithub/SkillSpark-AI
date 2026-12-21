import altair as alt
import pandas as pd
import streamlit as st

from skillspark import db
from skillspark.config import STUDY_HOURS_PER_WEEK
from skillspark.learning_path import activities_for, fit_deadline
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

for key, default in {"name": "", "desc": "", "exp": 0.0, "hours": 15, "machine": False, "phone": False,
                     "skills": [], "extraction": None, "analysed": False, "empty_warning": False,
                     "last_desc": "", "lang": "English", "pace": STUDY_HOURS_PER_WEEK, "deadline": 0}.items():
    st.session_state.setdefault(key, default)

UR = {
    "About you": "آپ کے بارے میں",
    "Name (optional)": "نام (اختیاری)",
    "What work can you do?": "آپ کون سا کام کر سکتی ہیں؟",
    "Find my skills": "میری مہارتیں تلاش کریں",
    "Or try an example": "یا کوئی مثال آزمائیں",
    "Years of experience": "تجربہ (سال)",
    "Hours you can work per week": "ہفتے میں کام کے گھنٹے",
    "I own a sewing machine": "میرے پاس سلائی مشین ہے",
    "I have a smartphone": "میرے پاس اسمارٹ فون ہے",
    "intro": "بتائیں آپ کیا کام جانتی ہیں۔ اسکل اسپارک بتائے گا کہ اس سے کیسے کمایا جا سکتا ہے، آگے کیا سیکھنا ہے، اور ماہانہ آمدن کا اندازہ۔",
    "Opportunity to explore": "کمائی کا موقع منتخب کریں",
    "Dashboard": "خلاصہ", "My skills": "میری مہارتیں", "Opportunities": "مواقع",
    "Learning path": "سیکھنے کا راستہ", "Income estimate": "آمدن کا اندازہ",
    "Skills found": "مہارتیں ملیں", "Best match": "سب سے بہتر موقع",
    "Time to learn for this opportunity": "اس موقع کے لیے سیکھنے کا وقت",
    "Estimated monthly income": "اندازاً ماہانہ آمدن",
    "Your skills": "آپ کی مہارتیں", "Top opportunities": "بہترین مواقع",
    "Next steps for": "اگلے قدم", "Ready now": "ابھی تیار",
    "No skills selected yet.": "ابھی کوئی مہارت منتخب نہیں۔",
    "all_skills_ok": "اس موقع کے لیے آپ کے پاس تمام مہارتیں موجود ہیں۔",
    "disclaimer": "اسکل اسپارک صرف رہنمائی اور اندازہ دیتا ہے۔ یہ نوکری یا آمدن کی ضمانت نہیں دیتا۔",
    "Learning path for": "سیکھنے کا راستہ",
    "Skills to learn": "سیکھنے والی مہارتیں", "Estimated effort": "کل محنت",
    "At your study pace": "آپ کی رفتار سے",
    "Study hours per week": "ہفتے میں پڑھائی کے گھنٹے",
    "Finish within (weeks, 0 = no limit)": "کتنے ہفتوں میں مکمل کرنا ہے (0 = کوئی حد نہیں)",
    "Download my plan (CSV)": "میرا پلان ڈاؤن لوڈ کریں (CSV)",
    "What to do in each step": "ہر قدم میں کیا کرنا ہے",
    "Opportunities that fit you": "آپ کے لیے موزوں مواقع",
    "You have": "آپ کے پاس ہے", "You still need": "ابھی سیکھنا ہے",
    "Income estimate for": "آمدن کا اندازہ",
    "Likely range (about 8 in 10 cases)": "ممکنہ حد (تقریباً 10 میں سے 8 بار)",
    "Use my own numbers": "اپنے اعداد استعمال کریں",
    "Save my profile": "میری پروفائل محفوظ کریں",
    "Skills found in your description": "آپ کی تحریر میں ملنے والی مہارتیں",
    "Check and correct your skills": "اپنی مہارتیں چیک اور درست کریں",
    "hours": "گھنٹے", "weeks": "ہفتے",
}


def T(text: str) -> str:
    if st.session_state.get("lang") == "اردو":
        return UR.get(text, text)
    return EN.get(text, text)


EN = {
    "intro": "Describe what you can already do. SkillSpark suggests ways to earn from it, what to learn next, "
             "and a rough idea of monthly income.",
    "all_skills_ok": "You already have every skill this opportunity asks for.",
    "disclaimer": "SkillSpark gives guidance and estimates. It does not arrange jobs or guarantee income.",
}


def urdu() -> bool:
    return st.session_state.get("lang") == "اردو"


def name_of(skill_id: str) -> str:
    return VOCAB[skill_id]["label_ur"] if urdu() else VOCAB[skill_id]["label_en"]


def label(skill_id: str) -> str:
    if urdu():
        return VOCAB[skill_id]["label_ur"]
    return f"{VOCAB[skill_id]['label_en']} / {VOCAB[skill_id]['label_ur']}"


def bar(df: pd.DataFrame, cat: str, val: str, horizontal: bool = False, height: int = 260) -> None:
    order = list(df[cat])
    c = alt.Chart(df).mark_bar(color="#2E3A87", cornerRadius=3)
    axis = alt.Axis(labelLimit=320, labelAngle=0) if horizontal else alt.Axis(labelLimit=200, labelAngle=0, labelOverlap=False)
    enc_cat = alt.X(cat, sort=order, title=None, axis=axis) if not horizontal else alt.Y(cat, sort=order, title=None, axis=axis)
    enc_val = alt.Y(val) if not horizontal else alt.X(val)
    st.altair_chart(c.encode(enc_cat, enc_val, tooltip=[cat, val]).properties(height=height), width="stretch")


ACTIVITY_TYPE = {"watch": ("Watch / learn", "دیکھیں / سیکھیں"), "practise": ("Practise", "مشق کریں"),
                 "project": ("Small project", "چھوٹا پروجیکٹ")}


def rs(x: float) -> str:
    return f"Rs {x:,.0f}"


def weeks(w: float) -> str:
    return f"about {w:g} week" + ("" if w == 1 else "s")


def analyse() -> None:
    text = st.session_state.desc.strip()
    st.session_state.empty_warning = not text
    if not text:
        return
    st.session_state.pop("opp", None)
    st.session_state.last_desc = st.session_state.desc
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
                            skills=p.skills, analysed=True, last_desc=p.description,
                            extraction=pipe.analyse_text(p.description) if p.description else None)
    st.session_state.pop("opp", None)


with st.sidebar:
    st.radio("Language / زبان", ["English", "اردو"], key="lang", horizontal=True)
    st.header(T("About you"))
    st.text_input(T("Name (optional)"), key="name")
    st.text_area(T("What work can you do?"), key="desc", height=150,
                 placeholder="Write in Urdu, Roman Urdu or English. For example: Main silai aur kadhai karti hoon, 5 saal ka tajurba hai.")
    st.button(T("Find my skills"), key="find", type="primary", on_click=analyse, width="stretch")
    if st.session_state.empty_warning:
        st.warning("Write a few words about your work first.")
    elif st.session_state.analysed and st.session_state.desc.strip() != st.session_state.last_desc.strip():
        st.info("You changed the text. Select **Find my skills** again to update the results.")
    st.caption(T("Or try an example"))
    for lang, text in EXAMPLES.items():
        st.button(lang, key=f"ex_{lang}", on_click=use_example, args=(text,), width="stretch")

    st.divider()
    st.number_input(T("Years of experience"), min_value=0.0, max_value=40.0, step=0.5, key="exp")
    st.slider(T("Hours you can work per week"), 1, 60, key="hours")
    st.checkbox(T("I own a sewing machine"), key="machine")
    st.checkbox(T("I have a smartphone"), key="phone")

css = """
<style>
@media (max-width: 640px) {
  .block-container {padding-left: 0.8rem; padding-right: 0.8rem; padding-top: 1.5rem;}
  [data-testid="stMetricValue"] {font-size: 1.6rem;}
}
"""
if urdu():
    css += """
.block-container, [data-testid="stSidebar"] {direction: rtl; text-align: right;}
[data-testid="stDataFrame"], [data-testid="stGraphVizChart"], [data-testid="stVegaLiteChart"] {direction: ltr;}
"""
st.markdown(css + "</style>", unsafe_allow_html=True)

st.title("SkillSpark AI")
st.write(T("intro"))

if not st.session_state.analysed:
    st.info("Start in the sidebar: write a few sentences about your work, then select **Find my skills**. "
            "You can also try one of the examples.")
    st.stop()

profile, rule_notes = pipe.build_profile(
    st.session_state.name, st.session_state.desc, st.session_state.skills, st.session_state.exp,
    st.session_state.hours, st.session_state.machine, st.session_state.phone)

if not profile.skills:
    st.warning("No skill was recognised yet, so the matches below are only a rough guess. "
               "Open **My skills** and add what you can do. SkillSpark currently covers tailoring, embroidery, "
               "crafts (beadwork, crochet, handicrafts), mehndi, cooking, and business and phone skills. "
               "Other work, such as beauty parlour or makeup services, is not in the system yet.")

ranked = pipe.recommend(profile, k=len(pipe.opportunities))
opp_ids = [r.opportunity_id for r in ranked]
by_id = {r.opportunity_id: r for r in ranked}
if st.session_state.get("opp") not in opp_ids:
    st.session_state.opp = opp_ids[0]

st.selectbox(T("Opportunity to explore"), opp_ids, key="opp",
             format_func=lambda i: f"{by_id[i].title} ({by_id[i].score:.0f}% match)"
                                   + (" - best match" if i == opp_ids[0] else ""))
chosen = by_id[st.session_state.opp]
plan = pipe.plan_learning(profile, chosen.opportunity_id, st.session_state.pace)
schedule = fit_deadline(plan.total_hours, st.session_state.pace, st.session_state.deadline or None)

default_income = pipe.estimate_income(profile, chosen.opportunity_id)
if st.session_state.get("inc_for") != (chosen.opportunity_id, profile.hours_per_week):
    st.session_state.update(inc_for=(chosen.opportunity_id, profile.hours_per_week),
                            inc_tasks=float(default_income.tasks_per_month), inc_price=float(default_income.avg_price),
                            inc_cost=float(default_income.monthly_cost))
if st.session_state.get("inc_custom"):
    income = pipe.estimate_income(profile, chosen.opportunity_id, st.session_state.inc_tasks,
                                  st.session_state.inc_price, st.session_state.inc_cost)
else:
    income = default_income


def plan_table() -> pd.DataFrame:
    rows = []
    for s in plan.steps:
        for a in activities_for(s.skill_id, s.hours):
            rows.append({"Step": s.order, "Skill": VOCAB[s.skill_id]["label_en"], "Skill (Urdu)": VOCAB[s.skill_id]["label_ur"],
                         "Activity type": ACTIVITY_TYPE[a["type"]][0], "Activity": a["en"], "Activity (Urdu)": a["ur"],
                         "Hours": a["hours"]})
    return pd.DataFrame(rows)


def plan_csv() -> bytes:
    head = pd.DataFrame([
        {"Step": "", "Skill": "Name", "Activity": st.session_state.name or "-"},
        {"Step": "", "Skill": "Opportunity", "Activity": chosen.title},
        {"Step": "", "Skill": "Match", "Activity": f"{chosen.score:.0f}%"},
        {"Step": "", "Skill": "Total learning hours", "Activity": f"{plan.total_hours:g}"},
        {"Step": "", "Skill": "Weeks at your pace", "Activity": f"{schedule['weeks']:g} at {st.session_state.pace} h/week"},
        {"Step": "", "Skill": "Estimated monthly income", "Activity": f"{rs(income.monthly_income)} ({rs(income.low)} to {rs(income.high)})"},
        {"Step": "", "Skill": "", "Activity": ""}])
    columns = ["Step", "Skill", "Skill (Urdu)", "Activity type", "Activity", "Activity (Urdu)", "Hours"]
    table = pd.concat([head, plan_table()], ignore_index=True).reindex(columns=columns)
    return table.to_csv(index=False).encode("utf-8-sig")


tab_dash, tab_skills, tab_opps, tab_learn, tab_income = st.tabs(
    [T("Dashboard"), T("My skills"), T("Opportunities"), T("Learning path"), T("Income estimate")])

with tab_dash:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(T("Skills found"), len(profile.skills))
    c2.metric(T("Best match"), f"{ranked[0].score:.0f}%", ranked[0].title, delta_color="off")
    c3.metric(T("Time to learn for this opportunity"), f"{plan.total_hours:g} h" if plan.steps else T("Ready now"),
              f"{weeks(schedule['weeks'])} at {st.session_state.pace} h/week" if plan.steps else None, delta_color="off")
    c4.metric(T("Estimated monthly income"), rs(income.monthly_income), f"{rs(income.low)} to {rs(income.high)}",
              delta_color="off")
    if chosen.opportunity_id != opp_ids[0]:
        st.caption(f"Showing **{chosen.title}** (your choice above). The best match is **{ranked[0].title}**.")

    left, right = st.columns(2)
    with left:
        st.subheader(T("Your skills"))
        st.write(", ".join(name_of(s) for s in profile.skills) or T("No skills selected yet."))
        st.subheader(T("Top opportunities"))
        st.dataframe(pd.DataFrame([{"Opportunity": r.title, "Match %": round(r.score),
                                    "Missing skills": len(r.missing_skills)} for r in ranked[:5]]), hide_index=True)
    with right:
        st.subheader(f"{T('Next steps for')}: {chosen.title}")
        if plan.steps:
            for s in plan.steps:
                st.markdown(f"**{s.order}.** {name_of(s.skill_id)} ({s.hours:g} h)")
            st.download_button(T("Download my plan (CSV)"), plan_csv(), file_name="skillspark_plan.csv",
                               mime="text/csv", key="dl_dash")
        else:
            st.success(T("all_skills_ok"))
    st.caption(T("disclaimer"))

with tab_skills:
    st.subheader(T("Skills found in your description"))
    ex = st.session_state.extraction
    if ex is None or not (ex.matches or ex.negated or ex.wanted):
        st.write("No skills were detected automatically. Add them from the list below.")
    else:
        st.caption(f"Language detected: {ex.language.replace('_', ' ')}")
        how = {"exact": "Found in your text", "fuzzy": "Found (spelling matched)", "rule": "Inferred from another skill"}
        st.dataframe(pd.DataFrame([{"Skill": label(m.skill_id), "How found": how[m.method],
                                    "Confidence": f"{m.confidence:.0%}", "Matched text": m.matched_text}
                                   for m in ex.matches]), hide_index=True)
        if ex.negated:
            st.info("You said you do not do: " + ", ".join(VOCAB[m.skill_id]["label_en"] for m in ex.negated))
        if ex.wanted:
            st.info("You said you want to learn: " + ", ".join(name_of(m.skill_id) for m in ex.wanted)
                    + ". These are not counted as skills you have. Choose an opportunity that needs them to see a learning path.")
    for note in rule_notes:
        st.caption(note)
    st.multiselect(T("Check and correct your skills"), SKILL_OPTIONS, key="skills", format_func=label,
                   help="Remove anything that is wrong and add anything we missed. Everything else updates automatically.")

with tab_opps:
    st.subheader(T("Opportunities that fit you"))
    st.caption("Ranked by K-nearest-neighbour similarity between your profile and what each opportunity needs.")
    top = pd.DataFrame({"Opportunity": [r.title for r in ranked[:10]], "Match %": [round(r.score, 1) for r in ranked[:10]]})
    bar(top, "Opportunity", "Match %", horizontal=True, height=320)
    with st.expander("How is the match % calculated?"):
        st.markdown(
            "Match % = 100 x (1 - distance). The distance is between 0 (perfect fit) and 1 (no fit) and adds up:\n"
            "- **Skills (55%)**: the share of the job's learning hours you are missing (75%) and the share of your "
            "skills the job does not use (25%). Skills that take longer to learn count more.\n"
            "- **Experience (10%)**, **hours (10%)**: only a shortfall counts, having more is never penalised.\n"
            "- **Sewing machine (15%)**, **smartphone (10%)**: counted only if the job needs one and you do not have it.\n\n"
            "It is a similarity score, not a probability of getting work.")
    for r in ranked[:5]:
        with st.container(border=True):
            st.markdown(f"**{r.title}**  \n{pipe.opportunities.loc[r.opportunity_id, 'description']}")
            st.progress(min(max(r.score / 100, 0.0), 1.0), text=f"{r.score:.0f}% match")
            have = ", ".join(name_of(s) for s in r.matched_skills) or "none yet"
            need = ", ".join(name_of(s) for s in r.missing_skills) or "nothing"
            st.write(f"**{T('You have')}:** {have}  \n**{T('You still need')}:** {need}")
            st.caption(" ".join(r.notes))
            for b in r.blockers:
                st.warning(b)

with tab_learn:
    st.subheader(f"{T('Learning path for')}: {chosen.title}")
    if not plan.steps:
        st.success(T("all_skills_ok"))
    else:
        p1, p2 = st.columns(2)
        p1.slider(T("Study hours per week"), 1, 40, key="pace",
                  help="How many hours a week you can spend learning. The plan in weeks is worked out from this.")
        p2.number_input(T("Finish within (weeks, 0 = no limit)"), min_value=0, max_value=104, step=1, key="deadline")
        a, b, c = st.columns(3)
        a.metric(T("Skills to learn"), len(plan.steps))
        b.metric(T("Estimated effort"), f"{plan.total_hours:g} hours")
        c.metric(T("At your study pace"), weeks(schedule["weeks"]), f"{st.session_state.pace} h/week", delta_color="off")
        if st.session_state.deadline:
            if schedule["feasible"]:
                st.success(f"You can finish within {st.session_state.deadline} weeks at {st.session_state.pace} h/week.")
            else:
                st.error(f"Not possible in {st.session_state.deadline} weeks at {st.session_state.pace} h/week "
                         f"(needs about {weeks(schedule['weeks'])}). To finish in time you would need about "
                         f"{schedule['needed_pace']:g} h/week, or choose an opportunity with fewer missing skills.")
        st.dataframe(pd.DataFrame([{
            "Order": s.order, "Learn": label(s.skill_id), "Hours": s.hours,
            "Needs first": ", ".join(name_of(p) for p in s.prerequisites) or "-",
            "Note": s.note} for s in plan.steps]), hide_index=True)

        st.markdown(f"**{T('What to do in each step')}**")
        for s in plan.steps:
            with st.expander(f"{s.order}. {name_of(s.skill_id)} ({s.hours:g} h)", expanded=s.order == 1):
                for act in activities_for(s.skill_id, s.hours):
                    kind = ACTIVITY_TYPE[act["type"]][1 if urdu() else 0]
                    st.write(f"- **{kind}** ({act['hours']:g} h): {act['ur'] if urdu() else act['en']}")
        st.download_button(T("Download my plan (CSV)"), plan_csv(), file_name="skillspark_plan.csv",
                           mime="text/csv", key="dl_plan")

        hours_chart = pd.DataFrame({"Step": [f"{s.order}. {name_of(s.skill_id)}" for s in plan.steps],
                                    "Learning hours": [s.hours for s in plan.steps]})
        bar(hours_chart, "Step", "Learning hours")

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

with tab_income:
    st.subheader(f"{T('Income estimate for')}: {chosen.title}")
    st.toggle(T("Use my own numbers"), key="inc_custom",
              help="Enter what you really charge, how many orders you get and what you spend.")
    if st.session_state.inc_custom:
        c1, c2, c3 = st.columns(3)
        c1.number_input("Orders per month", min_value=0.0, max_value=2000.0, step=1.0, key="inc_tasks")
        c2.number_input("Price per order (Rs)", min_value=0.0, max_value=1_000_000.0, step=50.0, key="inc_price")
        c3.number_input("Material and running costs per month (Rs)", min_value=0.0, max_value=1_000_000.0,
                        step=100.0, key="inc_cost")
    a, b = st.columns(2)
    a.metric(T("Estimated monthly income"), rs(income.monthly_income))
    b.metric(T("Likely range (about 8 in 10 cases)"), f"{rs(income.low)} to {rs(income.high)}")
    bar(pd.DataFrame({"Value": ["Low", "Estimate", "High"],
                      "Rs per month": [income.low, income.monthly_income, income.high]}), "Value", "Rs per month",
        height=220)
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
        st.caption(f"Measured on {m['n_test']} held-out sample records. The range is ±{m['RANGE_PCT']:.0%} of the "
                   f"estimate and contained the real value in {m['range_coverage']:.0%} of those records. The training "
                   "data is synthetic sample data, so treat this as a demonstration.")
        st.dataframe(pipe.income_model.coefficients().round(2), hide_index=True)

with st.sidebar:
    st.divider()
    if st.button(T("Save my profile"), key="save", width="stretch"):
        uid = db.save_profile(profile)
        db.save_prediction(uid, chosen.opportunity_id, income)
        st.success("Profile and income estimate saved.")
    saved = db.list_profiles()
    if saved:
        choice = st.selectbox("Saved profiles", [s[0] for s in saved],
                              format_func=lambda i: next(f"{n} ({t[:10]})" for pid, n, t in saved if pid == i))
        st.button("Load profile", on_click=load_saved, args=(choice,), width="stretch")
