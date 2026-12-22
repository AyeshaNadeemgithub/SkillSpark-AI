# Task brief: Urooj Zeeshan
**Role:** Intelligent search (A* learning pathways) and the Streamlit dashboard
**Branch:** `urooj/astar-ui`

## Your files
`skillspark/learning_path.py`, `data/skill_graph.json`, `app.py`, `.streamlit/config.toml`,
`evaluation/eval_astar.py`, `tests/test_astar.py` (add `tests/test_app.py`).

## What already works
- **Module 3:** the skill graph is a NetworkX DiGraph (edge A -> B = A is a prerequisite of B, each node has learning hours).
  A* searches over *sets of learned skills*. Learning a skill is 20% cheaper if the user knows a related skill, so the order of learning matters.
  The heuristic is the sum of the cheapest possible cost of each remaining skill. It is **admissible and consistent**, so A* returns an optimal plan.
  Baselines: uniform-cost search (h = 0) and BFS (ignores cost).
  Current results over 169 user/opportunity cases: 100% valid paths, A* cost equals the optimum every time, A* expands about 5 states vs about 16 for the baselines.
- **Dashboard:** five tabs (Dashboard, My skills, Opportunities, Learning path, Income estimate), skill correction, Urdu/Roman Urdu/English examples, save/load profiles in SQLite.

## Your tasks, in order
**A. Understand it (first)**
1. Run the app (`streamlit run app.py`), `python -m pytest -q` and `python -m evaluation.eval_astar`. Read `learning_path.py` fully.
2. Prepare a 5-minute explanation with a hand-drawn trace of A* on a small example: state, successors, g, h, f, and why the heuristic never overestimates.

**B. Module 3 - A***
3. **Review and extend the skill graph:** check every prerequisite and learning-hours value for realism (ask a tailor or look at local vocational course outlines).
   Add nodes where you see gaps. `tests/test_data.py` checks that graph and vocabulary stay in sync, so add the matching vocabulary entry for every new skill (coordinate with Ayesha).
4. **Learning activities as nodes** (the proposal says "skills or learning activities"): add a resource or activity type per skill (e.g. watch a tutorial, practise a small project) and show it in the plan.
5. **Heuristic experiment:** compare h = 0, a simple count of missing skills, and our heuristic. Add a larger synthetic graph (50-100 skills) to show where A* really beats uniform-cost search.
   Put the table and a chart in the report. Be honest that on the 24-skill graph the gain is small in absolute terms.
6. **Personalise the cost:** make learning cheaper for users with more experience, or add a "finish within N weeks" constraint and report when it is impossible.

**C. Dashboard**
7. Polish the UI: Urdu labels and right-to-left text where it helps, a language toggle for labels (English / Urdu), clear empty and error states, phone-friendly layout.
8. Add a "download my plan" button (CSV or PDF) and one chart per module (e.g. match scores, learning hours, income range).
9. Keep `app.py` thin: only layout and calls to `SkillSparkPipeline`. Logic belongs in `skillspark/`.
10. Write `tests/test_app.py` using `streamlit.testing.v1.AppTest` (the examples in the sidebar are a good starting point).

**D. Demo preparation**
11. Prepare three personas (a tailor, an embroiderer, a crafts seller) with screenshots for the report and a 5-minute live demo script that runs offline.

## Definition of done
- [x] Activities shown in the plan (`data/learning_activities.json`, 2 per skill, English + Urdu)
- [ ] Skill graph reviewed by a tailor or a vocational course outline: **not done**. The graph was read through
      and no prerequisite looked wrong, but the hours are still our own estimates. No nodes added (mehndi and
      beauty would need new vocabulary, opportunities and earnings data from Ayesha and Hadia)
- [x] Heuristic comparison table and chart (`evaluation/eval_heuristics.py`, `evaluation/results/astar_heuristics.*`);
      validity and cost results from `eval_astar.py`
- [x] Personalised plan: study pace slider and "finish within N weeks" check (`fit_deadline`)
- [x] Polished dashboard: English/Urdu toggle with right-to-left layout, download plan (CSV), one chart per module,
      phone-friendly spacing, clear empty/unknown-skill states; 2 dashboard bugs fixed (BUG-13, BUG-14)
- [x] `tests/test_app.py` extended (10 app tests), 7 new A* tests; demo script with 3 personas (`docs/DEMO_Urooj.md`)
- [ ] `python -m pytest -q` passes (115 passed, 1 xfailed); commits on branch `urooj/astar-ui`: pull request still to open and merge

## Status, 21 Dec 2026
Viva notes with the A* hand trace and the heuristic results: `docs/VIVA_Urooj.md`.

## Questions you should be able to answer in the viva
- What is a state, an action and the goal here? What does the path cost mean?
- Why is the heuristic admissible? Why does that guarantee an optimal plan?
- What does A* do better than uniform-cost search, and what does it do no better than BFS?
- Why do we search over sets of skills instead of a single skill? How big can that state space get?
- What are the limitations of a predefined prerequisite graph?
