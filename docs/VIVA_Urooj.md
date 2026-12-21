# Viva notes: Urooj Zeeshan (Module 3 A* learning path + Streamlit dashboard)

Read this together with `skillspark/learning_path.py`. Every number below can be re-created with the commands at the end.

## 1. The problem in one paragraph

A user has some skills. The opportunity she chose needs other skills. Some of those need prerequisites first
(you cannot stitch a full suit before you can use a machine and cut a pattern). We want the **cheapest order
of learning** in hours. That is a shortest-path problem, so we use A*.

## 2. Problem formulation (say this first)

| Part | In SkillSpark |
|---|---|
| Graph | NetworkX `DiGraph`. Node = skill, with `hours`. Edge A -> B = "A is a prerequisite of B" (`data/skill_graph.json`, 26 skills) |
| State | The **set** of skills learned so far on this plan (a `frozenset`) |
| Start | Empty set (only what the user already knows) |
| Action | Learn one skill whose prerequisites are all known |
| Step cost | Hours of that skill. **20% cheaper** if the user already knows a *related* skill (hand embroidery -> machine embroidery), so the order matters |
| Goal | Every required skill, and every missing prerequisite, is learned |
| Path cost g | Total learning hours so far |
| Heuristic h | Sum of the cheapest possible cost of every skill still to learn |

**Why a set and not a single skill?** The cost of a skill depends on *what you already know* (the discount),
and the goal is "all of these skills", not "reach one node". A single node cannot hold that information.
The state space can grow to 2^n for n needed skills, which is why a good heuristic matters.

## 3. Why the heuristic is admissible and consistent

- Every skill still to learn **must** be learned, and it can never cost less than its cheapest possible cost
  (with the discount only if a related skill can be known by then). So the sum can never be more than the
  real remaining cost: **admissible** (never overestimates).
- Learning skill s costs at least `floor[s]`, and h drops by exactly `floor[s]`. So h(n) <= cost(n, n') + h(n'):
  **consistent**. Consistent + admissible -> A* returns an **optimal** plan and never re-expands a state.

## 4. Hand trace (draw this on the board)

User knows nothing. Opportunity O13 *Pattern cutting service* needs `pattern_cutting`, which needs `measurements`
(8 h) and `fabric_knowledge` (10 h). `pattern_cutting` itself is 25 h. No related-skill discounts apply.

| Step | Pop from frontier | g | h | f = g + h | New states pushed |
|---|---|---|---|---|---|
| 1 | {} | 0 | 43 | 43 | {fabric} g=10 h=33 f=43; {measure} g=8 h=35 f=43 |
| 2 | {fabric} (tie on f, smaller h first) | 10 | 33 | 43 | {fabric, measure} g=18 h=25 f=43 |
| 3 | {fabric, measure} | 18 | 25 | 43 | {fabric, measure, pattern} g=43 h=0 f=43 |
| 4 | {fabric, measure, pattern} = **goal** | 43 | 0 | 43 | stop |

4 states expanded, total 43 h. This is exactly what the app shows for "Pattern cutting service" (A* expands 4, UCS 5).
`pattern_cutting` is never offered before both prerequisites are in the state, so the plan is always valid.

## 5. Heuristic experiment (my evaluation)

Command: `python -m evaluation.eval_heuristics`. File: `evaluation/results/astar_heuristics.md` and `.png`.

| Setting | UCS (h=0) expanded | A* count h | A* sum h (ours) | BFS optimal |
|---|---|---|---|---|
| Real graph, 26 skills, 1,002 cases | 14.3 | 13.9 | **4.9** | 95% |
| Synthetic, 60 skills, 40 cases | 108.8 | 108.1 | **18.2** | 85% |
| Synthetic, 100 skills, 40 cases | 135.4 | 135.0 | **15.0** | 80% |

All three heuristics are admissible, so all give the optimal cost in 100% of cases. Valid paths: 100% for all.

What to say honestly:
- On our real 26-skill graph the gain is **small in absolute terms**: about 10 fewer states, well under 1 ms.
- On the bigger synthetic graphs our heuristic expands **about 6 to 9 times fewer states** than uniform-cost search.
- The "count" heuristic (remaining skills x cheapest skill) is admissible but **almost useless**, because one
  cheap skill makes the bound very low. A more informed heuristic = less search.
- BFS ignores hours. It finds the plan with the fewest steps, not the fewest hours, so it is wrong in 5-20% of cases.

## 6. Personalisation (my addition)

- **Study pace:** the user chooses how many hours a week she can study (slider). Weeks = hours / pace.
- **Deadline:** "finish within N weeks". `fit_deadline()` says if that is possible. If not, it says how many
  hours a week would be needed, so the user can change pace or pick an easier opportunity.
- **Learning activities:** each step lists what to actually do (watch / practise / small project) in English and
  Urdu, with the hours split between them (`data/learning_activities.json`). This covers the proposal's
  "nodes represent skills **or learning activities**".

## 7. Dashboard changes (my part)

| Change | Why |
|---|---|
| Opportunity resets to the best match after every new "Find my skills" | Bug found in manual testing: the old choice stayed selected and the dashboard looked wrong |
| Clear warning when no skill is recognised (for example mehndi) | Before, the app silently showed 45% matches that meant nothing |
| "You changed the text" hint | Results were for the old text until the button was pressed again |
| English / Urdu toggle with right-to-left layout | Users are Urdu speakers |
| Download my plan (CSV, opens in Excel with Urdu) | User can keep the plan |
| One chart per module: match %, learning hours per step, income range | Easier to read than tables |
| Phone-friendly spacing | Most users will open it on a phone |
| 6 new app tests + 7 new A* tests | Every bug fixed has a test |

## 8. Viva questions and short answers

- **State, action, goal, path cost?** See section 2.
- **Why is h admissible?** Every remaining skill must be learned and costs at least its floor. Sum of floors <= real cost.
- **Why does admissible guarantee optimal?** A* pops the goal only when its f = g is <= f of every other frontier
  node, and f never overestimates, so no cheaper path can still be waiting in the frontier.
- **A* vs uniform-cost?** Same optimal answer; A* looks at far fewer states because h points towards the goal.
- **A* vs BFS?** BFS is not better at anything that matters here: it ignores hours, so it can give a longer plan.
- **How big can the state space get?** Up to 2^n subsets of the n needed skills (prerequisites cut this down).
- **Limits of a predefined graph?** The hours and prerequisites are our estimates, not measured. Real learners
  differ. The graph has not been checked by a tailoring teacher yet. Skills outside the graph (beauty parlour, makeup) are not covered.

## 9. Commands

```
python -m pytest -q                      # 115 passed, 1 xfailed (BUG-12)
python -m evaluation.eval_astar          # validity, optimality, A* vs UCS vs BFS on 1,002 cases
python -m evaluation.eval_heuristics     # heuristic experiment, writes the table and chart
streamlit run app.py
```
