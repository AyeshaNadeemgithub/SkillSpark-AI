# Code guide: har file kya karti hai (Roman Urdu)

Code mein comments nahi hain, is liye har file ki samajh yahan likhi hai. Upar se neeche parhein: data kahan se
aata hai, phir char AI modules, phir app.

## Pura flow ek nazar mein

```
user ka text
   │
   ▼
nlp_skills.py   → skills, tajurba (saal), hafte ke ghante, "seekhna chahti hai" wali skills
   │
   ▼
pipeline.build_profile → UserProfile (skills + tajurba + ghante + machine + phone)
   │
   ├──► recommender.py   (KNN)        → har opportunity ka match %, kya hai, kya chahiye
   │
   ├──► learning_path.py (A*)         → chuni hui opportunity ke liye seekhne ki tarteeb
   │
   └──► income.py        (Regression) → mahana aamdani ka andaza aur range
   │
   ▼
app.py (Streamlit) sab kuch 5 tabs mein dikhata hai, db.py profile save karta hai
```

---

## `skillspark/config.py`
Saari settings ek jagah. Folder ke raste (`DATA_DIR`, `DB_PATH`), NLP ka fuzzy threshold, KNN ke weights
(`KNN_WEIGHTS`, total 1 hona chahiye), `KNN_MISSING_SHARE` (skill distance mein "kami" ka hissa),
`STUDY_HOURS_PER_WEEK` (default 8) aur income ke assumptions (`ORDER_UTILISATION = 0.65`).
Koi number badalna ho to yahin badlein, module ke andar nahi.

## `skillspark/schema.py`
Modules ke darmiyan "contract". Ye dataclasses hain:
- `SkillMatch`: ek mili hui skill, kis text se mili, confidence, aur kaise mili (`exact`, `fuzzy`, `rule`)
- `ExtractionResult`: NLP ka nateeja: zaban, skills, inkar wali skills (`negated`), seekhne wali skills (`wanted`), saal, ghante
- `UserProfile`: user ki poori profile
- `Recommendation`: ek opportunity ka score, matched/missing skills, notes, blockers
- `PathStep`, `SearchStats`, `LearningPlan`: A* ka plan aur search ke numbers
- `IncomeEstimate`: aamdani, low/high range, aur assumptions

Field ka naam badalna ho to poori team ko batayein, kyunki sab modules inhi par chalte hain.

## `skillspark/data_loader.py`
`data/` folder se files parhta hai: `load_vocab()` (skills aur synonyms), `load_graph_spec()` (prerequisite graph),
`load_activities()` (har skill ki activities), `load_opportunities()` (CSV, `required_skills` ko list bana deta hai).
`lru_cache` ki wajah se file sirf ek dafa parhi jati hai.

## `skillspark/nlp_skills.py`: Module 1 (NLP + rules)
1. **`normalize_text`**: Urdu ke mukhtalif huroof ko ek jaisa karta hai (ي → ی, ك → ک), Urdu digits ko 0-9 banata
   hai, punctuation hatata hai, aur Roman Urdu ki spelling ka "key" banata hai (`_roman_key`): kadhai/kadai/kaddhai
   sab "kadai" ban jate hain (dh → d, double letters ek). Us se pehle `ROMAN_VARIANTS` aam spellings ko ek karta hai:
   kai/ky/kay → ke, hy → hai, houn/hon → hoon, mai → main, kapry/kapray → kapre, tajarba → tajurba.
2. **`SkillExtractor.__init__`**: vocabulary ke har synonym ko normalise karke `phrase_to_skill` dictionary banata hai.
3. **`extract`**: text ke 4, 3, 2, 1 lafzon ke tukde (n-grams) dekhta hai, lambe pehle. Har tukda pehle exact
   milaya jata hai, phir fuzzy (lafz ba lafz, taake "main silai" ko "machine silai" na samjhe).
   - **Inkar**: Urdu mein "nahi" skill ke baad aata hai, English mein "not/never" pehle.
   - **Seekhna chahti hai**: "seekhna/سیکھنا" skill ke baad, ya "learn/learning" pehle ho to skill `wanted` mein jati hai, `matches` mein nahi.
   - **Customer**: "for tailors" mein tailor gahak hai, skill nahi (`_is_customer_context`).
   - **Online selling rule**: "bechti" ke qareeb "Instagram/WhatsApp" ho to `online_selling`.
   - **Rules** (`_apply_rules`): suit ki silai aati hai to basic silai bhi aati hai (`implies`).
4. **`extract_numbers`**: "5 saal", "paanch saal", "پانچ سال", "five years" → tajurba. "4 ghante roz" → 4 × 6 = 24 ghante hafta.
   "teen" aur "ten" normalise hone ke baad ek jaise ho jate hain, is liye zaban dekh kar faisla hota hai.
5. **`detect_language`**: Urdu huroof gin kar ya Roman Urdu ke aam lafz (hai, karti, silai...) dekh kar.
6. **`apply_resource_rules`**: silai aati hai aur machine hai to "machine stitching" bhi.

## `skillspark/recommender.py`: Module 2 (KNN)
- Har opportunity aur user ko ek hi shakal ka vector banaya jata hai: `[har skill 0/1 | tajurba | ghante | machine | phone]`.
- **`_distance`** (asymmetric, jaan boojh kar): zyada tajurba, zyada ghante ya extra machine ki **saza nahi**, kami ki saza hai.
  Skill ka hissa: `missing_share` (0.75) × "zaroori skills ke ghante jo user ke paas nahi" + 0.25 × "user ki skills jo is kaam mein use nahi hotin".
  Har skill ka wazan us ke seekhne ke ghante hain (bridal wear 60 h, measurements 8 h).
- sklearn ka `NearestNeighbors` (brute force) is distance se sab opportunities ko qareeb se door tarteeb deta hai.
- **Score** = 100 × (1 − distance). `_explain` batata hai kya hai, kya chahiye, aur kya rukawat hai (machine/phone).

## `skillspark/learning_path.py`: Module 3 (A*)
- **Graph**: node = skill (ghante ke saath), edge A → B = "B se pehle A seekhna zaroori".
- **State** = ab tak seekhi hui skills ka set. **Action** = aisi skill seekhna jis ke prerequisites aa chuke hon.
  **Cost** = ghante, 20% kam agar koi related skill aati ho.
- **Heuristic** `h` = baqi har skill ki kam se kam mumkin cost ka total. Ye kabhi zyada andaza nahi lagata (admissible),
  is liye A* hamesha sab se sasta plan deta hai.
- `search(..., "astar" | "astar_count" | "ucs" | "bfs")`: chaaron tareeqe ek hi function mein, comparison ke liye.
- `plan()`: A* chala kar steps banata hai aur UCS/BFS ke numbers saath deta hai.
- `activities_for()`: har step ke ghante activities (dekhein / practice / project) mein baant deta hai.
- `fit_deadline()`: "N hafton mein" mumkin hai ya nahi, aur nahi to kitne ghante hafta chahiye.
- `is_valid_plan()`: evaluation mein check karta hai ke koi prerequisite toota to nahi.

## `skillspark/income.py`: Module 4 (Linear Regression)
- `prepare_data()`: missing values, duplicates, outliers ki safai (har step ki ginti report hoti hai).
- `add_features()`: `revenue_est = orders × qeemat` aur `rev_x_exp = revenue_est × tajurba` banata hai.
- Model ke 3 features (`FEATURES`): `revenue_est`, `rev_x_exp`, `monthly_cost_pkr`. Ye set feature selection ke baad chuna gaya
  (`evaluation/results/model_comparison.md`), kyunki ghante aur orders aapas mein bohat milte hain (multicollinearity).
- `IncomeModel(...)` banate hi training ho jati hai: 80/20 split, LinearRegression, MAE/MSE/RMSE/R², 5-fold cross validation.
- `validate_inputs()`: manfi ya bemaani numbers rok deta hai.
- Range: training ke out-of-fold errors ka 80th percentile (abhi ±16.8%), har estimate ke hisaab se chhoti/bari.
- `load_or_train()`: `models/income_model.pkl` load karta hai. `earnings.csv` badli ho (hash alag) to dobara train karta hai.
- `estimate()`: user aur opportunity se orders nikalta hai (ghante × 4.3 ÷ har kaam ke ghante × 0.65) ya user ke apne numbers leta hai.

## `skillspark/pipeline.py`
App aur evaluations sirf isi class se baat karte hain: `analyse_text` → `build_profile` → `recommend` →
`plan_learning` → `estimate_income`. Module badle to app ko pata bhi na chale.

## `skillspark/db.py`
SQLite (`skillspark.db`, khud ban jata hai). 5 tables: `users`, `user_skills`, `opportunities`, `learning_activities`,
`predictions`. `save_profile`, `list_profiles`, `load_profile`, `save_prediction`. Phone number ya address save nahi hota.

## `app.py`: Streamlit dashboard
- **Sidebar**: zaban (English/اردو), naam, text, "Find my skills", 3 misaalein, tajurba, ghante, machine, phone, save/load.
- `analyse()`: NLP chalata hai, skills aur numbers bharta hai, aur chuni hui opportunity reset karta hai (BUG-13).
- `T()` aur `UR`: labels ka Urdu tarjuma; Urdu mein CSS se right-to-left.
- **Tabs**: Dashboard (4 metrics, top 5, agle qadam, download), My skills (kya mila, kaise, seekhna chahti hai, durust karein),
  Opportunities (chart + har card), Learning path (pace, deadline, table, activities, graph, chart, A* vs UCS vs BFS),
  Income estimate (apne numbers, range chart, assumptions, model ki accuracy).
- `bar()`: altair chart jo tarteeb ko alphabetical nahi karta. `plan_csv()`: download wali CSV (Excel mein Urdu ke saath).

## `data/`
| File | Kya hai |
|---|---|
| `skills_vocab.json` | 26 skills, har ek ke English, Roman Urdu, Urdu synonyms, aur `implies` |
| `skill_graph.json` | har skill ke ghante, prerequisites, related skills |
| `learning_activities.json` | har skill ki 2 activities (English + Urdu) aur ghanton ka hissa |
| `opportunities.csv` | 32 kamai ke mauqe: zaroori skills, tajurba, ghante, machine/phone, qeemat, kharcha |
| `earnings.csv` | 1,536 **synthetic** rows, `scripts/generate_earnings.py` se bani |
| `users_sample.csv` | 33 sample users aur un ke relevant mauqe (KNN evaluation ke liye) |
| `nlp_labeled.csv`, `nlp_heldout.csv`, `nlp_test.csv` | NLP ke dev, dev-2 aur test sets |

## `evaluation/`
| Script | Kya napta hai |
|---|---|
| `eval_nlp.py` | Precision, recall, F1, har zaban ke liye, teeno sets par |
| `nlp_error_analysis.py` | Test set ki ghaltiyan wajah ke hisaab se |
| `eval_knn.py` | P@3, R-precision; cosine, Jaccard, most popular, random se muqabla; sign test |
| `tune_knn.py` | 18 weight settings, 22 users par tune, 11 par test |
| `eval_astar.py` | 1,002 cases: valid, optimal, A* vs UCS vs BFS |
| `eval_heuristics.py` | 3 heuristics, asli aur 60/100-skill synthetic graphs |
| `eval_income.py`, `income_analysis.py` | MAE, MSE, R², model comparison, plots |
| `eval_performance.py` | Har module ki raftaar |

Nateeje `evaluation/results/` mein save hote hain.

## `tests/`
`python -m pytest -q` → 116 tests (115 pass, 1 jaan boojh kar fail: BUG-12). Har theek kiye gaye bug ka ek test hai.
