# Viva preparation: Hadia (Module 4 Income Estimation, datasets, testing)

Numbers are from `python -m evaluation.income_analysis` and `python -m evaluation.eval_income` on 4 Dec 2026.
Re-run them before the viva in case the data changes. Read `skillspark/income.py` and
`scripts/generate_earnings.py` yourself once; the examiner may point at a line and ask what it does.

---

## Part 1: 5-minute explanation (say it in your own words)

**1. The problem (30 s).** A user picks an earning opportunity, such as ladies' suit tailoring. We want to tell her
roughly how much she could earn per month, as a range and never as a promise.

**2. The data (1 min).** `data/earnings.csv` has 1,440 rows, about 48 for each of the 30 opportunities. Each row is
one worker-month: opportunity, years of experience, hours per week, tasks per month, monthly costs, average price,
and the target, monthly net income in PKR. **It is synthetic.** `generate_earnings.py` creates it from assumed
prices and costs, because no real dataset exists and we have not done a survey yet (`docs/SURVEY_earnings.md` is ready).

**3. Preparation (45 s).** `prepare_data()` in `income.py`:
- drops rows with no target
- fills missing inputs
- removes impossible values, such as negative hours
- drops duplicates
- flags outliers with the IQR rule
- one-hot encodes the opportunity category

On this data it changed nothing except flagging a few outliers, which is expected for generated data and will matter
for real survey data.

**4. Features (1 min).**
- `revenue_est = tasks_per_month x avg_price_pkr`. Income is roughly revenue minus costs, and a linear model cannot
  multiply two inputs by itself, so we give it the product.
- `rev_x_exp = revenue_est x experience_years`. Experienced workers charge more, so experience works through revenue.
- `monthly_cost_pkr`.

The final model uses only these 3 features.

**5. Training and evaluation (1 min).**
- 80/20 train/test split, plus 5-fold cross-validation.
- Compared 7 feature sets x 3 models (LinearRegression, Ridge, Lasso). With only the 5 raw inputs, R² is 0.54; with
  the engineered features it is 0.96. Ridge and Lasso give the same results here, because there are few features and
  plenty of rows.
- Hold-out results: **MAE Rs 2,259, RMSE Rs 3,458, R² 0.970**, 5-fold CV R² 0.960. The baseline that always predicts
  the mean has MAE Rs 14,287.
- Group CV, where whole opportunities are held out, still gives R² 0.958, so it also works for opportunity types the
  model never saw.

**6. The honest limitation (30 s).** The coefficients come out at about 1.00 x revenue, -0.98 x cost and 0.0298 x
revenue x experience. That is almost exactly the generator's own formula (3% per year of experience). So the high R²
proves the pipeline works, **not** that real incomes are this predictable. Real data would give a much lower R².

**7. In the app (15 s).** The estimate is shown with an 80% range of ±17.5%, taken from the 80th percentile of
out-of-fold relative errors. On test rows the true value falls inside the range 82.3% of the time.

---

## Part 2: Viva questions with answers

**What is the target, and what are the features? Why did we add `revenue_est`?**
The target is `monthly_income_pkr`. The features are `revenue_est`, `rev_x_exp` and `monthly_cost_pkr`. Income
depends on tasks *times* price, and linear regression only adds weighted inputs, so it cannot learn a product unless
we compute it. Adding it raised CV R² from 0.54 to 0.95.

**What do MAE, MSE and R² each tell us?**
- MAE is the average size of the error in rupees (Rs 2,259), the easiest to explain to a user.
- MSE is the average squared error. It punishes big errors more, and it is what linear regression minimises. RMSE
  (Rs 3,458) is its square root, back in rupees.
- R² is the share of the variation in income that the model explains (0.97 means 97%). It has no unit, and 0 means
  "no better than predicting the mean".

**Why can R² be high while the model is still wrong for real people?**
We train and test on data from the same generator, so the model just learns the generator's formula back. Real
incomes depend on things that are not in the data: seasons like Eid and weddings, customers who don't pay, family
duties, location. Also, R² is an average; a single person can still be off by a lot.

**Why is the `hours_per_week` coefficient negative? Is that a bug?**
It is not a bug; it is multicollinearity. Hours are strongly correlated with `revenue_est` (r = 0.68 in the
correlation matrix), because more hours mean more tasks and so more revenue. When both are in the model, it can
split the effect between them in many ways, so the sign of `hours_per_week` is unstable. In the old model it was
negative; after the data was extended to 30 opportunities it is +12.4 (VIF 2.17). That sign flip itself shows it
cannot be interpreted on its own. The final model leaves hours out; their effect comes through `revenue_est`.

**What is the difference between the 80% range and a guarantee?**
The range is where the true income fell for about 80% of similar *test* rows, 82.3% here. One in five people will
fall outside it, and it only holds if the real world looks like our data. A guarantee would mean every user earns
that amount. The app says "estimate", and the proposal excludes income guarantees.

**What is the risk of training and testing on data from the same generator?**
The test only checks whether the model can recover the formula we wrote, so the score is optimistic. Any wrong
assumption in the generator, such as prices or the 0.65 utilisation, is copied into the model and stays invisible.
Only real data can reveal it.

**Why Linear Regression and not something more powerful?**
The proposal requires it. It is explainable: each coefficient has a meaning in rupees. And with good features it
already fits well. Ridge and Lasso (regularised linear models) gave no improvement.

**Which opportunities have the largest errors?**
Home-baked cakes (O26, MAE Rs 4,146), cushion covers (O21) and boutique bookkeeping (O30). They have higher incomes
and costs, so the errors in rupees are larger. As a percentage of income, all opportunities are around 8–13%.

**What does `ORDER_UTILISATION = 0.65` mean?**
It is the assumption that a worker gets paid orders for 65% of the time she has available. It turns hours into
expected tasks for a new user. It has not been checked against real data; the survey would check it (question 4 vs
capacity).

---

## Part 3: What changed on 4 Dec 2026 (be ready to explain)

These were done with an AI assistant. Say so if asked; the proposal asks for honesty about contributions.

- `opportunities.csv`: 17 → **30** opportunities (O18–O30). They use only existing skill IDs; `test_data.py` checks this.
  Prices are estimates, not survey data.
- `users_sample.csv`: 13 → **32** users. The relevant opportunities for S14–S32, and the new O18–O30 labels added to
  S01–S13, were **drafted by the AI from skill coverage and must still be reviewed by the team** (Ayesha + Hadia).
  Change any you disagree with and re-run `python -m evaluation.eval_knn`.
- `earnings.csv` regenerated: 1,440 rows.
- KNN results changed: R-precision 0.880 vs 0.798 for cosine, now significant (p = 0.021). Caution: the AI-drafted
  labels use skill coverage, which is also what the KNN uses, so this may overstate the gain.
- New open bug **BUG-12**: the bridal worker now gets "School uniform stitching" first and "Bridal wear" second.
  Changing the KNN weights fixed it, but made the 32-user results worse, so it was left for Ayesha to decide.
- The real survey was **not** done. `docs/SURVEY_earnings.md` and `docs/earnings_real_template.csv` are ready for it.
