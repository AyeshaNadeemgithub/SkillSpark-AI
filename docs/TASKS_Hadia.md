# Task brief: Hadia Ishtiaq
**Role:** Machine learning (income estimation), datasets, data preprocessing, system testing
**Branch:** `hadia/income-data`

## Your files
`skillspark/income.py`, `scripts/generate_earnings.py`, `data/earnings.csv`, `data/opportunities.csv`, `data/users_sample.csv`,
`evaluation/eval_income.py`, `tests/test_income.py`, `tests/test_data.py`.

## What already works
- **Module 4:** `LinearRegression` predicting monthly net income (PKR) from hours/week, experience, tasks/month, monthly costs,
  average price and an engineered feature `revenue_est = tasks x price`. 80/20 split. Test results: **MAE about 2,800 PKR, RMSE about 4,500, R² about 0.95**,
  5-fold CV R² about 0.94. The app turns this into an estimate with an 80% range (prediction +/- 1.28 RMSE).
- **Datasets:** 15 opportunities, 720 synthetic earnings records, 12 sample users.

**Important:** `earnings.csv` is **synthetic**. The model recovers the pattern we put into the generator, so the high R² mostly shows the pipeline works,
not that the real world is this predictable. Improving this honestly is your most valuable task.

## Your tasks, in order
**A. Understand it (first)**
1. Run `python -m pytest -q` and `python -m evaluation.eval_income`. Read `income.py` and `generate_earnings.py` fully.
2. Prepare a 5-minute explanation: features, target, train/test split, MAE vs MSE vs R², and what the coefficients mean.

**B. Real data**
3. **Collect real data.** Survey 20-40 home-based tailors/artisans (with consent, anonymous): price per item, hours per week, orders per month, material costs, years of experience.
   Save as `data/earnings_real.csv` with the same columns as `earnings.csv`. Never store names or phone numbers.
4. Retrain on real data (or real + synthetic) and report both results. If you cannot collect data, say clearly in the report that the data is synthetic.
5. **Check the opportunity data** (`opportunities.csv`): are prices, hours per task and costs realistic locally? Correct them, and add 10-15 more opportunities
   (use only skill ids that exist in the vocabulary; `test_data.py` checks this).

**C. Preprocessing and modelling (the proposal's "data preprocessing and feature engineering")**
6. Add a `prepare_data()` function in `income.py`: missing values, duplicates, outlier check, encoding of the categorical `opportunity_id` / category. Document each step.
7. **Feature selection and model comparison:** try feature subsets; add an interaction such as `revenue_est x experience_years`; compare plain `LinearRegression` with `Ridge` and `Lasso` (still linear models); use cross-validation.
8. **Explain the odd coefficient:** `hours_per_week` is negative because it is strongly correlated with `tasks_per_month` (multicollinearity). Show a correlation matrix and explain it.
9. **Residual plot and error by opportunity** for the report: where is the model worst?
10. **Sensitivity analysis:** how does the estimate change with hours and experience? Check that `ORDER_UTILISATION = 0.65` is reasonable against your survey.

**D. Testing (shared responsibility)**
11. Write 10 end-to-end test scenarios (3 Urdu, 3 Roman Urdu, 3 English, 1 empty/invalid input) with expected outcomes. Add them to `tests/` and keep a bug list.
12. Help Ayesha extend `users_sample.csv` to 30+ users with human-judged relevant opportunities.

## Definition of done
- [x] Real (or clearly labelled synthetic) data, with a short data-collection description: synthetic, labelled everywhere; survey plan in `docs/SURVEY_earnings.md` (survey itself **not done**)
- [x] Model comparison table (features and models) with MAE, MSE, R² and cross-validation
- [x] Correlation matrix, residual plot, sensitivity plot for the report
- [x] 10 scenario tests + bug list; `python -m pytest -q` passes (90 passed, 1 expected failure BUG-12)
- [ ] Commits on your branch, merged by pull request: pushed to branch `hadia/income-data`; pull request into `main` still to open and merge

## Questions you should be able to answer in the viva
- What is the target, and what are the features? Why did we add `revenue_est`?
- What do MAE, MSE and R² each tell us? Why can R² be high while the model is still wrong for real people?
- Why is the `hours_per_week` coefficient negative? Is that a bug?
- What is the difference between the 80% range in the app and a guarantee?
- What is the risk of training and testing on data that came from the same generator?

## Status, 21 Dec 2026
- Earnings data regenerated after mehndi opportunities O31, O32 were added (1,536 synthetic rows, 32 opportunities).
  Test results: MAE Rs 2,894, RMSE Rs 4,850, R² 0.958, 5-fold CV R² 0.961; 80% range ±16.8%, covers 76.3% of test rows.
- Still not possible without people: the real survey (task 3) and a local price check (task 5).

## Status, 4 Dec 2026
- Task 5: 13 opportunities added (O18–O30, 30 in total). Prices still need a local check.
- Task 12: users extended to 32. Labels for S14–S32 were drafted by the AI assistant and **need team review**.
- Viva notes: `docs/VIVA_Hadia.md`.
