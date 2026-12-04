# Earnings survey for home-based workers (Module 4)

**Status: not carried out yet.** Until it is, `data/earnings.csv` is fully synthetic, and the report must say so.

**Purpose:** collect 20–40 real records so the income model can be trained and tested on real data, not only on data
from `scripts/generate_earnings.py`.

## How to run it

- Ask tailors, embroiderers and artisans you or your families know: neighbours, relatives, local boutiques' suppliers.
- Read the consent text aloud (Urdu or English) and only continue if the person agrees.
- **Do not write down names, phone numbers, addresses or CNIC.** Give each person a code: R01, R02, ...
- One record per person per type of work. If someone does both alterations and suits, fill in two rows.
- Ask about a **normal recent month**, not the best month before Eid.
- Write down the answer as given, even if it seems odd. Cleaning happens later in `prepare_data()`.

### Consent (read aloud)

> We are students of [university name] doing a class project about income from home-based work. We will ask about
> 8 questions about your work, for example how many hours you work and what you charge. We will not write your
> name or phone number. You can skip any question or stop at any time. The answers are only used for our project.
> Do you agree?

> ہم [یونیورسٹی] کے طالب علم ہیں اور گھر سے کیے جانے والے کام کی آمدنی پر ایک کلاس پراجیکٹ کر رہے ہیں۔ ہم آپ کے کام کے
> بارے میں تقریباً 8 سوال پوچھیں گے۔ آپ کا نام یا فون نمبر نہیں لکھا جائے گا۔ آپ کوئی بھی سوال چھوڑ سکتی ہیں یا کسی بھی
> وقت رک سکتی ہیں۔ کیا آپ راضی ہیں؟

## Questions

| # | Question (English) | Question (Roman Urdu) | Column in the CSV |
|---|---|---|---|
| 1 | What kind of work do you do from home? | Aap ghar se kaunsa kaam karti hain? | `opportunity_id`: pick the closest O01–O30 from `data/opportunities.csv` |
| 2 | How many years have you done this work? | Yeh kaam kitne saal se kar rahi hain? | `experience_years` |
| 3 | In a normal week, how many hours do you spend on it? | Aam hafte mein kitne ghante lagate hain? | `hours_per_week` |
| 4 | In a normal month, how many orders or pieces do you finish? | Aam mahine mein kitne order / piece mukammal karti hain? | `tasks_per_month` |
| 5 | What do you usually charge for one order or piece? | Ek order / piece ke kitne paise leti hain? | `avg_price_pkr` |
| 6 | What do you spend in a month on materials, thread, electricity, delivery etc.? | Mahine ka kharcha kitna hota hai (dhaaga, kapra, bijli, delivery)? | `monthly_cost_pkr` |
| 7 | After those costs, how much do you keep in a normal month? | Kharcha nikaal kar mahine mein kitna bachta hai? | `monthly_income_pkr` |
| 8 | Do you have a sewing machine / a smartphone you use for work? | Kaam ke liye silai machine / smartphone hai? | notes only |

Check while you are with the person: question 7 should be roughly `orders x price - costs`. If it is very different, ask
again kindly; people often forget costs or count a busy month.

## Entering the data

Copy `docs/earnings_real_template.csv` to `data/earnings_real.csv` and add one line per record. Keep the same columns
as `earnings.csv`, so the existing code can read it.

## After collecting

1. Run the model trained on synthetic data on the real rows and report MAE / R² (how wrong is the synthetic model?).
2. Train on real data only (use cross-validation, there are few rows) and on real + synthetic, and compare all three.
3. Compare the real `tasks_per_month` with capacity (`hours_per_week x 4.3 / hours_per_task`) to check whether
   `ORDER_UTILISATION = 0.65` in `skillspark/config.py` is realistic, and correct the opportunity prices in
   `data/opportunities.csv` if the real prices are clearly different.
4. In the report, describe who was asked, how many people, where, and when, and that the sample is small and not random.
