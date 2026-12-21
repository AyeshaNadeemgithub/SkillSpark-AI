# Live demo script (about 5 minutes, runs offline)

Start before the demo: `streamlit run app.py`. Close other tabs. Keep the sidebar open.
Take a screenshot at each step marked 📸 for the report.

## Persona 1: Rubina, home tailor (Roman Urdu), about 2 minutes

Paste into "What work can you do?" and select **Find my skills**:

> Main ghar par ladies suit ki silai karti hoon aur naap bhi khud leti hoon. 6 saal ka tajurba hai, roz 4 ghante kaam karti hoon.

Say and show:
1. **Dashboard** 📸: 3 skills found, 6 years and 24 h/week were read from the text. Best match is School uniform stitching.
2. **My skills**: how each skill was found (exact, spelling match, inferred). Remove one skill and show that everything updates.
3. **Opportunities** 📸: the chart, then one card: what she has, what she still needs, and why (KNN, Module 2).
4. Choose **Ladies suit tailoring orders** at the top. **Learning path** 📸: the order of learning, the graph, the
   activities for step 1, then open "How A* compares" (Module 3).
5. Set **Finish within** to 2 weeks: the app says it is not possible and how many hours a week she would need. Set it back to 0.
6. **Download my plan (CSV)** and open it in Excel.
7. **Income estimate** 📸: estimate, range, and what the estimate assumes. Turn on "Use my own numbers" and change the price (Module 4).

## Persona 2: Shazia, embroiderer (Urdu script), about 1.5 minutes

> میں ہاتھ سے کڑھائی کرتی ہوں اور دوپٹوں پر موتیوں کا کام بھی کرتی ہوں۔ ۸ سال کا تجربہ ہے۔

1. Switch **Language** to **اردو** 📸: labels and layout turn right-to-left.
2. Best match: Embroidered necklines (gala work), 92%. Learning path is short.
3. Switch back to English.

## Persona 3: Nadia, crafts seller (English), about 1 minute

> I crochet baby caps and make beaded jewellery at home. I want to sell them on Instagram. 3 years of experience.

1. 4 skills found, best match Crochet baby items sold online. 📸
2. Learning path: product photography needs smartphone basics first (prerequisite order).

## If asked "what about other work?" (30 seconds)

Type `mai mehndi lagati houn 10 saal ka tajarba hy`: mehndi is recognised and the two mehndi opportunities come first.
Then type `mai parlour mein makeup karti houn`: the app says clearly that no skill was recognised and which kinds of
work are covered. This is an honest limitation (future work), not a crash.

## Backup

If the app does not start, show the screenshots and run `python -m evaluation.eval_heuristics` in the terminal.
