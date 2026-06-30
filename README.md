# Bank Loan Approval Strategy — Validation Dashboard

An interactive Streamlit app that validates a **proposed risk-based loan approval
policy** against a bank's **legacy approval policy**, using a synthetic-but-realistic
applicant dataset built specifically to support this validation.

## Business problem

A bank's legacy loan-approval policy leans almost entirely on a crude loan-to-income
check and is applied inconsistently across regions/branches. Before rolling out a new,
transparent risk-based policy (built on credit score + debt-to-income tiers), the bank
wants to validate — on data, not guesswork — whether the new policy would:
- reduce default risk,
- correct regional inconsistency in adjudication, and
- still be financially sound (approval volume vs. expected credit loss).

## Why the data is synthetic

A fair test of "what would happen under a different policy" requires knowing the *true*
default risk of applicants the bank currently **rejects** — information no real dataset
can ever contain, because rejected applicants never get a loan to repay or default on.
`generate_data.py` builds every applicant with a hidden ground-truth default probability
(`TRUE_DEFAULT_PROB`) driven by realistic factors (credit score, debt-to-income,
employment stability, dependents, etc.), so the **Strategy Simulator** tab can run a fair,
apples-to-apples comparison of both policies on the *same population*.

The legacy policy embedded in the data is deliberately blunt and regionally inconsistent
— mirroring a common real-world scenario this kind of project is meant to catch.

## What's inside

| Tab | Objective |
|-----|-----------|
| 📌 Business Context | The problem statement, why synthetic data, headline metrics, schema |
| 🧹 Data Cleaning | Documented, reproducible cleaning + feature-engineering pipeline (duplicates, missing-as-zero income, invalid ages, text normalisation, banding) |
| 📊 Descriptive | Distributions, segment-level approval rates, loan-purpose mix |
| 🔍 Diagnostic | Correlation heatmap, χ² + Cramér's V tests, region risk-vs-rejection deep dive, point-biserial correlation with default |
| ⚖️ Strategy Simulator | Adjustable thresholds for the proposed policy; head-to-head comparison of approval rate, expected default rate, and projected profit vs. the legacy policy |
| 📋 Findings | Written summary, caveats, and recommended next steps |

## Data

`bank_loan_applicants.csv` — ~3,200 synthetic loan applications, regenerable any time
with `python generate_data.py` (seeded, so it's reproducible). Columns include applicant
demographics, financials (income, credit score, debt-to-income), loan request details,
the legacy policy's decision and observed outcome, and the synthetic ground-truth default
probability used purely for simulation/validation.

You can also upload your own CSV with the same schema from the sidebar.

## Run locally

```bash
pip install -r requirements.txt
python generate_data.py        # regenerates bank_loan_applicants.csv (optional, already included)
streamlit run app.py
```

Then open the URL it prints (default http://localhost:8501).

## Deploy free on Streamlit Community Cloud

1. **Create a GitHub repo** and push these files (keep them in the repo root):
   ```
   app.py
   generate_data.py
   requirements.txt
   bank_loan_applicants.csv
   README.md
   ```
   ```bash
   git init
   git add app.py generate_data.py requirements.txt bank_loan_applicants.csv README.md .gitignore
   git commit -m "Bank loan approval strategy validation dashboard"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. Go to **https://share.streamlit.io**, sign in with GitHub.
3. **New app** → pick your repo, branch `main`, main file `app.py` → **Deploy**.
4. First build installs `requirements.txt` (a couple of minutes), then your dashboard is
   live at a shareable `*.streamlit.app` URL.

> Keeping `bank_loan_applicants.csv` in the repo makes the deployed app work out of the
> box. If you'd rather not commit data, delete it and rely on the sidebar uploader — but
> then the app needs a file uploaded before it renders charts.

## Method notes (for your report / auditability)

- **Income = 0 is treated as missing**, not a real zero. A binary `INCOME_MISSING_FLAG`
  is added; the value is median-imputed.
- **REGION case variants are merged** (`east zone` / `EAST ZONE` → `East Zone`).
- **Invalid ages** (negative, zero, or implausibly large) are corrected to the column
  median.
- **Exact duplicate rows** are dropped.
- **Banding:** income quartiles, standard-style credit bands, and age bands are added for
  readable cross-tabulation and charting.
- **Association tests:** χ² + Cramér's V for categorical drivers of the legacy decision;
  Pearson correlation for numeric features against true default risk; point-biserial
  correlation for numeric features against the binary legacy-default outcome.
- **Strategy Simulator assumptions** (interest rate, loss-given-default) are sidebar
  sliders — replace with real treasury/risk figures before presenting to stakeholders.
- All numbers recompute live from the loaded data; nothing in the app is hard-coded.

## Caveats

This is a **synthetic** dataset designed to mirror realistic relationships for the
purpose of demonstrating an end-to-end strategy-validation pipeline. Absolute figures
(incomes, loan sizes, default rates) are illustrative, not drawn from a real bank's
books. Before any real policy change, the same pipeline should be re-run on real,
anonymised applicant data, and `TRUE_DEFAULT_PROB` should be replaced with a calibrated
model trained on actual historical outcomes.
