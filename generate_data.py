"""
generate_data.py
-----------------
Generates a SYNTHETIC bank-loan-applicant dataset used to validate a proposed
risk-based loan approval strategy against the bank's current ("legacy") policy.

Why synthetic, and why this design:
  - We need a dataset where the TRUE underlying default risk of every
    applicant is known (even those the legacy policy would reject), so we can
    run a fair head-to-head simulation of "legacy policy" vs "proposed
    risk-based policy" on the SAME population. That counterfactual knowledge
    is only available because we control the data-generating process.
  - Realistic correlations are deliberately baked in (credit score, DTI,
    income stability -> default risk) so descriptive/diagnostic EDA on this
    data produces genuine, explainable signal rather than pure noise.
  - The legacy policy is deliberately "blunt" (relies heavily on loan-to-income
    ratio and has a regional inconsistency) to mirror a realistic business
    problem: a bank suspects its current approval process is mis-calibrated
    and wants to validate whether a transparent, risk-based policy would
    perform better before rolling it out.

Output: bank_loan_applicants.csv
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 3200

# ---------------------------------------------------------------------------
# 1. Demographics / application attributes
# ---------------------------------------------------------------------------
applicant_id = [f"APP{100000+i}" for i in range(N)]

age = np.clip(RNG.normal(38, 11, N), 21, 70).round().astype(int)
gender = RNG.choice(["Male", "Female"], N, p=[0.56, 0.44])

regions = ["North Zone", "South Zone", "East Zone", "West Zone", "Central Zone"]
region = RNG.choice(regions, N, p=[0.22, 0.24, 0.16, 0.23, 0.15])

employment_type = RNG.choice(
    ["Salaried", "Self-Employed", "Business Owner", "Contract/Freelance"],
    N, p=[0.50, 0.22, 0.16, 0.12]
)

employment_length_years = np.clip(
    RNG.gamma(shape=2.2, scale=3.2, size=N), 0, 35
).round(1)
# fresh applicants correlate weakly with younger age
employment_length_years = np.minimum(employment_length_years, np.maximum(age - 21, 0.2))

education = RNG.choice(
    ["High School", "Bachelor's", "Master's", "Doctorate"],
    N, p=[0.28, 0.46, 0.21, 0.05]
)

dependents = RNG.poisson(1.1, N)
dependents = np.clip(dependents, 0, 6)

# ---------------------------------------------------------------------------
# 2. Financials  (income, debt, credit score) with realistic relationships
# ---------------------------------------------------------------------------
edu_income_bump = pd.Series(education).map(
    {"High School": 0.0, "Bachelor's": 0.18, "Master's": 0.38, "Doctorate": 0.55}
).values
emp_income_bump = pd.Series(employment_type).map(
    {"Salaried": 0.10, "Self-Employed": 0.04, "Business Owner": 0.20, "Contract/Freelance": -0.08}
).values

base_income_log = 10.7 + edu_income_bump + emp_income_bump + 0.012 * employment_length_years
annual_income = np.exp(RNG.normal(base_income_log, 0.42, N))
annual_income = np.clip(annual_income, 9000, 950000).round(-2)

# Credit score: improves with income, employment length, age (maturity);
# hurt by high dependents and freelance/contract instability. Plus noise.
credit_raw = (
    580
    + 0.00022 * annual_income
    + 4.6 * employment_length_years
    + 1.1 * age
    - 9.0 * dependents
    + np.where(employment_type == "Contract/Freelance", -28, 0)
    + np.where(employment_type == "Business Owner", -8, 0)
    + RNG.normal(0, 45, N)
)
credit_score = np.clip(credit_raw, 300, 850).round().astype(int)

# Existing monthly debt obligations, loosely tied to income (lifestyle inflation)
existing_monthly_debt = np.clip(
    (annual_income / 12) * RNG.uniform(0.02, 0.30, N) + RNG.normal(0, 150, N), 0, None
).round(-1)

# ---------------------------------------------------------------------------
# 3. Loan request details
# ---------------------------------------------------------------------------
loan_purpose = RNG.choice(
    ["Home", "Auto", "Personal", "Education", "Business Expansion"],
    N, p=[0.27, 0.21, 0.24, 0.13, 0.15]
)
purpose_mult = pd.Series(loan_purpose).map(
    {"Home": 4.2, "Auto": 0.9, "Personal": 0.35, "Education": 0.6, "Business Expansion": 1.6}
).values
loan_amount_requested = np.clip(
    (annual_income * purpose_mult / 12) * RNG.uniform(0.5, 1.6, N), 3000, 1_200_000
).round(-2)

loan_term_months = RNG.choice([12, 24, 36, 60, 84, 120, 180, 240, 360],
                               N, p=[0.06,0.10,0.14,0.18,0.13,0.13,0.10,0.08,0.08])

monthly_installment_est = loan_amount_requested / loan_term_months * 1.06  # rough incl. interest

# Debt-to-Income ratio (monthly debt incl. new loan / monthly income)
monthly_income = annual_income / 12
debt_to_income_ratio = np.clip(
    (existing_monthly_debt + monthly_installment_est) / monthly_income, 0.01, 3.5
).round(3)

# ---------------------------------------------------------------------------
# 4. TRUE latent default probability (ground truth the bank does NOT directly
#    observe — drives realistic correlations for diagnostics)
# ---------------------------------------------------------------------------
logit = (
    -2.05
    - 0.0072 * (credit_score - 650)
    + 3.1 * (debt_to_income_ratio - 0.30)
    - 0.05 * employment_length_years
    - 0.000003 * annual_income
    + 0.10 * dependents
    + np.where(employment_type == "Contract/Freelance", 0.35, 0)
    + np.where(loan_purpose == "Business Expansion", 0.18, 0)
    + RNG.normal(0, 0.6, N)
)
true_default_prob = 1 / (1 + np.exp(-logit))
true_default_prob = np.clip(true_default_prob, 0.005, 0.95)

# ---------------------------------------------------------------------------
# 5. LEGACY (current) policy — blunt rule + regional inconsistency.
#    This is the business problem: legacy policy leans almost entirely on
#    loan-to-income, ignores credit score / DTI nuance, and is applied
#    inconsistently by region/branch (the "process is mis-calibrated" issue
#    the bank wants to validate / fix).
# ---------------------------------------------------------------------------
loan_to_income = loan_amount_requested / annual_income
region_leniency = pd.Series(region).map(
    {"North Zone": 0.00, "South Zone": -0.18, "East Zone": 0.22,
     "West Zone": -0.05, "Central Zone": 0.10}
).values  # negative = stricter, positive = more lenient

legacy_reject_score = (
    1.7 * loan_to_income
    - 0.0009 * (credit_score - 600)
    + region_leniency
    + RNG.normal(0, 0.35, N)
)
legacy_decision = np.where(legacy_reject_score > 0.55, "Rejected", "Approved")

# Observed outcome ONLY exists for legacy-approved loans (rejected applicants
# never get a chance to repay/default under legacy policy)
observed_outcome = np.array(["N/A (Not Approved)"] * N, dtype=object)
approved_mask = legacy_decision == "Approved"
draws = RNG.uniform(0, 1, N)
observed_outcome[approved_mask] = np.where(
    draws[approved_mask] < true_default_prob[approved_mask], "Default", "Repaid"
)

# ---------------------------------------------------------------------------
# 6. Proposed risk-based policy decision (transparent, rule-based on the
#    factors that actually drive risk — credit score + DTI tiers).
#    NOTE: the dashboard's "Strategy Simulator" tab recomputes this live with
#    sidebar-adjustable thresholds; this column is just a default reference.
# ---------------------------------------------------------------------------
proposed_decision = np.where(
    (credit_score >= 660) & (debt_to_income_ratio <= 0.45), "Approved",
    np.where((credit_score >= 600) & (debt_to_income_ratio <= 0.35), "Approved", "Rejected")
)

# ---------------------------------------------------------------------------
# 7. A few realistic data-quality issues to clean in the Feature Engineering tab
# ---------------------------------------------------------------------------
df = pd.DataFrame({
    "APPLICANT_ID": applicant_id,
    "AGE": age,
    "GENDER": gender,
    "REGION": region,
    "EMPLOYMENT_TYPE": employment_type,
    "EMPLOYMENT_LENGTH_YEARS": employment_length_years,
    "EDUCATION": education,
    "DEPENDENTS": dependents,
    "ANNUAL_INCOME": annual_income,
    "EXISTING_MONTHLY_DEBT": existing_monthly_debt,
    "CREDIT_SCORE": credit_score,
    "LOAN_PURPOSE": loan_purpose,
    "LOAN_AMOUNT_REQUESTED": loan_amount_requested,
    "LOAN_TERM_MONTHS": loan_term_months,
    "DEBT_TO_INCOME_RATIO": debt_to_income_ratio,
    "LEGACY_DECISION": legacy_decision,
    "LEGACY_OUTCOME": observed_outcome,
    "TRUE_DEFAULT_PROB": true_default_prob.round(4),  # ground truth, synthetic-only
})

# inject messiness: case inconsistency in REGION, a few missing incomes (coded 0),
# duplicate rows, stray whitespace in EMPLOYMENT_TYPE, a few out-of-range ages
messy = df.copy()
case_flip_idx = RNG.choice(N, 180, replace=False)
messy.loc[case_flip_idx, "REGION"] = messy.loc[case_flip_idx, "REGION"].str.upper()

zero_income_idx = RNG.choice(N, 60, replace=False)
messy.loc[zero_income_idx, "ANNUAL_INCOME"] = 0

ws_idx = RNG.choice(N, 90, replace=False)
messy.loc[ws_idx, "EMPLOYMENT_TYPE"] = " " + messy.loc[ws_idx, "EMPLOYMENT_TYPE"] + "  "

dup_rows = messy.sample(35, random_state=1)
messy = pd.concat([messy, dup_rows], ignore_index=True)

bad_age_idx = RNG.choice(len(messy), 12, replace=False)
messy.loc[bad_age_idx, "AGE"] = RNG.choice([-1, 0, 130, 999], 12)

messy.to_csv("bank_loan_applicants.csv", index=False)
print(f"Wrote bank_loan_applicants.csv with {len(messy)} rows (incl. injected messiness)")
print(messy["LEGACY_DECISION"].value_counts())
print("Legacy default rate among approved:",
      (messy.loc[messy.LEGACY_DECISION=='Approved','LEGACY_OUTCOME']=='Default').mean().round(3))
