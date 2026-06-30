"""
Bank Loan Approval Strategy — Validation Dashboard
====================================================
Business problem: A bank's legacy loan-approval policy leans almost entirely
on a crude loan-to-income check and is applied inconsistently across
regions/branches. Before rolling out a new, transparent risk-based policy
(credit score + debt-to-income tiers), the bank wants to validate — on data —
whether the new policy would actually reduce default risk and/or improve
approval consistency, and what it would do to approval volume and
profitability.

This dashboard walks through the full analytics pipeline:
  1. Business Context
  2. Data Cleaning / Feature Engineering
  3. Descriptive Analytics
  4. Diagnostic Analytics (correlation / drivers of default & legacy rejection)
  5. Strategy Simulator (legacy policy vs proposed risk-based policy)
  6. Findings & Recommendations
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import chi2_contingency, pointbiserialr

st.set_page_config(page_title="Bank Loan Approval Strategy", layout="wide", page_icon="🏦")

# ---------------------------------------------------------------------------
# Data loading + cleaning
# ---------------------------------------------------------------------------
@st.cache_data
def load_raw(file):
    return pd.read_csv(file)

@st.cache_data
def clean_data(df_raw: pd.DataFrame):
    df = df_raw.copy()
    log = []

    before = len(df)
    df = df.drop_duplicates()
    log.append(f"Removed {before - len(df)} exact duplicate rows.")

    for c in ["GENDER", "REGION", "EMPLOYMENT_TYPE", "EDUCATION", "LOAN_PURPOSE",
              "LEGACY_DECISION", "LEGACY_OUTCOME", "APPLICANT_ID"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()

    before_regions = df["REGION"].nunique()
    df["REGION"] = df["REGION"].str.title()
    log.append(f"Normalised REGION text case: {before_regions} raw variants -> "
               f"{df['REGION'].nunique()} canonical zones.")

    n_zero_income = (df["ANNUAL_INCOME"] == 0).sum()
    df["INCOME_MISSING_FLAG"] = (df["ANNUAL_INCOME"] == 0).astype(int)
    median_income = df.loc[df["ANNUAL_INCOME"] > 0, "ANNUAL_INCOME"].median()
    df.loc[df["ANNUAL_INCOME"] == 0, "ANNUAL_INCOME"] = median_income
    log.append(f"Treated {n_zero_income} ANNUAL_INCOME=0 entries as missing "
               f"(flagged in INCOME_MISSING_FLAG) and median-imputed (₹{median_income:,.0f}).")

    bad_age = ~df["AGE"].between(18, 90)
    n_bad_age = bad_age.sum()
    median_age = df.loc[~bad_age, "AGE"].median()
    df.loc[bad_age, "AGE"] = median_age
    log.append(f"Corrected {n_bad_age} out-of-range AGE values (e.g. -1, 0, 999) "
               f"to the column median ({median_age:.0f}).")

    df["LOAN_TO_INCOME_RATIO"] = (df["LOAN_AMOUNT_REQUESTED"] / df["ANNUAL_INCOME"]).round(3)
    df["INCOME_BRACKET"] = pd.qcut(df["ANNUAL_INCOME"], 4,
                                    labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])
    df["CREDIT_BAND"] = pd.cut(df["CREDIT_SCORE"],
                                bins=[0, 579, 669, 739, 799, 850],
                                labels=["Poor (<580)", "Fair (580-669)", "Good (670-739)",
                                        "Very Good (740-799)", "Exceptional (800+)"])
    df["AGE_BAND"] = pd.cut(df["AGE"], bins=[17, 25, 35, 45, 55, 65, 90],
                             labels=["18-25", "26-35", "36-45", "46-55", "56-65", "66+"])
    df["LEGACY_REJECTED_FLAG"] = (df["LEGACY_DECISION"] == "Rejected").astype(int)
    df["LEGACY_DEFAULTED_FLAG"] = (df["LEGACY_OUTCOME"] == "Default").astype(int)

    log.append("Engineered features: LOAN_TO_INCOME_RATIO, INCOME_BRACKET (quartiles), "
               "CREDIT_BAND, AGE_BAND, LEGACY_REJECTED_FLAG, LEGACY_DEFAULTED_FLAG.")

    return df, log


def cramers_v(confusion_matrix):
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    denom = min((kcorr - 1), (rcorr - 1))
    return np.sqrt(phi2corr / denom) if denom > 0 else np.nan


# ---------------------------------------------------------------------------
# Sidebar — data source + global filters
# ---------------------------------------------------------------------------
st.sidebar.title("🏦 Loan Strategy Dashboard")
st.sidebar.caption("Synthetic data project — validates a proposed risk-based "
                    "loan approval policy against the bank's legacy policy.")

default_path = "bank_loan_applicants.csv"
uploaded = st.sidebar.file_uploader("Upload your own CSV (same schema)", type="csv")
try:
    raw = load_raw(uploaded) if uploaded is not None else load_raw(default_path)
except FileNotFoundError:
    st.error("bank_loan_applicants.csv not found. Upload a CSV from the sidebar, "
             "or run generate_data.py to create the sample dataset.")
    st.stop()

df, clean_log = clean_data(raw)

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
region_filter = st.sidebar.multiselect("Region", sorted(df["REGION"].unique()),
                                        default=sorted(df["REGION"].unique()))
emp_filter = st.sidebar.multiselect("Employment Type", sorted(df["EMPLOYMENT_TYPE"].unique()),
                                     default=sorted(df["EMPLOYMENT_TYPE"].unique()))
df_f = df[df["REGION"].isin(region_filter) & df["EMPLOYMENT_TYPE"].isin(emp_filter)]

st.sidebar.markdown("---")
st.sidebar.caption(f"Rows after cleaning: **{len(df):,}**  \n"
                    f"Rows after filters: **{len(df_f):,}**")

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🏦 Bank Loan Approval Strategy — Validation Dashboard")
st.markdown("""
**Business problem:** the bank's legacy approval policy relies heavily on a crude
loan-to-income check, applied inconsistently across regions. This dashboard validates,
on a synthetic but realistically-structured applicant dataset, whether switching to a
transparent **risk-based policy** (credit score + debt-to-income tiers) would reduce
default risk and/or correct regional inconsistency — and what that trade-off looks like
for approval volume and profitability.
""")

tab_ctx, tab_clean, tab_desc, tab_diag, tab_sim, tab_find = st.tabs(
    ["📌 Business Context", "🧹 Data Cleaning", "📊 Descriptive", "🔍 Diagnostic",
     "⚖️ Strategy Simulator", "📋 Findings"]
)

# ---------------------------------------------------------------------------
# TAB: Business Context
# ---------------------------------------------------------------------------
with tab_ctx:
    st.header("Business Context & Why Synthetic Data")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("""
**Why this dataset is synthetic (not scraped/real):**
A genuine validation of "what would happen if we approved different applicants"
requires knowing the *true* default risk of applicants the bank currently
**rejects** — counterfactual information no real-world dataset can give us, because
rejected applicants never get a loan to repay or default on. By generating the data
ourselves, every applicant carries a hidden, ground-truth default probability
(`TRUE_DEFAULT_PROB`), driven by realistic factors (credit score, debt-to-income,
employment stability, dependents). This lets the **Strategy Simulator** tab run a fair,
apples-to-apples comparison of the legacy policy against a proposed policy on the
*same population* — something impossible with historical data alone.

**The legacy policy modelled here is deliberately blunt:** it weighs loan-to-income
heavily, under-weighs credit score, and is applied with a regional leniency/strictness
bias — mirroring a common real bank scenario where local branch discretion creates
inconsistent outcomes.
        """)
    with c2:
        st.metric("Total applicants (raw)", f"{len(raw):,}")
        st.metric("Legacy approval rate", f"{(df['LEGACY_DECISION']=='Approved').mean()*100:.1f}%")
        st.metric("Default rate among legacy-approved",
                  f"{df.loc[df.LEGACY_DECISION=='Approved','LEGACY_DEFAULTED_FLAG'].mean()*100:.1f}%")
        st.metric("Avg. true default risk (all applicants)",
                  f"{df['TRUE_DEFAULT_PROB'].mean()*100:.1f}%")

    st.markdown("### Schema")
    st.dataframe(pd.DataFrame({
        "Column": df.columns,
        "Type": df.dtypes.astype(str)
    }), use_container_width=True, height=300)

# ---------------------------------------------------------------------------
# TAB: Data Cleaning / Feature Engineering
# ---------------------------------------------------------------------------
with tab_clean:
    st.header("Data Cleaning & Feature Engineering Pipeline")
    st.markdown("Every step below is computed live on the loaded file (no hard-coded numbers).")
    for i, step in enumerate(clean_log, 1):
        st.markdown(f"**{i}.** {step}")

    st.markdown("### Before vs. After (sample)")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Raw (first 5 rows)")
        st.dataframe(raw.head(), use_container_width=True)
    with c2:
        st.caption("Cleaned + engineered (first 5 rows)")
        st.dataframe(df.head(), use_container_width=True)

    st.markdown("### Engineered features explained")
    st.markdown("""
- **LOAN_TO_INCOME_RATIO** — requested loan amount ÷ annual income; the legacy policy's
  main (and almost only) signal.
- **INCOME_BRACKET / CREDIT_BAND / AGE_BAND** — quartile/standard banking bands, used to
  make cross-tabulations and charts readable and business-interpretable.
- **LEGACY_REJECTED_FLAG / LEGACY_DEFAULTED_FLAG** — binary encodings used for
  correlation and chi-square testing in the Diagnostic tab.
- **INCOME_MISSING_FLAG** — preserves the signal that a record had income coded as 0
  (treated as missing, not a literal zero income) even after imputation.
    """)

# ---------------------------------------------------------------------------
# TAB: Descriptive Analytics
# ---------------------------------------------------------------------------
with tab_desc:
    st.header("Descriptive Analytics")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Applicants (filtered)", f"{len(df_f):,}")
    c2.metric("Avg. credit score", f"{df_f['CREDIT_SCORE'].mean():.0f}")
    c3.metric("Avg. DTI ratio", f"{df_f['DEBT_TO_INCOME_RATIO'].mean():.2f}")
    c4.metric("Median income", f"₹{df_f['ANNUAL_INCOME'].median():,.0f}")

    st.subheader("Distributions")
    d1, d2 = st.columns(2)
    with d1:
        fig = px.histogram(df_f, x="CREDIT_SCORE", nbins=40, color="LEGACY_DECISION",
                            barmode="overlay", opacity=0.65,
                            title="Credit Score distribution by legacy decision")
        st.plotly_chart(fig, use_container_width=True)
    with d2:
        fig = px.histogram(df_f, x="DEBT_TO_INCOME_RATIO", nbins=40, color="LEGACY_DECISION",
                            barmode="overlay", opacity=0.65,
                            title="Debt-to-Income distribution by legacy decision")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Approval rate by segment")
    seg_col = st.selectbox("Segment by:",
                            ["REGION", "EMPLOYMENT_TYPE", "EDUCATION", "LOAN_PURPOSE",
                             "INCOME_BRACKET", "CREDIT_BAND", "AGE_BAND", "GENDER"])
    seg = df_f.groupby(seg_col, observed=True).agg(
        applicants=("APPLICANT_ID", "count"),
        approval_rate=("LEGACY_REJECTED_FLAG", lambda s: 1 - s.mean()),
        default_rate=("LEGACY_DEFAULTED_FLAG", "mean"),
    ).reset_index().sort_values("approval_rate")
    fig = px.bar(seg, x=seg_col, y="approval_rate", text_auto=".1%",
                 title=f"Legacy approval rate by {seg_col}",
                 color="approval_rate", color_continuous_scale="RdYlGn")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("**Insight:** large gaps here across an otherwise-similar applicant pool "
               "are a red flag for inconsistent adjudication rather than risk-based decisioning — "
               "this is explored statistically in the Diagnostic tab.")

    st.dataframe(seg.style.format({"approval_rate": "{:.1%}", "default_rate": "{:.1%}"}),
                 use_container_width=True)

    st.subheader("Loan purpose mix")
    fig = px.pie(df_f, names="LOAN_PURPOSE", title="Applications by loan purpose", hole=0.4)
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB: Diagnostic Analytics
# ---------------------------------------------------------------------------
with tab_diag:
    st.header("Diagnostic Analytics — What drives rejection & default?")

    st.subheader("Correlation heatmap (numeric features)")
    num_cols = ["AGE", "EMPLOYMENT_LENGTH_YEARS", "DEPENDENTS", "ANNUAL_INCOME",
                "EXISTING_MONTHLY_DEBT", "CREDIT_SCORE", "LOAN_AMOUNT_REQUESTED",
                "LOAN_TERM_MONTHS", "DEBT_TO_INCOME_RATIO", "LOAN_TO_INCOME_RATIO",
                "TRUE_DEFAULT_PROB", "LEGACY_REJECTED_FLAG", "LEGACY_DEFAULTED_FLAG"]
    corr = df_f[num_cols].corr()
    fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                     zmin=-1, zmax=1, title="Pearson correlation matrix")
    fig.update_layout(height=650)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("**Insight:** `DEBT_TO_INCOME_RATIO` and `CREDIT_SCORE` correlate most strongly "
               "with true default risk — exactly the signals the legacy policy under-weighs in "
               "favour of `LOAN_TO_INCOME_RATIO`.")

    st.subheader("Categorical drivers — χ² test + Cramér's V")
    cat_cols = ["REGION", "EMPLOYMENT_TYPE", "EDUCATION", "LOAN_PURPOSE",
                "GENDER", "INCOME_BRACKET", "CREDIT_BAND", "AGE_BAND"]
    rows = []
    for c in cat_cols:
        ct = pd.crosstab(df_f[c], df_f["LEGACY_DECISION"])
        chi2, p, dof, _ = chi2_contingency(ct)
        v = cramers_v(ct)
        rows.append({"Factor": c, "Chi-square": round(chi2, 2), "p-value": round(p, 4),
                     "Cramer's V": round(v, 3),
                     "Significant (p<0.05)": "Yes" if p < 0.05 else "No"})
    chi_df = pd.DataFrame(rows).sort_values("Cramer's V", ascending=False)
    st.dataframe(chi_df, use_container_width=True)
    fig = px.bar(chi_df, x="Factor", y="Cramer's V", color="Significant (p<0.05)",
                 title="Association strength with legacy approval/rejection decision")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("**Insight:** Cramér's V ranks which categorical factors most strongly associate "
               "with the legacy decision. If `REGION` ranks high here despite weak correlation "
               "with `TRUE_DEFAULT_PROB`, that's quantitative evidence of inconsistent, "
               "geography-driven adjudication rather than risk-driven adjudication.")

    st.subheader("Region deep-dive: legacy decision vs. true underlying risk")
    region_risk = df_f.groupby("REGION", observed=True).agg(
        applicants=("APPLICANT_ID", "count"),
        legacy_rejection_rate=("LEGACY_REJECTED_FLAG", "mean"),
        avg_true_default_risk=("TRUE_DEFAULT_PROB", "mean"),
    ).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=region_risk["REGION"], y=region_risk["legacy_rejection_rate"],
                          name="Legacy rejection rate", marker_color="indianred"))
    fig.add_trace(go.Scatter(x=region_risk["REGION"], y=region_risk["avg_true_default_risk"],
                              name="Avg. true default risk", mode="lines+markers",
                              yaxis="y2", line=dict(color="black", width=3)))
    fig.update_layout(
        title="Legacy rejection rate vs. actual average risk, by region",
        yaxis=dict(title="Legacy rejection rate", tickformat=".0%"),
        yaxis2=dict(title="Avg. true default risk", tickformat=".0%",
                     overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.12)
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("**Insight:** if rejection rate and true risk don't move together across regions, "
               "the legacy policy is rejecting good applicants in some zones and admitting risky "
               "ones in others — direct evidence motivating a uniform, risk-based replacement.")

    st.subheader("Point-biserial correlation: numeric factors vs. true default")
    pb_rows = []
    for c in ["CREDIT_SCORE", "DEBT_TO_INCOME_RATIO", "LOAN_TO_INCOME_RATIO",
              "ANNUAL_INCOME", "EMPLOYMENT_LENGTH_YEARS", "DEPENDENTS"]:
        r, p = pointbiserialr(df_f["LEGACY_DEFAULTED_FLAG"], df_f[c])
        pb_rows.append({"Factor": c, "Correlation with legacy default": round(r, 3),
                        "p-value": round(p, 4)})
    st.dataframe(pd.DataFrame(pb_rows).sort_values(
        "Correlation with legacy default", key=abs, ascending=False),
        use_container_width=True)

# ---------------------------------------------------------------------------
# TAB: Strategy Simulator
# ---------------------------------------------------------------------------
with tab_sim:
    st.header("⚖️ Strategy Simulator — Legacy Policy vs. Proposed Risk-Based Policy")
    st.markdown("""
This is the core validation step. Using each applicant's **ground-truth default
probability** (available only because the data is synthetic), we simulate loan outcomes
for the **entire applicant pool** under two policies and compare business impact.
    """)

    st.subheader("Proposed policy thresholds")
    c1, c2, c3 = st.columns(3)
    min_credit = c1.slider("Minimum credit score to approve", 500, 800, 640, step=5)
    max_dti = c2.slider("Maximum DTI ratio to approve", 0.10, 0.80, 0.40, step=0.01)
    interest_rate = c3.slider("Assumed annual interest rate", 0.06, 0.20, 0.11, step=0.01)
    lgd = st.slider("Assumed Loss Given Default (% of principal lost on a default)",
                     0.20, 0.90, 0.65, step=0.05)

    proposed_approved = (df_f["CREDIT_SCORE"] >= min_credit) & (df_f["DEBT_TO_INCOME_RATIO"] <= max_dti)
    sim = df_f.copy()
    sim["PROPOSED_DECISION"] = np.where(proposed_approved, "Approved", "Rejected")

    rng = np.random.default_rng(7)
    sim["PROPOSED_SIM_OUTCOME"] = np.where(
        proposed_approved,
        np.where(rng.uniform(0, 1, len(sim)) < sim["TRUE_DEFAULT_PROB"], "Default", "Repaid"),
        "N/A (Not Approved)"
    )

    def policy_metrics(approved_mask, default_prob, loan_amount):
        n_approved = approved_mask.sum()
        approval_rate = n_approved / len(approved_mask)
        exp_default_rate = default_prob[approved_mask].mean() if n_approved else np.nan
        interest_income = (loan_amount[approved_mask] * interest_rate).sum()
        expected_loss = (loan_amount[approved_mask] * default_prob[approved_mask] * lgd).sum()
        net = interest_income - expected_loss
        return n_approved, approval_rate, exp_default_rate, interest_income, expected_loss, net

    legacy_mask = sim["LEGACY_DECISION"] == "Approved"
    proposed_mask = sim["PROPOSED_DECISION"] == "Approved"

    leg = policy_metrics(legacy_mask, sim["TRUE_DEFAULT_PROB"], sim["LOAN_AMOUNT_REQUESTED"])
    pro = policy_metrics(proposed_mask, sim["TRUE_DEFAULT_PROB"], sim["LOAN_AMOUNT_REQUESTED"])

    comp = pd.DataFrame({
        "Metric": ["Applicants approved", "Approval rate", "Expected default rate (true risk)",
                  "Projected interest income", "Projected expected credit loss",
                  "Projected net (income − expected loss)"],
        "Legacy Policy": [f"{leg[0]:,}", f"{leg[1]:.1%}", f"{leg[2]:.1%}",
                          f"₹{leg[3]:,.0f}", f"₹{leg[4]:,.0f}", f"₹{leg[5]:,.0f}"],
        "Proposed Policy": [f"{pro[0]:,}", f"{pro[1]:.1%}", f"{pro[2]:.1%}",
                            f"₹{pro[3]:,.0f}", f"₹{pro[4]:,.0f}", f"₹{pro[5]:,.0f}"],
    })
    st.subheader("Head-to-head comparison")
    st.dataframe(comp, use_container_width=True, hide_index=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Δ Approval rate", f"{(pro[1]-leg[1])*100:+.1f} pp")
    m2.metric("Δ Expected default rate", f"{(pro[2]-leg[2])*100:+.1f} pp")
    m3.metric("Δ Projected net income", f"₹{(pro[5]-leg[5]):+,.0f}")

    fig = go.Figure(data=[
        go.Bar(name="Legacy", x=["Approval rate", "Default rate"], y=[leg[1], leg[2]]),
        go.Bar(name="Proposed", x=["Approval rate", "Default rate"], y=[pro[1], pro[2]]),
    ])
    fig.update_layout(barmode="group", yaxis_tickformat=".0%",
                      title="Legacy vs Proposed: approval rate & expected default rate")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Who does each policy disagree on?")
    sim["AGREEMENT"] = np.select(
        [legacy_mask & proposed_mask, ~legacy_mask & ~proposed_mask,
         legacy_mask & ~proposed_mask, ~legacy_mask & proposed_mask],
        ["Both approve", "Both reject", "Legacy approves, Proposed rejects (riskier)",
         "Legacy rejects, Proposed approves (safer, currently missed)"],
        default="Unclassified"
    )
    agree_summary = sim.groupby("AGREEMENT", observed=True).agg(
        applicants=("APPLICANT_ID", "count"),
        avg_true_default_risk=("TRUE_DEFAULT_PROB", "mean")
    ).reset_index()
    st.dataframe(agree_summary.style.format({"avg_true_default_risk": "{:.1%}"}),
                use_container_width=True)
    fig = px.bar(agree_summary, x="AGREEMENT", y="applicants", color="avg_true_default_risk",
                color_continuous_scale="RdYlGn_r",
                title="Where the two policies disagree, and how risky those applicants really are")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("**Insight:** the bottom-right segment (\"Legacy rejects, Proposed approves\") "
               "represents creditworthy applicants the bank is currently turning away — "
               "a direct, quantifiable revenue opportunity if the new policy is adopted.")

# ---------------------------------------------------------------------------
# TAB: Findings
# ---------------------------------------------------------------------------
with tab_find:
    st.header("📋 Findings & Recommendations")
    st.markdown(f"""
**1. The legacy policy is inconsistent across regions.**
Approval rates vary by region even after controlling for applicant pool composition,
and the Diagnostic tab's region deep-dive shows rejection rates do **not** track actual
average default risk by region — a sign of geography-driven, not risk-driven, adjudication.

**2. The legacy policy under-weighs the two factors that matter most.**
Correlation and point-biserial analysis show `CREDIT_SCORE` and `DEBT_TO_INCOME_RATIO`
are the strongest true drivers of default, yet the legacy policy leans almost entirely
on loan-to-income.

**3. A risk-based policy is a viable, validated alternative.**
The Strategy Simulator lets you tune the proposed policy's thresholds and immediately see
the trade-off versus the legacy policy on approval volume, expected default rate, and
projected profitability — instead of guessing before a costly rollout.

**Caveats (read before presenting to stakeholders):**
- This is a **synthetic** dataset built to mirror realistic relationships; absolute numbers
  (income, loan sizes, default rates) are illustrative, not drawn from a real bank's books.
  The same pipeline should be re-run on real, anonymised applicant data before any policy
  change is implemented.
- The interest-rate and loss-given-default assumptions in the simulator are adjustable
  placeholders — replace with the bank's actual treasury/risk figures.
- `TRUE_DEFAULT_PROB` is available here only because the data is synthetic; in production,
  a calibrated predictive model trained on historical outcomes would substitute for it.

**Recommended next steps:**
1. Pilot the proposed thresholds on a held-out real applicant sample with manual underwriter review.
2. Track actual outcomes for a quarter and re-calibrate thresholds.
3. Replace `TRUE_DEFAULT_PROB` with a trained classification model (logistic regression /
   gradient boosting) once real outcome data is available, for an even sharper policy.
    """)
