"""Generates static PNG previews into sample_outputs/. Optional — the app
regenerates all charts live; these are just for a quick README/GitHub preview."""
import pandas as pd, numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

plt.rcParams["figure.dpi"] = 110
sns.set_style("whitegrid")

df = pd.read_csv("bank_loan_applicants.csv")
df = df.drop_duplicates()
for c in ["GENDER","REGION","EMPLOYMENT_TYPE","EDUCATION","LOAN_PURPOSE","LEGACY_DECISION","LEGACY_OUTCOME"]:
    df[c] = df[c].astype(str).str.strip()
df["REGION"] = df["REGION"].str.title()
df.loc[df["ANNUAL_INCOME"] == 0, "ANNUAL_INCOME"] = df.loc[df["ANNUAL_INCOME"] > 0, "ANNUAL_INCOME"].median()
bad_age = ~df["AGE"].between(18, 90)
df.loc[bad_age, "AGE"] = df.loc[~bad_age, "AGE"].median()
df["LOAN_TO_INCOME_RATIO"] = df["LOAN_AMOUNT_REQUESTED"] / df["ANNUAL_INCOME"]
df["LEGACY_REJECTED_FLAG"] = (df["LEGACY_DECISION"] == "Rejected").astype(int)
df["LEGACY_DEFAULTED_FLAG"] = (df["LEGACY_OUTCOME"] == "Default").astype(int)

# 1. Descriptive: approval rate by region
fig, ax = plt.subplots(figsize=(7, 4.5))
seg = df.groupby("REGION")["LEGACY_REJECTED_FLAG"].apply(lambda s: 1 - s.mean()).sort_values()
seg.plot(kind="bar", ax=ax, color=plt.cm.RdYlGn(seg / seg.max()))
ax.set_ylabel("Legacy approval rate")
ax.set_title("Legacy approval rate by region")
ax.set_xlabel("")
for i, v in enumerate(seg):
    ax.text(i, v + 0.01, f"{v:.0%}", ha="center")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("sample_outputs/fig1_descriptive.png")
plt.close()

# 2. Diagnostic: correlation heatmap
num_cols = ["AGE","EMPLOYMENT_LENGTH_YEARS","DEPENDENTS","ANNUAL_INCOME","CREDIT_SCORE",
            "LOAN_AMOUNT_REQUESTED","DEBT_TO_INCOME_RATIO","LOAN_TO_INCOME_RATIO",
            "TRUE_DEFAULT_PROB","LEGACY_REJECTED_FLAG","LEGACY_DEFAULTED_FLAG"]
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(8, 6.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
ax.set_title("Correlation matrix — numeric features")
plt.tight_layout()
plt.savefig("sample_outputs/fig2_diagnostic.png")
plt.close()

# 3. Diagnostic: region rejection rate vs true risk
region_risk = df.groupby("REGION").agg(
    legacy_rejection_rate=("LEGACY_REJECTED_FLAG", "mean"),
    avg_true_default_risk=("TRUE_DEFAULT_PROB", "mean"),
).reset_index()
fig, ax1 = plt.subplots(figsize=(7.5, 4.5))
ax2 = ax1.twinx()
ax1.bar(region_risk["REGION"], region_risk["legacy_rejection_rate"], color="indianred", alpha=0.75, label="Legacy rejection rate")
ax2.plot(region_risk["REGION"], region_risk["avg_true_default_risk"], color="black", marker="o", linewidth=2.5, label="Avg true default risk")
ax1.set_ylabel("Legacy rejection rate")
ax2.set_ylabel("Avg true default risk")
ax1.set_title("Legacy rejection rate vs. actual risk, by region")
plt.xticks(rotation=20)
fig.tight_layout()
plt.savefig("sample_outputs/fig3_region_risk.png")
plt.close()

# 4. Strategy simulator preview: legacy vs proposed
min_credit, max_dti = 640, 0.40
proposed_approved = (df["CREDIT_SCORE"] >= min_credit) & (df["DEBT_TO_INCOME_RATIO"] <= max_dti)
legacy_mask = df["LEGACY_DECISION"] == "Approved"
metrics = pd.DataFrame({
    "Policy": ["Legacy", "Proposed"],
    "Approval rate": [legacy_mask.mean(), proposed_approved.mean()],
    "Expected default rate": [df.loc[legacy_mask, "TRUE_DEFAULT_PROB"].mean(),
                              df.loc[proposed_approved, "TRUE_DEFAULT_PROB"].mean()],
})
fig, ax = plt.subplots(figsize=(6.5, 4.5))
x = np.arange(2); w = 0.35
ax.bar(x - w/2, metrics["Approval rate"], w, label="Approval rate", color="#2563eb")
ax.bar(x + w/2, metrics["Expected default rate"], w, label="Expected default rate", color="#dc2626")
ax.set_xticks(x); ax.set_xticklabels(metrics["Policy"])
ax.set_title("Legacy vs. Proposed policy — approval & default rate")
ax.legend()
plt.tight_layout()
plt.savefig("sample_outputs/fig4_strategy_simulator.png")
plt.close()

# 5. Credit band default rate
band = pd.cut(df["CREDIT_SCORE"], bins=[0,579,669,739,799,850],
              labels=["Poor","Fair","Good","Very Good","Exceptional"])
default_by_band = df.assign(CREDIT_BAND=band).groupby("CREDIT_BAND", observed=True)["TRUE_DEFAULT_PROB"].mean()
fig, ax = plt.subplots(figsize=(6.5, 4.5))
default_by_band.plot(kind="bar", ax=ax, color="#16a34a")
ax.set_ylabel("Avg. true default probability")
ax.set_title("True default risk by credit band")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("sample_outputs/fig5_credit_band_risk.png")
plt.close()

print("Saved 5 sample charts to sample_outputs/")
