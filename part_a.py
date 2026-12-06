"""Part A: audit, clean, store and query the raw Tata Play exports."""
import os
import re
import sqlite3

import numpy as np
import pandas as pd

RAW, CLEAN = os.path.join("data", "raw"), os.path.join("data", "clean")
DB = os.path.join("data", "tataplay.db")
os.makedirs(CLEAN, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def audit_frame(name, df):
    """Print shape, dtypes and missing-value counts / percentages of a raw table."""
    print(f"\n=== {name}: shape {df.shape}")
    out = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                        "missing_pct": (df.isna().mean() * 100).round(2)})
    print(out.to_string())


subs_raw = pd.read_csv(os.path.join(RAW, "subscribers.csv"))
rech_raw = pd.read_csv(os.path.join(RAW, "recharges.csv"))
plans = pd.read_csv(os.path.join(RAW, "plans.csv"))

# ------------------------------------------------------------------ audit
audit_frame("subscribers (raw)", subs_raw)
audit_frame("recharges (raw)", rech_raw)
amount_num = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
audit = {
    "subscribers rows": len(subs_raw),
    "subscribers exact duplicate rows": int(subs_raw.duplicated().sum()),
    "subscribers distinct subscriber_id": subs_raw["subscriber_id"].nunique(),
    "subscribers blank age": int(subs_raw["age"].isna().sum()),
    "subscribers age outside 10-100": int(((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum()),
    "subscribers blank payment_mode": int(subs_raw["payment_mode"].isna().sum()),
    "subscribers distinct raw city spellings": subs_raw["city"].nunique(),
    "subscribers distinct raw auto_renew spellings": subs_raw["auto_renew"].nunique(),
    "subscribers blank next_cycle_recharge_inr": int(subs_raw["next_cycle_recharge_inr"].isna().sum()),
    "recharges rows": len(rech_raw),
    "recharges exact duplicate rows": int(rech_raw.duplicated().sum()),
    "recharges distinct recharge_id": rech_raw["recharge_id"].nunique(),
    "recharges amount_inr not plain numbers": int(amount_num.isna().sum()),
    "recharges distinct raw status spellings": rech_raw["status"].nunique(),
    "recharges orphan subscriber_id rows": int((~rech_raw["subscriber_id"].isin(subs_raw["subscriber_id"])).sum()),
}
print("\n=== Audit figures")
for k, v in audit.items():
    print(f"{k}: {v}")

# ------------------------------------------------------------------ clean subscribers
subs = subs_raw.drop_duplicates().copy()
city_map = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata",
            "new delhi": "Delhi", "hyd": "Hyderabad"}


def std_city(c):
    """Trim, ignore case and map historical city names to the seven standard cities."""
    k = str(c).strip().lower()
    return city_map.get(k, k.title())


subs["city"] = subs["city"].map(std_city)
subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(
    {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"})
bad_age = (subs["age"] < 10) | (subs["age"] > 100)
subs.loc[bad_age, "age"] = np.nan
subs["age"] = subs["age"].astype("Int64")
print("\n=== Clean subscribers")
print("rows:", len(subs), "| distinct ids:", subs["subscriber_id"].nunique())
print(subs["city"].value_counts().to_string())
print(subs["auto_renew"].value_counts().to_string())
print("missing age:", int(subs["age"].isna().sum()), "| missing payment_mode:", int(subs["payment_mode"].isna().sum()))
print(f"churned: {int(subs['churned'].sum())} ({subs['churned'].mean() * 100:.2f}%)")
print("ages set to missing:", int(bad_age.sum()))

# ------------------------------------------------------------------ clean recharges
r = rech_raw.drop_duplicates().copy()
n_dup = len(rech_raw) - len(r)
orphan = ~r["subscriber_id"].isin(subs["subscriber_id"])
n_orphan = int(orphan.sum())
r = r[~orphan].copy()
r["status"] = r["status"].str.strip().str.lower()
num = pd.to_numeric(r["amount_inr"], errors="coerce")
bad_amt = num.isna()
monthly = subs.set_index("subscriber_id")["monthly_recharge_inr"]
num[bad_amt] = r.loc[bad_amt, "subscriber_id"].map(monthly)
r["amount_inr"] = num.astype(float)
r["recharge_date"] = pd.to_datetime(r["recharge_date"])
print("\n=== Clean recharges")
print("duplicates removed:", n_dup, "| orphan rows removed:", n_orphan, "| rows remaining:", len(r))
print("amounts rebuilt:", int(bad_amt.sum()))
print(r["status"].value_counts().to_string())
succ_total = r.loc[r["status"] == "success", "amount_inr"].sum()
print(f"total successful recharge amount: INR {succ_total:,.0f}")

subs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
r.assign(recharge_date=r["recharge_date"].dt.strftime("%Y-%m-%d")).to_csv(os.path.join(CLEAN, "recharges.csv"), index=False)
plans.to_csv(os.path.join(CLEAN, "plans.csv"), index=False)

# ------------------------------------------------------------------ store
if os.path.exists(DB):
    os.remove(DB)
con = sqlite3.connect(DB)
subs.to_sql("subscribers", con, index=False)
r.assign(recharge_date=r["recharge_date"].dt.strftime("%Y-%m-%d")).to_sql("recharges", con, index=False)
plans.to_sql("plans", con, index=False)

# ------------------------------------------------------------------ queries
with open(os.path.join("sql", "queries.sql")) as f:
    sql_text = f.read()
queries = {m.group(1): m.group(2).strip() for m in re.finditer(r"--\s*(Q\d)[^\n]*\n(.*?)(?=\n--\s*Q\d|\Z)", sql_text, re.S)}
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
results = {}
for q, text in queries.items():
    results[q] = pd.read_sql_query(text.rstrip(";"), con)
    print(f"\n=== {q}: {len(results[q])} rows")
    print(results[q].head(12).to_string(index=False))

q1 = results["Q1"]
chk = (r[r["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
       .merge(plans[["plan_id", "plan_name"]], on="plan_id").groupby("plan_name")["amount_inr"].agg(["sum", "mean"]))
print("\nQ1 pandas groupby check:\n", chk.sort_values("sum", ascending=False).to_string())

q2 = results["Q2"]
print("\nQ2 subscribers never successfully recharged:", len(q2), "| tenure_months = 0:", int((q2["tenure_months"] == 0).sum()))

q3 = results["Q3"]
print("\nQ3 rank-1 counts per city:\n", q3[q3["rnk"] == 1].groupby("city").size().to_string())
print("ROW_NUMBER = 1 per city:\n", q3[q3["row_num"] == 1].groupby("city").size().to_string())
print("Kolkata first four rows:\n", q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

q4 = results["Q4"]
print("\nQ4 rows:", len(q4), "| final running total:", q4["running_total"].iloc[-1])
con.close()
