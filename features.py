"""Shared feature building for Parts B, C and D (the copilot re-scores subscribers with the same code)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SNAP = pd.Timestamp("2026-03-31")
NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
LEAKY_NUMERIC, LEAKY_CATEGORICAL = ["next_cycle_recharge_inr"], ["closure_request_logged"]


def build_features(subs, recharges):
    """Return subs with n_success_6m, n_failed_6m and recency_days computed from recharges as of 2026-03-31.

    Subscribers without recharge rows get 0 for both counts; recency_days stays missing if there is no successful recharge.
    """
    r = recharges.copy()
    r["recharge_date"] = pd.to_datetime(r["recharge_date"])
    r = r[r["recharge_date"] <= SNAP]
    r["status"] = r["status"].str.lower()
    g = r.groupby("subscriber_id")
    agg = pd.DataFrame({
        "n_success_6m": g["status"].apply(lambda s: int((s == "success").sum())),
        "n_failed_6m": g["status"].apply(lambda s: int((s == "failed").sum())),
    })
    last = r[r["status"] == "success"].groupby("subscriber_id")["recharge_date"].max()
    agg["recency_days"] = (SNAP - last).dt.days
    out = subs.merge(agg, how="left", left_on="subscriber_id", right_index=True)
    out[["n_success_6m", "n_failed_6m"]] = out[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    return out


def load_modelling_table():
    """Read the clean Part A tables and return the subscriber table with the three recharge features."""
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    return build_features(subs, rech)


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    """ColumnTransformer: median impute + scale numerics, most-frequent impute + one-hot categoricals."""
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, list(numeric)), ("cat", cat, list(categorical))])


def to_nan(df):
    """Convert Python None (as read from SQLite) to NaN so imputers treat them as missing values."""
    return df.replace({None: np.nan})
