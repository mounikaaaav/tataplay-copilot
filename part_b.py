"""Part B: churn prediction with leakage proof, CV tuning, cost-based threshold, and persistence."""
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from features import (CATEGORICAL, FEATURES, LEAKY_CATEGORICAL, LEAKY_NUMERIC, NUMERIC, load_modelling_table,
                      make_preprocessor)

MISS_COST, OFFER_COST = 1200, 300
df = load_modelling_table()
y = df["churned"]
print("class balance:", int(y.sum()), "of", len(y), f"({y.mean() * 100:.2f}%)")
print("recency_days missing:", int(df["recency_days"].isna().sum()))

# ---------------------------------------------------------------- split
ALL_COLS = FEATURES + LEAKY_NUMERIC + LEAKY_CATEGORICAL
X = df.set_index("subscriber_id")[ALL_COLS]
y = df.set_index("subscriber_id")["churned"]
X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
print("split sizes:", len(X_train), len(X_val), len(X_test), "| churners:", int(y_train.sum()), int(y_val.sum()), int(y_test.sum()))

# ---------------------------------------------------------------- leakage experiment
def rf(): return RandomForestClassifier(n_estimators=100, random_state=42)


leak_pipe = Pipeline([("prep", make_preprocessor(NUMERIC + LEAKY_NUMERIC, CATEGORICAL + LEAKY_CATEGORICAL)), ("clf", rf())])
leak_pipe.fit(X_train, y_train)
pl = leak_pipe.predict(X_val)
clean_pipe = Pipeline([("prep", make_preprocessor()), ("clf", rf())])
clean_pipe.fit(X_train[FEATURES], y_train)
pc = clean_pipe.predict(X_val[FEATURES])
print(f"leakage RF val: with leak acc {accuracy_score(y_val, pl):.3f} F1 {f1_score(y_val, pl):.3f} | "
      f"without acc {accuracy_score(y_val, pc):.3f} F1 {f1_score(y_val, pc):.3f}")

# ---------------------------------------------------------------- preprocessing statistics
prep = make_preprocessor()
prep.fit(X_train[FEATURES])
Xt = prep.transform(X_train[FEATURES])
Xv_t = prep.transform(X_val[FEATURES])
Xte_t = prep.transform(X_test[FEATURES])
print("output columns:", Xt.shape[1], "| NaN left after transform (train/val/test):",
      int(np.isnan(Xt).sum()), int(np.isnan(Xv_t).sum()), int(np.isnan(Xte_t).sum()))
num_pipe = prep.named_transformers_["num"]
print("learned median age:", num_pipe.named_steps["imputer"].statistics_[NUMERIC.index("age")])
print(f"scaler mean tenure: {num_pipe.named_steps['scaler'].mean_[0]:.2f} | full-data mean tenure: {df['tenure_months'].mean():.2f}")


def pipe(clf):
    """Full pipeline: the shared preprocessor followed by a classifier."""
    return Pipeline([("prep", make_preprocessor()), ("clf", clf)])


def report(name, model):
    """Print validation accuracy / precision / recall / F1 of the churn class."""
    p = model.predict(X_val[FEATURES])
    print(f"{name}: acc {accuracy_score(y_val, p):.3f} P {precision_score(y_val, p, zero_division=0):.3f} "
          f"R {recall_score(y_val, p):.3f} F1 {f1_score(y_val, p):.3f}")


# ---------------------------------------------------------------- baselines
base = pipe(DummyClassifier(strategy="most_frequent")).fit(X_train[FEATURES], y_train)
report("majority baseline", base)
lr0 = pipe(LogisticRegression(max_iter=1000)).fit(X_train[FEATURES], y_train)
report("logistic regression", lr0)
for name, clf in [("decision tree (unrestricted)", DecisionTreeClassifier(random_state=42)), ("random forest (default)", rf())]:
    m = pipe(clf).fit(X_train[FEATURES], y_train)
    print(f"{name}: train acc {accuracy_score(y_train, m.predict(X_train[FEATURES])):.3f} | "
          f"val F1 {f1_score(y_val, m.predict(X_val[FEATURES])):.3f}")
print("depth sweep: depth, train acc, val F1")
for d in range(1, 11):
    m = pipe(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(X_train[FEATURES], y_train)
    print(f"  {d}: {accuracy_score(y_train, m.predict(X_train[FEATURES])):.3f} {f1_score(y_val, m.predict(X_val[FEATURES])):.3f}")

# ---------------------------------------------------------------- cross-validated tuning
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grids = {
    "logreg": (pipe(LogisticRegression(max_iter=1000)), {"clf__C": [0.01, 0.1, 1, 10, 100]}),
    "forest": (pipe(RandomForestClassifier(random_state=42)),
               {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8], "clf__max_features": [3, 4, 5]}),
}
best = {}
for name, (p, grid) in grids.items():
    gs = GridSearchCV(p, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_train[FEATURES], y_train)
    n_comb = len(gs.cv_results_["params"])
    i = gs.best_index_
    print(f"{name}: combinations {n_comb}, fits {n_comb * 5} | best {gs.best_params_} | "
          f"CV F1 {gs.cv_results_['mean_test_score'][i]:.3f} (std {gs.cv_results_['std_test_score'][i]:.3f})")
    if name == "logreg":
        for c, s in zip(grid["clf__C"], gs.cv_results_["mean_test_score"]):
            print(f"    C={c}: {s:.3f}")
    best[name] = gs.best_estimator_

# ---------------------------------------------------------------- threshold by cost, then test once
thresholds = np.round(np.arange(0.10, 0.9001, 0.05), 2)


def cost(y_true, y_hat):
    """Total cost: 1,200 per missed churner plus 300 per needless offer."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    return MISS_COST * fn + OFFER_COST * fp


chosen, val_cost = {}, {}
for name, model in best.items():
    proba = model.predict_proba(X_val[FEATURES])[:, 1]
    costs = [cost(y_val, (proba >= t).astype(int)) for t in thresholds]
    k = int(np.argmin(costs))
    chosen[name], val_cost[name] = float(thresholds[k]), int(costs[k])
    print(f"{name} validation cost curve:", {float(t): int(c) for t, c in zip(thresholds, costs)})
    print(f"{name}: chosen threshold {chosen[name]} validation cost INR {val_cost[name]:,}")

print("\n--- test set (used once, after thresholds were fixed) ---")
print("no action cost:", MISS_COST * int(y_test.sum()), "| offer everybody cost:", OFFER_COST * int((y_test == 0).sum()))
test_res = {}
for name, model in best.items():
    proba = model.predict_proba(X_test[FEATURES])[:, 1]
    hat = (proba >= chosen[name]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, hat, labels=[0, 1]).ravel()
    test_res[name] = cost(y_test, hat)
    print(f"{name}: TN/FP/FN/TP {tn}/{fp}/{fn}/{tp} P {precision_score(y_test, hat):.3f} R {recall_score(y_test, hat):.3f} "
          f"F1 {f1_score(y_test, hat):.3f} cost INR {test_res[name]:,}")

selected = min(val_cost, key=val_cost.get)
print("\nselected by validation cost:", selected, "threshold", chosen[selected])
model = best[selected]
proba = model.predict_proba(X_test[FEATURES])[:, 1]
hat = (proba >= chosen[selected]).astype(int)
print(f"selected test: recall {recall_score(y_test, hat):.3f} F1 {f1_score(y_test, hat):.3f} "
      f"cost {test_res[selected]:,} = {test_res[selected] / (MISS_COST * int(y_test.sum())) * 100:.1f}% of no-action")

# ---------------------------------------------------------------- explain
rf_best = best["forest"]
names = rf_best.named_steps["prep"].get_feature_names_out()
imp = pd.Series(rf_best.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
print("\ntop-5 RF importances:\n", imp.head(5).round(3).to_string())
lr_best = best["logreg"]
coef = pd.Series(lr_best.named_steps["clf"].coef_[0], index=lr_best.named_steps["prep"].get_feature_names_out()).sort_values()
print("LR coefficients (selected):\n", coef.loc[["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m",
                                                  "num__recency_days", "num__hours_watched_per_week"]].round(3).to_string())
print("LR most positive:\n", coef.tail(4).round(3).to_string(), "\nLR most negative:\n", coef.head(4).round(3).to_string())

# ---------------------------------------------------------------- persist and score
os.makedirs("outputs", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
joblib.dump(model, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
same = np.array_equal(reloaded.predict(X_test[FEATURES]), model.predict(X_test[FEATURES])) and \
    np.allclose(reloaded.predict_proba(X_test[FEATURES]), model.predict_proba(X_test[FEATURES]), atol=0, rtol=0)
print("reloaded model reproduces test predictions exactly:", same)
scores = pd.DataFrame({"subscriber_id": X_test.index, "churn_probability": proba, "churned": y_test.values})
scores.to_csv("outputs/test_scores.csv", index=False)
with open("outputs/selected_model.json", "w") as f:
    json.dump({"model": selected, "threshold": chosen[selected], "validation_cost": val_cost[selected]}, f, indent=2)
print("test_scores rows:", len(scores))
