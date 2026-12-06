"""Part C: K-means segments, correlated-feature spend model (Ridge / Lasso) and revenue at risk."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pd.set_option("display.width", 200)
subs = pd.read_csv("data/clean/subscribers.csv")

# ---------------------------------------------------------------- 1. K-means
CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
scaler = StandardScaler().fit(subs[CLUSTER_COLS])
Z = scaler.transform(subs[CLUSTER_COLS])
print("K, inertia, silhouette")
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
    print(f"  {k}: {km.inertia_:.1f} {silhouette_score(Z, km.labels_):.3f}")

K = 4
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42).fit(Z)
subs["segment_id"] = kmeans.labels_
prof = subs.groupby("segment_id").agg(size=("subscriber_id", "size"), tenure=("tenure_months", "mean"),
                                      hours=("hours_watched_per_week", "mean"), recharge=("monthly_recharge_inr", "mean"),
                                      churn=("churned", "mean")).round(2)
print("\nsegment profile:\n", prof.to_string())

# names: highest recharge = Premium, highest churn = At-Risk, rest by viewing hours
names = {}
names[int(prof["recharge"].idxmax())] = "Premium"
names.setdefault(int(prof["churn"].idxmax()), "At-Risk")
rest = [s for s in prof.index if s not in names]
rest_sorted = prof.loc[rest].sort_values("hours", ascending=False)
labels_rest = ["Engaged Family", "Budget Light Viewers"]
for s, lab in zip(rest_sorted.index, labels_rest):
    names[int(s)] = lab
subs["segment_name"] = subs["segment_id"].map(names)
print("segment names:", names)
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)

# new subscriber by hand
new = pd.DataFrame([[4, 15, 520]], columns=CLUSTER_COLS)
z_new = scaler.transform(new)[0]
dist = np.sqrt(((kmeans.cluster_centers_ - z_new) ** 2).sum(axis=1))
print("\nscaled new subscriber:", z_new.round(3))
print("distances to centroids:", {int(i): round(float(d), 3) for i, d in enumerate(dist)})
print("hand-computed nearest:", int(np.argmin(dist)), names[int(np.argmin(dist))], "| kmeans.predict:",
      int(kmeans.predict(z_new.reshape(1, -1))[0]))

# ---------------------------------------------------------------- 3. collinearity + spend model
VIEW = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[VIEW].corr()
print("\ncorrelation matrix:\n", corr.round(3).to_string())
for i in range(len(VIEW)):
    for j in range(i + 1, len(VIEW)):
        if abs(corr.iloc[i, j]) > 0.9:
            print(f"  |r| > 0.9: {VIEW[i]} - {VIEW[j]} = {corr.iloc[i, j]:.3f}")

FEATS = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
         "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stay = subs[subs["churned"] == 0]
Xs, ys = stay[FEATS], stay["next_cycle_recharge_inr"]
X_tr, X_te, y_tr, y_te = train_test_split(Xs, ys, test_size=0.2, random_state=42)
print("\nspend model rows: train", len(X_tr), "test", len(X_te))
alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
models = {"LinearRegression": (LinearRegression(), None), "Ridge": (Ridge(), alphas), "Lasso": (Lasso(max_iter=10000), alphas)}
fitted = {}
for name, (est, grid) in models.items():
    p = Pipeline([("scaler", StandardScaler()), ("model", est)])
    if grid:
        gs = GridSearchCV(p, {"model__alpha": grid}, cv=5, scoring="r2").fit(X_tr, y_tr)
        model, alpha, cvr2 = gs.best_estimator_, gs.best_params_["model__alpha"], gs.best_score_
    else:
        from sklearn.model_selection import cross_val_score
        model, alpha = p.fit(X_tr, y_tr), None
        cvr2 = cross_val_score(p, X_tr, y_tr, cv=5, scoring="r2").mean()
    pred = model.predict(X_te)
    fitted[name] = model
    print(f"{name}: best alpha {alpha} | CV R2 {cvr2:.4f} | test R2 {r2_score(y_te, pred):.4f} "
          f"MAE {mean_absolute_error(y_te, pred):.2f} RMSE {np.sqrt(mean_squared_error(y_te, pred)):.2f}")
for name, m in fitted.items():
    print(f"{name} coefficients:", dict(zip(FEATS, m.named_steps["model"].coef_.round(3))))
print("Lasso exactly-zero coefficients:",
      [f for f, c in zip(FEATS, fitted["Lasso"].named_steps["model"].coef_) if c == 0])

# stability experiment
idx = FEATS.index("hours_watched_per_week")
lin_c, ridge_c = [], []
for k in range(5):
    Xk = X_tr.sample(frac=0.8, random_state=k)
    yk = y_tr.loc[Xk.index]
    lin_c.append(Pipeline([("s", StandardScaler()), ("m", LinearRegression())]).fit(Xk, yk).named_steps["m"].coef_[idx])
    ridge_c.append(Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=30))]).fit(Xk, yk).named_steps["m"].coef_[idx])
print(f"\nstability (hours coef, ddof=0): linear {np.std(lin_c):.3f} ridge {np.std(ridge_c):.3f} "
      f"| ddof=1: {np.std(lin_c, ddof=1):.3f} / {np.std(ridge_c, ddof=1):.3f}")
print("linear coefs:", np.round(lin_c, 2), "ridge coefs:", np.round(ridge_c, 2))

# ---------------------------------------------------------------- 4. revenue at risk
scores = pd.read_csv("outputs/test_scores.csv")
test = scores.merge(subs, on="subscriber_id", suffixes=("", "_s"))
test["predicted_next_recharge_inr"] = fitted["Ridge"].predict(test[FEATS])
test["revenue_at_risk_inr"] = test["churn_probability"] * test["predicted_next_recharge_inr"]
top = test.sort_values("revenue_at_risk_inr", ascending=False).head(15)
cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]
top[cols].to_csv("outputs/retention_priority.csv", index=False)
print("\ntop-15 revenue at risk:\n", top[cols].round(2).to_string(index=False))
print(f"sum of top-15 revenue at risk: INR {top['revenue_at_risk_inr'].sum():,.2f} | churned among them: {int(top['churned'].sum())}")
