"""
HeatShield (basic version). Libraries: numpy, pandas, scikit-learn, matplotlib.

    python heatshield_simple.py                      # demo on synthetic data
    python heatshield_simple.py heatshield_Delhi.csv # real data exported from Earth Engine
CSV columns needed: lat, lon, lst, veg, built, water, near, height, wind, ta, rh
"""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# The 4 factors from the problem statement, one column each:
#   land cover -> built | vegetation -> veg | urban morphology -> height | atmosphere -> wind
FEATS = ["built", "veg", "height", "wind"]
PHYSICS = [1, -1, 1, -1]            # +1: raises LST, -1: lowers LST (physics rule for each factor)
BUDGET = 2500                       # Rs lakh (placeholder costs)

# ---------- 1. DATA ----------
def synthetic(n=36):
    r = np.random.default_rng(7); y, x = np.mgrid[0:n, 0:n] / n
    water = (abs(x - (.64 + .07 * np.sin(y * 6.5))) < .022) * 1.0
    near = np.exp(-abs(x - (.64 + .07 * np.sin(y * 6.5))) * 14)
    built = np.clip(.18 + .78 * np.exp(-((x - .4) ** 2 + (y - .5) ** 2) * 9) + r.normal(0, .04, (n, n)), 0, 1) * (1 - .9 * water)
    veg = np.clip(.62 - .75 * built + near * .12 + r.normal(0, .04, (n, n)), 0, 1) * (1 - .8 * water)
    height = np.clip(built ** 2 + r.normal(0, .04, (n, n)), 0, 1)
    wind = np.clip(.7 - .55 * built + r.normal(0, .03, (n, n)), 0, 1)
    lst = 30.5 + 10.5 * built - 8.5 * veg - 5 * water - 2.2 * near + 2.4 * height - 1.8 * wind + r.normal(0, .3, (n, n))
    d = pd.DataFrame(dict(veg=veg.ravel(), built=built.ravel(), water=water.ravel(), near=near.ravel(),
                          height=height.ravel(), wind=wind.ravel(), lst=lst.ravel(), ta=39.0, rh=35.0))
    d["row"], d["col"] = np.divmod(np.arange(n * n), n)
    return d

def load_csv(path):
    d = pd.read_csv(path)
    d["row"] = ((d.lat.max() - d.lat) / (d.lat.diff().abs().replace(0, np.nan).min())).round().astype(int)
    d["col"] = ((d.lon - d.lon.min()) / (d.lon.diff().abs().replace(0, np.nan).min())).round().astype(int)
    return d.fillna(d.median(numeric_only=True))

d = load_csv(sys.argv[1]) if len(sys.argv) > 1 else synthetic()
if len(sys.argv) == 1: print("NOTE: synthetic demo data, not real measurements.")
H, W = d.row.max() + 1, d.col.max() + 1
print(f"Grid {H}x{W} cells = {H * W * 0.25:.0f} km2 (500 m cells)")

# ---------- 2. HEAT STRESS (apparent temperature, simple formula) ----------
def apparent_temp(lst, ta, rh, wind):
    t = ta + 0.25 * (lst - d.lst.mean())                 # assumed: air temp follows 25% of the LST anomaly
    e = rh / 100 * 6.105 * np.exp(17.27 * t / (237.7 + t))
    return t + 0.33 * e - 0.7 * wind * 5 - 4
d["stress"] = apparent_temp(d.lst, d.ta, d.rh, d.wind)

# ---------- 3. OBJECTIVE 1: HOTSPOTS (hottest 10% of cells) ----------
cut = d.lst.quantile(0.90)
d["hot"] = d.lst >= cut
print(f"\n[1] Hotspot cutoff {cut:.1f} C | {d.hot.sum()} hotspot cells = {d.hot.sum() * 0.25:.0f} km2")
print("Hottest cells:\n", d.sort_values("lst", ascending=False)[["row", "col", "lst"]].head(5).round(1).to_string(index=False))

# ---------- 4. OBJECTIVE 2: DRIVERS ----------
print("\n[2] Correlation of each factor with LST:")
print(d[FEATS + ["lst"]].corr()["lst"].drop("lst").round(2).sort_values().to_string())

# ---------- 5. OBJECTIVE 3: ML MODEL ----------
X, y = d[FEATS].values, d.lst.values
train = (d.col < W * 0.7).values                         # spatial split: west 70% train, east 30% test
models = {"Linear regression": LinearRegression(),
          "Gradient boosting + physics rules": HistGradientBoostingRegressor(monotonic_cst=PHYSICS, random_state=0)}
print("\n[3] Test on unseen eastern part of the city:")
for name, m in models.items():
    m.fit(X[train], y[train]); p = m.predict(X[~train])
    print(f"  {name}: MAE {mean_absolute_error(y[~train], p):.2f} C, R2 {r2_score(y[~train], p):.3f}")
model = models["Gradient boosting + physics rules"].fit(X, y)   # final model uses all data
d["pred"] = model.predict(X)

# ---------- 6. OBJECTIVE 4: COOLING SCENARIOS + OPTIMISER ----------
def albedo_cooling(d_albedo, area_share):                # energy balance: absorbed sunlight / heat transfer (assumed numbers)
    return area_share * d_albedo * 600 * 0.5 / 25

tree = np.clip(np.minimum(0.20, (1 - d.built - d.veg) * 0.5), 0, None)   # extra tree cover possible in each cell
X2 = X.copy(); X2[:, FEATS.index("veg")] += tree
gain = pd.DataFrame({
    "trees":     np.maximum(model.predict(X) - model.predict(X2), 0),    # learned by the ML model
    "cool_roof": albedo_cooling(0.45, 0.6 * d.built),                    # roofs = 60% of built area, albedo 0.20 -> 0.65
    "albedo":    albedo_cooling(0.10, 0.5 * d.built),                    # lighter pavements
    "water":     np.minimum(0.02 * (1 - d.built) * (d.lst - d.ta) * 3, 2)})   # assumed small water body
cost = pd.DataFrame({"trees": tree * 120, "cool_roof": 0.6 * d.built * 20, "albedo": 0.5 * d.built * 30,
                     "water": (1 - d.built) * 8})                         # placeholder costs

cand = []                                             # every (cell, measure) option in a hotspot, with cooling per rupee
ok = d.hot & (d.water < 0.5)                          # only treat hotspot cells that are not water
for k in gain.columns:
    r = gain[k] / cost[k].replace(0, np.nan)
    for i in r[ok & (gain[k] > 0)].dropna().index: cand.append((r[i], i, k))
spent, drop, used = 0.0, np.zeros(len(d)), {}
for r, i, k in sorted(cand, reverse=True):            # fund best value-for-money options first; a cell can get several measures
    if spent + cost.loc[i, k] <= BUDGET:
        spent += cost.loc[i, k]; drop[i] += gain.loc[i, k]; used.setdefault(i, []).append(k)
d["measure"] = pd.Series({i: "+".join(v) for i, v in used.items()})   # note: effects are simply added (overlaps ignored)
d["after"] = d.lst - drop; d["stress_after"] = apparent_temp(d.after, d.ta, d.rh, d.wind)
done = drop > 0; h = d.hot
print(f"\n[4] Plan: {done.sum()} cells treated, Rs {spent:.0f} lakh")
print("    Measures used:", d.loc[done, "measure"].value_counts().to_dict())
print(f"    Hotspot LST {d.lst[h].mean():.2f} -> {d.after[h].mean():.2f} C  | heat stress {d.stress[h].mean():.2f} -> {d.stress_after[h].mean():.2f} C")
print("    (tree effect is learned; roof/albedo/water use assumed physics numbers and placeholder costs)")

# ---------- 7. OUTPUT ----------
d[d.hot | done][["row", "col", "lst", "measure", "after"]].to_csv("heatshield_plan.csv", index=False)
fig, ax = plt.subplots(1, 4, figsize=(18, 4.5)); g = lambda c: d[c].values.reshape(H, W)
for a, t, arr in zip(ax, ["LST (C)", "Hotspots", "Measure plan", "LST after plan (C)"],
                     [g("lst"), np.where(g("hot"), g("lst"), np.nan), None, g("after")]):
    if arr is None:
        a.imshow(g("lst"), cmap="Greys", alpha=.4)
        colors = {"trees": "green", "cool_roof": "cyan", "albedo": "blue", "water": "purple"}   # several measures together = red
        for k in d.measure[done].unique():
            s = d[done & (d.measure == k)]; a.scatter(s.col, s.row, c=colors.get(k, "red"), s=10, label=k)
        a.legend(fontsize=7)
    else: plt.colorbar(a.imshow(arr, cmap="inferno"), ax=a, shrink=.8)
    a.set_title(t)
plt.tight_layout(); plt.savefig("heatshield_maps.png", dpi=120); print("\nSaved heatshield_maps.png and heatshield_plan.csv")