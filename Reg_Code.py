# ── Imports & settings ──
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from statsmodels.stats.diagnostic import het_breuschpagan
from scipy.stats import chi2, pearsonr, spearmanr
IN = Path(r"C:\Users\LENOVO\Downloads\Main_Data_with_Volume.csv")
OUT = IN.with_name("Results.xlsx")
GRAPH_DIR = OUT.parent / "Graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)
HALF_LIVES, DAYS, SIG = [5, 10, 15, 20, 40, 60], 252, 4
BREAK_DATE = pd.Timestamp("2015-07-09")
HAC_RULE = lambda n: round(n ** 0.25)

# ── Helper functions ──
def rnd(x):
    return float(f"{x:.{SIG}g}") if pd.notna(x) and np.isfinite(x) and x != 0 else x

def hac_fit(data, variables):
    d = data[["y"] + variables].replace([np.inf, -np.inf], np.nan).dropna()
    if len(d) <= len(variables) + 1:
        raise ValueError(f"Insufficient observations: N={len(d)}, regressors={len(variables)}")
    X = sm.add_constant(d[variables], has_constant="add")
    ols = sm.OLS(d.y, X).fit()
    hac_lags = HAC_RULE(len(d))
    res = ols.get_robustcov_results(cov_type="HAC", maxlags=hac_lags)
    return d, X, ols, res, hac_lags

def regression_row(data, variables, h=None):
    d, X, ols, res, lags = hac_fit(data, variables)
    params = pd.Series(res.params, index=X.columns)
    pvals = pd.Series(res.pvalues, index=X.columns)
    row = {"Half-life": h, "N": len(d), "HAC lags": lags}
    row["Intercept (ERP)"] = rnd(params["const"])
    row["Intercept HAC p-value"] = rnd(pvals["const"])
    for v in variables:
        row[v], row[f"{v} HAC p-value"] = rnd(params[v]), rnd(pvals[v])
    row.update({"Annualised intercept": rnd((1 + params["const"]) ** DAYS - 1),
                "R-squared": rnd(ols.rsquared), "Adjusted R-squared": rnd(ols.rsquared_adj)})
    return row, (d, X, ols, res, lags)

def pooled_difference_test(data, variables, dummy, prefix):
    """Joint HAC Wald test of dummy main effect and dummy-by-regressor interactions."""
    d = data[["y", dummy] + variables].replace([np.inf, -np.inf], np.nan).dropna().copy()
    terms = [dummy]
    for v in variables:
        term = f"{prefix}_{v}"
        d[term] = d[dummy] * d[v]
        terms.append(term)
    regressors = variables + terms
    X = sm.add_constant(d[regressors], has_constant="add")
    ols = sm.OLS(d.y, X).fit()
    lags = HAC_RULE(len(d))
    res = ols.get_robustcov_results(cov_type="HAC", maxlags=lags)
    names = list(X.columns)
    R = np.zeros((len(terms), len(names)))
    for i, term in enumerate(terms):
        R[i, names.index(term)] = 1
    cov_r = R @ np.asarray(res.cov_params()) @ R.T
    cov_r = (cov_r + cov_r.T) / 2
    eig, vec = np.linalg.eigh(cov_r)
    tol = max(cov_r.shape) * np.finfo(float).eps * max(np.max(np.abs(eig)), 1.0)
    keep = eig > tol
    df_eff = int(keep.sum())
    restriction = R @ np.asarray(res.params)
    stat = float(np.sum((vec[:, keep].T @ restriction) ** 2 / eig[keep])) if df_eff else np.nan
    pvalue = float(chi2.sf(stat, df_eff)) if df_eff else np.nan
    return {"Comparison": dummy, "N": len(d), "HAC lags": lags,
            "Wald chi-square": rnd(stat),
            "Effective df": df_eff, "p-value": rnd(pvalue)}

def rename_signal(data, h):
    mapping = {
        f"x+_{h}": "x+", f"x+3_{h}": "x+3", f"Mx+_{h}": "Mx+",
        f"Mx+3_{h}": "Mx+3", f"x-_{h}": "x-", f"x-3_{h}": "x-3",
        f"Mx-_{h}": "Mx-", f"Mx-3_{h}": "Mx-3"}
    return data.rename(columns=mapping).copy()

def curve(coef, x, vix, side):
    if side == "Upside":
        standalone, a, c = coef["x+"], coef["Mx+"], coef["Mx+3"]
    else:
        standalone, a, c = coef["x-"], coef["Mx-"], coef["Mx-3"]
    return standalone * x + a * vix * x + c * vix * x**3

# ── Data preparation ──
df = pd.read_csv(IN, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
if df.Date.duplicated().any():
    raise ValueError("Duplicate dates found.")
for c in ["SPX", "VIX", "Tbill", "Volume_AplusC"]:
    df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
df["r"] = df.SPX.pct_change()
rf = df.Tbill / 100
df["rf"] = (1 + rf) ** (1 / DAYS) - 1
df["ERP0"] = (1.05 + rf) ** (1 / DAYS) - 1
df["y"] = df.r.shift(-1) - df.rf
df["M"] = df.VIX
df["RVI_raw"] = df["Volume_AplusC"] / df["SPX"]
RVI_MIN = df["RVI_raw"].where(np.isfinite(df["RVI_raw"]) & (df["RVI_raw"] > 0)).min()
if pd.isna(RVI_MIN) or RVI_MIN <= 0:
    raise ValueError("Cannot scale RVI: no positive finite Volume_AplusC / SPX observations.")
df["RVI"] = df["RVI_raw"] / RVI_MIN
df["target_date"] = df.Date.shift(-1)
md = df.target_date.dt.month * 100 + df.target_date.dt.day
df["Earnings season"] = (((md >= 115) & (md <= 215)) | ((md >= 415) & (md <= 515)) |
                         ((md >= 715) & (md <= 815)) | ((md >= 1015) & (md <= 1115))).fillna(False)
df["Post-July-2015"] = (df.Date >= BREAK_DATE).astype(int)
# VIX signal: EWMA uses the full available return history.
for h in HALF_LIVES:
    phi = 1 - 2 ** (-1 / h)
    x = df.r.ewm(alpha=phi, adjust=False, min_periods=1).mean() - df.ERP0
    df[f"x_raw_{h}"] = x
    for side in ["+", "-"]:
        z = x.clip(lower=0) if side == "+" else x.clip(upper=0)
        df[f"x{side}_{h}"], df[f"x{side}3_{h}"] = z, z**3
        df[f"Mx{side}_{h}"], df[f"Mx{side}3_{h}"] = df.M*z, df.M*z**3

# RVI signal: initialize four calendar years before the first observed RVI.
first_volume_date = df.loc[df["Volume_AplusC"].notna(), "Date"].min()
if pd.isna(first_volume_date):
    raise ValueError("No observed Volume_AplusC data to initialize the RVI signal.")
volume_initialization_date = first_volume_date - pd.DateOffset(years=4)
volume_initialization_mask = df.Date >= volume_initialization_date

for h in HALF_LIVES:
    phi = 1 - 2 ** (-1 / h)
    x_volume = (
        df.loc[volume_initialization_mask, "r"]
        .ewm(alpha=phi, adjust=False, min_periods=1).mean()
        - df.loc[volume_initialization_mask, "ERP0"]
    )
    df[f"x_volume_raw_{h}"] = np.nan
    df.loc[volume_initialization_mask, f"x_volume_raw_{h}"] = x_volume
    for side in ["+", "-"]:
        z = x_volume.clip(lower=0) if side == "+" else x_volume.clip(upper=0)
        df[f"x_volume{side}_{h}"] = np.nan
        df[f"x_volume{side}3_{h}"] = np.nan
        df.loc[volume_initialization_mask, f"x_volume{side}_{h}"] = z
        df.loc[volume_initialization_mask, f"x_volume{side}3_{h}"] = z**3

est = df.loc[df.VIX.notna() & df.y.notna()].copy()

# ── Model specifications ──
original = ["x+", "x+3", "Mx+", "Mx+3", "x-", "x-3", "Mx-", "Mx-3"]
refined = ["x+", "Mx+", "Mx+3", "x-", "Mx-", "Mx-3"]
noninteracted = ["x+", "x+3", "x-", "x-3"]
tests_original = {
    "Positive": original[:4], "Negative": original[4:],
    "Linear terms": ["x+", "x-", "Mx+", "Mx-"],
    "Cubic terms": ["x+3", "x-3", "Mx+3", "Mx-3"],
    "Non-interacted cubic": ["x+3", "x-3"], "VIX-interacted cubic": ["Mx+3", "Mx-3"],
    "All VIX interactions": ["Mx+", "Mx+3", "Mx-", "Mx-3"],
    "Non-interacted terms": noninteracted, "All signal terms": original}
tests_refined = {
    "Positive": ["x+", "Mx+", "Mx+3"], "Negative": ["x-", "Mx-", "Mx-3"],
    "All four linear terms": ["x+", "Mx+", "x-", "Mx-"],
    "Non-interacted linear terms": ["x+", "x-"],
    "VIX-interacted linear terms": ["Mx+", "Mx-"],
    "VIX-interacted cubic terms": ["Mx+3", "Mx-3"],
    "All VIX interaction terms": ["Mx+", "Mx-","Mx+3","Mx-3"],
    "All signal terms": refined}
tests_noninteracted = {
    "Positive": ["x+", "x+3"], "Negative": ["x-", "x-3"],
    "Linear terms": ["x+", "x-"], "Cubic terms": ["x+3", "x-3"],
    "All signal terms": noninteracted}
sheets = [
    "General information", "Pooled test methodology", "Signal statistics", "VIX statistics",
    "VIX standalone", "VIX BP test", "Linear", "Linear BP test",
    "Cubic", "Cubic BP test", "Cubic Wald tests", "Refined cubic", "Refined cubic Wald tests",
    "Non-interacted cubic", "Non-interacted cubic BP test", "Non-interacted cubic Wald tests",
    "Earnings pooled test", "Earnings season", "Non-earnings season",
    "Period pooled test", "Pre-July-2015", "Post-July-2015",
    "Central 95 x sample", "Central 95 x Wald test", "Central 95 linear sample",
    "Central 95 linear Wald test", "Extreme-x pooled test 95%",
    "Central 90 x sample", "Central 90 x Wald test", "Central 90 linear sample",
    "Central 90 linear Wald test", "Extreme-x pooled test 90%",
    "Turning points",
    "RVI cubic interacted", "RVI cubic BP test", "RVI refined cubic interacted",
    "RVI refined cubic BP test", "RVI refined cubic Wald tests", "RVI statistics", "Signal correlations",
    "VIX refined cubic - RVI sample", "Moderator correlations",
]
out = {s: [] for s in sheets}
out["Pooled test methodology"] = [
    {"Test": "Earnings-season equality", "Group dummy": "1 = earnings season; 0 = non-earnings season",
     "Null hypothesis": "Dummy coefficient and all four dummy-by-signal interactions equal zero",
     "Interpretation": "Joint equality of intercept and six refined signal coefficients across the two groups"},
    {"Test": "Period equality", "Group dummy": "1 = on/after 2015-07-09; 0 = before 2015-07-09",
     "Null hypothesis": "Dummy coefficient and all four dummy-by-signal interactions equal zero",
     "Interpretation": "Joint equality of intercept and six refined signal coefficients across the two periods"},
    {"Test": "Central 95% versus extreme tails", "Group dummy": "1 = outside x 2.5th–97.5th percentile range; 0 = central observations",
     "Null hypothesis": "Dummy coefficient and all four dummy-by-signal interactions equal zero",
     "Interpretation": "Joint equality of intercept and six refined signal coefficients for central versus tail observations"},
    {"Test": "Central 90% versus extreme tails", "Group dummy": "1 = outside x 5th–95th percentile range; 0 = central observations",
     "Null hypothesis": "Dummy coefficient and all four dummy-by-signal interactions equal zero",
     "Interpretation": "Joint equality of intercept and six refined signal coefficients for central versus tail observations"},
    {"Test procedure": "Pooled regression with group dummy and interactions of the dummy with all six refined signal regressors; rank-based HAC Wald chi-square test",
     "Covariance": "Newey-West HAC covariance; lag length round(N^0.25), based on pooled regression N",
     "Decision": "Rejecting the null indicates at least one of the intercept or four signal coefficients differs; non-rejection is not proof of equality"}
]
wald_results = {name: {} for name in ["Cubic", "Refined cubic", "Non-interacted cubic"]}
VIX_DESC = est.VIX.describe(percentiles=[.05, .25, .50, .75, .95])
VIX_LEVELS = {"25th percentile": float(VIX_DESC["25%"]), "Median": float(VIX_DESC["50%"]),
              "75th percentile": float(VIX_DESC["75%"]), "95th percentile": float(VIX_DESC["95%"])}
VIX_COLORS = {"25th percentile": "green", "Median": "yellow",
              "75th percentile": "orange", "95th percentile": "red"}

# ── Regression and tests ──
def add_regression(data, variables, h, sheet, bp_sheet=None, tests=None, model_key=None):
    row, fit = regression_row(data, variables, h)
    out[sheet].append(row)
    d, X, ols, res, lags = fit
    if bp_sheet:
        _, _, f_stat, pval = het_breuschpagan(ols.resid, X)
        out[bp_sheet].append({"Half-life": h, "N": len(d), "HAC lags": lags,
                              "Breusch-Pagan F": rnd(f_stat), "p-value": rnd(pval)})
    if tests and model_key:
        names = list(X.columns)
        cov = np.asarray(res.cov_params())
        for label, terms in tests.items():
            R = np.zeros((len(terms), len(names)))
            for i, term in enumerate(terms):
                R[i, names.index(term)] = 1
            cr = (R @ cov @ R.T)
            cr = (cr + cr.T) / 2
            eig, vec = np.linalg.eigh(cr)
            tol = max(cr.shape) * np.finfo(float).eps * max(np.max(np.abs(eig)), 1.0)
            keep = eig > tol
            df_eff = int(keep.sum())
            restriction = R @ np.asarray(res.params)
            stat = float(np.sum((vec[:, keep].T @ restriction)**2 / eig[keep])) if df_eff else np.nan
            pval = float(chi2.sf(stat, df_eff)) if df_eff else np.nan
            wald_results[model_key].setdefault(h, {})[label] = (rnd(stat), df_eff, rnd(pval))
    return d
for h in HALF_LIVES:
    stats = est[f"x_raw_{h}"].describe(percentiles=[.05, .25, .50, .75, .95])
    out["Signal statistics"].append({"Half-life": h, "N": stats["count"], "Mean": rnd(stats["mean"]),
        "Std. dev.": rnd(stats["std"]), "Min": rnd(stats["min"]), "5th pct.": rnd(stats["5%"]),
        "25th pct.": rnd(stats["25%"]), "Median": rnd(stats["50%"]), "75th pct.": rnd(stats["75%"]),
        "95th pct.": rnd(stats["95%"]), "Max": rnd(stats["max"])})
out["VIX statistics"].append({"N": VIX_DESC["count"], "Mean": rnd(VIX_DESC["mean"]),
    "Std. dev.": rnd(VIX_DESC["std"]), "Min": rnd(VIX_DESC["min"]), "5th pct.": rnd(VIX_DESC["5%"]),
    "25th pct.": rnd(VIX_DESC["25%"]), "Median": rnd(VIX_DESC["50%"]), "75th pct.": rnd(VIX_DESC["75%"]),
    "95th pct.": rnd(VIX_DESC["95%"]), "Max": rnd(VIX_DESC["max"])})
RVI_DESC = df.loc[df["RVI"].notna(), "RVI"].describe(percentiles=[.05, .25, .50, .75, .95])
out["RVI statistics"].append({
    "Scaling divisor (minimum raw RVI)": rnd(RVI_MIN),
    "N": RVI_DESC["count"], "Mean": rnd(RVI_DESC["mean"]), "Std. dev.": rnd(RVI_DESC["std"]),
    "Min": rnd(RVI_DESC["min"]), "5th pct.": rnd(RVI_DESC["5%"]),
    "25th pct.": rnd(RVI_DESC["25%"]), "Median": rnd(RVI_DESC["50%"]),
    "75th pct.": rnd(RVI_DESC["75%"]), "95th pct.": rnd(RVI_DESC["95%"]),
    "Max": rnd(RVI_DESC["max"])
})
RVI_LEVELS = {
    "25th percentile": float(RVI_DESC["25%"]),
    "Median": float(RVI_DESC["50%"]),
    "75th percentile": float(RVI_DESC["75%"]),
    "95th percentile": float(RVI_DESC["95%"])
}
RVI_COLORS = {"25th percentile": "green", "Median": "yellow",
             "75th percentile": "orange", "95th percentile": "red"}
fig, ax = plt.subplots(figsize=(9, 5))
volume_values = df["RVI"].dropna()
ax.hist(volume_values, bins=60, edgecolor="black", linewidth=.4)
for label, value in RVI_LEVELS.items():
    ax.axvline(value, color=RVI_COLORS[label], linewidth=1.8,
               label=f"{label}: {value:.2f}")
ax.set(title="Distribution of RVI", xlabel="RVI (scaled Volume_AplusC / SPX)",
       ylabel="Frequency")
ax.grid(alpha=.2)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(GRAPH_DIR / "RVI_distribution.png", dpi=300)
plt.close(fig)

# RVI time series from its first observed date.
rvi_series = df.loc[df["RVI"].notna(), ["Date", "RVI"]].copy()
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(rvi_series["Date"], rvi_series["RVI"], linewidth=0.8)
ax.set(title="Relative Volume Index (RVI) over time",
       xlabel="Date", ylabel="RVI (scaled Volume_AplusC / SPX)")
ax.grid(alpha=.2)
fig.tight_layout()
fig.savefig(GRAPH_DIR / "RVI_time_series.png", dpi=300)
plt.close(fig)

# ── VIX ──
add_regression(est, ["VIX"], None, "VIX standalone", "VIX BP test")
for h in HALF_LIVES:
    d = rename_signal(est, h)
    d["x"], d["xM"] = d[f"x_raw_{h}"], d[f"x_raw_{h}"] * d.M
    add_regression(d, ["x"], h, "Linear", "Linear BP test")
    add_regression(d, original, h, "Cubic", "Cubic BP test", tests_original, "Cubic")
    add_regression(d, noninteracted, h, "Non-interacted cubic", "Non-interacted cubic BP test",
                   tests_noninteracted, "Non-interacted cubic")
    add_regression(d, refined, h, "Refined cubic", tests=tests_refined, model_key="Refined cubic")
for key, sheet, tests in [("Cubic", "Cubic Wald tests", tests_original),
                           ("Refined cubic", "Refined cubic Wald tests", tests_refined),
                           ("Non-interacted cubic", "Non-interacted cubic Wald tests", tests_noninteracted)]:
    for h in HALF_LIVES:
        row = {"Half-life": h}
        for label in tests:
            stat, eff, pval = wald_results[key][h][label]
            row.update({f"{label}: Wald chi-square": stat,
                        f"{label}: effective df": eff, f"{label}: p-value": pval})
        out[sheet].append(row)
for h in HALF_LIVES:
    d = rename_signal(est, h)
    d["Earnings dummy"] = d["Earnings season"].astype(int)
    out["Earnings pooled test"].append(
        pooled_difference_test(d, refined, "Earnings dummy", "ES"))
    d["Post-period dummy"] = d["Post-July-2015"].astype(int)
    out["Period pooled test"].append(
        pooled_difference_test(d, refined, "Post-period dummy", "POST"))
    add_regression(d[d["Earnings dummy"] == 1], refined, h, "Earnings season")
    add_regression(d[d["Earnings dummy"] == 0], refined, h, "Non-earnings season")
    add_regression(d[d["Post-period dummy"] == 0], refined, h, "Pre-July-2015")
    add_regression(d[d["Post-period dummy"] == 1], refined, h, "Post-July-2015")
for h in HALF_LIVES:
    d = rename_signal(est, h)
    xcol = f"x_raw_{h}"
    for label, qlo, qhi, sample_sheet, wald_sheet, test_sheet in [
        ("Central 95%", .025, .975, "Central 95 x sample", "Central 95 x Wald test", "Extreme-x pooled test 95%"),
        ("Central 90%", .05, .95, "Central 90 x sample", "Central 90 x Wald test", "Extreme-x pooled test 90%")]:
        lower, upper = est[xcol].quantile([qlo, qhi])
        keep = est[xcol].between(lower, upper, inclusive="both")
        sample = d.loc[keep].copy()
        row, fit = regression_row(sample, refined, h)
        row.update({"Lower x cutoff": rnd(lower), "Upper x cutoff": rnd(upper),
                    "Excluded observations": int((~keep).sum()), "Retained observations": int(keep.sum())})
        out[sample_sheet].append(row)

        # Simple linear model on the same central-x filtered sample: y ~ const + x.
        linear_sample = sample.copy()
        linear_sample["x"] = est.loc[keep, xcol].to_numpy()
        linear_row, linear_fit = regression_row(linear_sample, ["x"], h)
        linear_sample_sheet = "Central 95 linear sample" if label == "Central 95%" else "Central 90 linear sample"
        linear_wald_sheet = "Central 95 linear Wald test" if label == "Central 95%" else "Central 90 linear Wald test"
        out[linear_sample_sheet].append(linear_row)
        _, X_linear, _, res_linear, linear_lags = linear_fit
        x_index = list(X_linear.columns).index("x")
        x_coef = float(np.asarray(res_linear.params)[x_index])
        x_var = float(np.asarray(res_linear.cov_params())[x_index, x_index])
        linear_stat = x_coef**2 / x_var if x_var > 0 else np.nan
        out[linear_wald_sheet].append({
            "Half-life": h, "N": len(linear_sample), "HAC lags": linear_lags,
            "Wald chi-square": rnd(linear_stat), "Effective df": 1,
            "p-value": rnd(chi2.sf(linear_stat, 1)) if np.isfinite(linear_stat) else np.nan
        })

        _, X, _, res, lags = fit
        R = np.zeros((len(refined), X.shape[1]))
        for i, term in enumerate(refined):
            R[i, list(X.columns).index(term)] = 1
        cr = R @ np.asarray(res.cov_params()) @ R.T
        eig, vec = np.linalg.eigh((cr + cr.T) / 2)
        tol = max(cr.shape) * np.finfo(float).eps * max(np.max(np.abs(eig)), 1.0)
        good = eig > tol
        df_eff = int(good.sum())
        restriction = R @ np.asarray(res.params)
        stat = float(np.sum((vec[:, good].T @ restriction)**2 / eig[good])) if df_eff else np.nan
        out[wald_sheet].append({"Half-life": h, "N": len(sample), "HAC lags": lags,
            "Wald chi-square": rnd(stat), "Effective df": df_eff,
            "p-value": rnd(chi2.sf(stat, df_eff)) if df_eff else np.nan})
        d["Extreme dummy"] = (~keep).astype(int)
        out[test_sheet].append(pooled_difference_test(d, refined, "Extreme dummy", "EXT"))
for h in HALF_LIVES:
    fig, ax = plt.subplots(figsize=(9, 5))
    values = est[f"x_raw_{h}"].dropna()
    ax.hist(values, bins=60, edgecolor="black", linewidth=.4)
    ax.axvline(values.mean(), color="blue", linestyle="--", label=f"Mean {values.mean():.5g}")
    ax.axvline(values.median(), color="purple", linestyle="-.", label=f"Median {values.median():.5g}")
    ax.set(title=f"Distribution of trailing-return signal | half-life {h} days",
           xlabel="Trailing-return signal x", ylabel="Frequency")
    ax.grid(alpha=.2); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(GRAPH_DIR / f"Signal_distribution_{h}d.png", dpi=300); plt.close(fig)
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(est.VIX.dropna(), bins=60, edgecolor="black", linewidth=.4)
for label, value in VIX_LEVELS.items():
    ax.axvline(value, color=VIX_COLORS[label], linewidth=1.8, label=f"{label}: {value:.2f}")
ax.set(title="Distribution of VIX", xlabel="VIX", ylabel="Frequency")
ax.grid(alpha=.2); ax.legend(frameon=False); fig.tight_layout()
fig.savefig(GRAPH_DIR / "VIX_distribution.png", dpi=300); plt.close(fig)
curve_samples = [
    ("Full sample", est, "Refined cubic"),
    ("Earnings season", est[est["Earnings season"]], "Earnings season"),
    ("Non-earnings season", est[~est["Earnings season"]], "Non-earnings season"),
    ("Pre-July-2015", est[est.Date < BREAK_DATE], "Pre-July-2015"),
    ("Post-July-2015", est[est.Date >= BREAK_DATE], "Post-July-2015")]
turning_points = []
for sample_label, sample_data, coefficient_sheet in curve_samples:
    folder = GRAPH_DIR / sample_label.replace("-", "_").replace(" ", "_")
    folder.mkdir(parents=True, exist_ok=True)
    coef_rows = {int(r["Half-life"]): r for r in out[coefficient_sheet]}
    for h in HALF_LIVES:
        xobs = sample_data[f"x_raw_{h}"].dropna()
        if xobs.empty: continue
        xmin, xmax = float(xobs.min()), float(xobs.max())
        grid = np.linspace(xmin, xmax, 350)
        coef = coef_rows[h]
        fig, ax = plt.subplots(figsize=(10, 6))
        for side in ["Upside", "Downside"]:
            xgrid = grid[grid >= 0] if side == "Upside" else grid[grid <= 0]
            if xgrid.size == 0: continue
            for vix_label, m in VIX_LEVELS.items():
                ax.plot(xgrid, curve(coef, xgrid, m, side), color=VIX_COLORS[vix_label],
                        linestyle="-", linewidth=2.2,
                        label=f"{vix_label} (VIX {m:.2f})" if side == "Upside" else "_nolegend_")
                if side == "Upside":
                    linear = coef["x+"] + coef["Mx+"]*m
                    cubic = coef["Mx+3"]*m
                else:
                    linear = coef["x-"] + coef["Mx-"]*m
                    cubic = coef["Mx-3"]*m
                # Stationary point of b(x) = (beta_x + beta_Mx*M)*x + beta_Mx3*M*x^3:
                # b'(x) = linear + 3*cubic*x^2. Record every scenario, including
                # those with no real stationary point, so the worksheet is never blank.
                ratio = -linear / (3 * cubic) if np.isfinite(cubic) and cubic != 0 else np.nan
                has_real_turning_point = bool(np.isfinite(ratio) and ratio > 0)
                root = float(np.sqrt(ratio)) if has_real_turning_point else np.nan
                r = root if side == "Upside" else -root
                turning_points.append({"Sample": sample_label, "Half-life": h,
                    "Direction": side, "VIX scenario": vix_label, "VIX": rnd(m),
                    "Turning point x": rnd(r) if has_real_turning_point else np.nan,
                    "Empirical x percentile": rnd(100*(xobs <= r).mean()) if has_real_turning_point else np.nan,
                    "Observed x minimum": rnd(xmin), "Observed x maximum": rnd(xmax),
                    "Within observed x range": bool(xmin <= r <= xmax) if has_real_turning_point else False,
                    "Status": "Real turning point" if has_real_turning_point else "No real turning point (derivative has no nonzero real root)"})
        ax.axhline(0, color="black", linewidth=.8); ax.axvline(0, color="black", linewidth=.8)
        ax.set(title=f"{sample_label}: refined cubic response | half-life {h} days",
               xlabel="Trailing-return signal x", ylabel="Conditional signal contribution b(x, VIX)")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=.25); ax.legend(frameon=False, ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(folder / f"Response_curves_{h}d.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
out["Turning points"] = turning_points
for label, qlo, qhi in [("Central 95%", .025, .975), ("Central 90%", .05, .95)]:
    folder = GRAPH_DIR / f"Full_vs_{label.replace(' ', '')}"
    folder.mkdir(parents=True, exist_ok=True)
    for h in HALF_LIVES:
        d = rename_signal(est, h)
        lower, upper = est[f"x_raw_{h}"].quantile([qlo, qhi])
        sample = d.loc[d[f"x_raw_{h}"].between(lower, upper, inclusive="both")]
        row_c, _ = regression_row(sample, refined, h)
        row_f = next(r for r in out["Refined cubic"] if r["Half-life"] == h)
        grid = np.linspace(float(sample[f"x_raw_{h}"].min()), float(sample[f"x_raw_{h}"].max()), 350)
        fig, ax = plt.subplots(figsize=(10, 6))
        for side in ["Upside", "Downside"]:
            xs = grid[grid >= 0] if side == "Upside" else grid[grid <= 0]
            if not xs.size: continue
            for vix_label, m in VIX_LEVELS.items():
                ax.plot(xs, curve(row_f, xs, m, side), color=VIX_COLORS[vix_label],
                        linestyle="-", linewidth=2.5, alpha=1.0, label="_nolegend_")
                ax.plot(xs, curve(row_c, xs, m, side), color=VIX_COLORS[vix_label],
                        linestyle="--", linewidth=1.35, alpha=0.62, label="_nolegend_")
        legend_handles = [
            Line2D([0], [0], color="black", linestyle="-", linewidth=2.5, label="Full sample"),
            Line2D([0], [0], color="black", linestyle="--", linewidth=1.35, label=label),
        ] + [
            Line2D([0], [0], color=VIX_COLORS[vix_label], linestyle="-", linewidth=2.5,
                   label=f"{vix_label} (VIX {m:.2f})")
            for vix_label, m in VIX_LEVELS.items()
        ]
        ax.axhline(0, color="black", linewidth=.8); ax.axvline(0, color="black", linewidth=.8)
        ax.set(title=f"Full vs {label} signal sample | half-life {h} days",
               xlabel="Trailing-return signal x", ylabel="Conditional signal contribution b(x, VIX)")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(alpha=.25); ax.legend(handles=legend_handles, frameon=False, ncol=2, fontsize=7)
        fig.tight_layout(); fig.savefig(folder / f"Full_vs_{label.replace(' ', '')}_{h}d.png",
                                        dpi=300, bbox_inches="tight"); plt.close(fig)
        
# ── RVI ──
est_m2 = df.loc[
    df["Volume_AplusC"].notna() & df["SPX"].notna() & df["RVI"].notna() & df["y"].notna()
].copy()
if est_m2.empty:
    raise ValueError("No usable RVI estimation observations.")

# Re-estimate the refined cubic VIX model on the RVI estimation sample.
# This makes the VIX and RVI model fit statistics directly comparable by period.
est_vix_rvi_sample = est_m2.loc[est_m2["VIX"].notna()].copy()
if est_vix_rvi_sample.empty:
    raise ValueError("No usable VIX observations within the RVI estimation sample.")
for h in HALF_LIVES:
    d = est_vix_rvi_sample.copy()
    x = d[f"x_volume_raw_{h}"]
    d["x+"] = x.clip(lower=0)
    d["x-"] = x.clip(upper=0)
    d["Mx+"] = d["VIX"] * d["x+"]
    d["Mx-"] = d["VIX"] * d["x-"]
    d["Mx+3"] = d["VIX"] * d["x+"]**3
    d["Mx-3"] = d["VIX"] * d["x-"]**3
    add_regression(d, refined, h, "VIX refined cubic - RVI sample")

# Pearson and Spearman correlations on the common RVI-available sample.
# Both moderators are paired with the same four-year-initialized trailing-return signal.
for h in HALF_LIVES:
    corr_data = est_vix_rvi_sample[["VIX", "RVI", f"x_volume_raw_{h}"]].replace(
        [np.inf, -np.inf], np.nan).dropna()
    x_col = f"x_volume_raw_{h}"
    vix_pearson, vix_pearson_p = pearsonr(corr_data["VIX"], corr_data[x_col])
    vix_spearman, vix_spearman_p = spearmanr(corr_data["VIX"], corr_data[x_col])
    rvi_pearson, rvi_pearson_p = pearsonr(corr_data["RVI"], corr_data[x_col])
    rvi_spearman, rvi_spearman_p = spearmanr(corr_data["RVI"], corr_data[x_col])
    out["Signal correlations"].extend([
        {"Moderator": "VIX", "Half-life": h, "N": len(corr_data),
         "Pearson correlation with x": rnd(vix_pearson), "Pearson p-value": rnd(vix_pearson_p),
         "Spearman rank correlation with x": rnd(vix_spearman), "Spearman p-value": rnd(vix_spearman_p)},
        {"Moderator": "RVI", "Half-life": h, "N": len(corr_data),
         "Pearson correlation with x": rnd(rvi_pearson), "Pearson p-value": rnd(rvi_pearson_p),
         "Spearman rank correlation with x": rnd(rvi_spearman), "Spearman p-value": rnd(rvi_spearman_p)}
    ])

# Correlation between VIX and RVI themselves, on the same common-period sample.
moderator_pair = est_vix_rvi_sample[["VIX", "RVI"]].replace(
    [np.inf, -np.inf], np.nan).dropna()
mod_pearson, mod_pearson_p = pearsonr(moderator_pair["VIX"], moderator_pair["RVI"])
mod_spearman, mod_spearman_p = spearmanr(moderator_pair["VIX"], moderator_pair["RVI"])
out["Moderator correlations"].append({
    "N": len(moderator_pair),
    "Pearson correlation (VIX, RVI)": rnd(mod_pearson),
    "Pearson p-value": rnd(mod_pearson_p),
    "Spearman rank correlation (VIX, RVI)": rnd(mod_spearman),
    "Spearman p-value": rnd(mod_spearman_p)
})

m2_cubic_terms = ["x+", "x+3", "RVIx+", "RVIx+3",
                  "x-", "x-3", "RVIx-", "RVIx-3"]
m2_refined_terms = ["x+", "RVIx+", "RVIx+3", "x-", "RVIx-", "RVIx-3"]
m2_refined_tests = {
    "Positive": ["x+", "RVIx+", "RVIx+3"],
    "Negative": ["x-", "RVIx-", "RVIx-3"],
    "All four linear terms": ["x+", "RVIx+", "x-", "RVIx-"],
    "Standalone linear terms": ["x+", "x-"],
    "RVI-interacted linear terms": ["RVIx+", "RVIx-"],
    "RVI-interacted cubic terms": ["RVIx+3", "RVIx-3"],
    "All RVI interaction terms": ["RVIx+","RVIx-","RVIx+3","RVIx-3"],
    "All signal terms": m2_refined_terms}
m2_refined_wald = {}
m2_cubic_rows = {}
m2_refined_rows = {}
for h in HALF_LIVES:
    d = est_vix_rvi_sample.copy()
    d["x"] = d[f"x_volume_raw_{h}"]
    d["x+"] = d[f"x_volume+_{h}"]
    d["x+3"] = d[f"x_volume+3_{h}"]
    d["x-"] = d[f"x_volume-_{h}"]
    d["x-3"] = d[f"x_volume-3_{h}"]
    d["RVIx+"] = d["RVI"] * d["x+"]
    d["RVIx+3"] = d["RVI"] * d["x+3"]
    d["RVIx-"] = d["RVI"] * d["x-"]
    d["RVIx-3"] = d["RVI"] * d["x-3"]
    add_regression(d, m2_cubic_terms, h, "RVI cubic interacted", "RVI cubic BP test")
    m2_cubic_rows[h] = out["RVI cubic interacted"][-1]
    add_regression(d, m2_refined_terms, h, "RVI refined cubic interacted",
                   "RVI refined cubic BP test")
    m2_refined_rows[h] = out["RVI refined cubic interacted"][-1]
    _, Xr, olsr, resr, lagr = hac_fit(d, m2_refined_terms)
    namesr, covr = list(Xr.columns), np.asarray(resr.cov_params())
    tests_row = {"Half-life": h, "N": len(Xr), "HAC lags": lagr}
    for test_label, test_terms in m2_refined_tests.items():
        R = np.zeros((len(test_terms), len(namesr)))
        for i, term in enumerate(test_terms):
            R[i, namesr.index(term)] = 1
        cr = (R @ covr @ R.T + (R @ covr @ R.T).T) / 2
        eig, vec = np.linalg.eigh(cr)
        tol = max(cr.shape) * np.finfo(float).eps * max(np.max(np.abs(eig)), 1.0)
        keep = eig > tol
        df_eff = int(keep.sum())
        restriction = R @ np.asarray(resr.params)
        stat = float(np.sum((vec[:, keep].T @ restriction)**2 / eig[keep])) if df_eff else np.nan
        pval = float(chi2.sf(stat, df_eff)) if df_eff else np.nan
        tests_row.update({f"{test_label}: Wald chi-square": rnd(stat),
                          f"{test_label}: effective df": df_eff,
                          f"{test_label}: p-value": rnd(pval)})
    out["RVI refined cubic Wald tests"].append(tests_row)
m2_refined_curve_dir = GRAPH_DIR / "Volume_cubic_refined"
m2_refined_curve_dir.mkdir(parents=True, exist_ok=True)
for h in HALF_LIVES:
    xobs = est_m2[f"x_volume_raw_{h}"].dropna()
    if xobs.empty:
        continue
    grid = np.linspace(float(xobs.min()), float(xobs.max()), 350)
    coef = m2_refined_rows[h]
    fig, ax = plt.subplots(figsize=(10, 6))
    for side in ["Upside", "Downside"]:
        xs = grid[grid >= 0] if side == "Upside" else grid[grid <= 0]
        if not xs.size:
            continue
        if side == "Upside":
            standalone, lin, cub = coef["x+"], coef["RVIx+"], coef["RVIx+3"]
        else:
            standalone, lin, cub = coef["x-"], coef["RVIx-"], coef["RVIx-3"]
        for label, m in RVI_LEVELS.items():
            contribution = standalone*xs + lin*m*xs + cub*m*xs**3
            ax.plot(xs, contribution, color=RVI_COLORS[label], linestyle="-",
                    linewidth=2.2, label=f"{label} (RVI {m:.4g})" if side == "Upside" else "_nolegend_")
    ax.axhline(0, color="black", linewidth=.8)
    ax.axvline(0, color="black", linewidth=.8)
    ax.set(title=f"RVI refined cubic response | half-life {h} days",
           xlabel="Trailing-return signal x",
           ylabel="Conditional signal contribution b(x, RVI)")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(alpha=.25)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(m2_refined_curve_dir / f"Volume_refined_cubic_response_{h}d.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
out["General information"].append({
    "Input file": str(IN), "Rows in input": len(df), "Estimation start": est.Date.min(),
    "Estimation end": est.Date.max(), "Estimation N": len(est), "Half-lives": str(HALF_LIVES),
    "Dependent variable": "y_t = r_(t+1) - rf_t; rf_t is the daily discrete T-bill rate",
    "Signal": "EWMA of daily SPX returns minus ERP0; computed over full extended data",
    "Earnings windows": "Target date t+1: Jan 15-Feb 15; Apr 15-May 15; Jul 15-Aug 15; Oct 15-Nov 15",
    "Period break": str(BREAK_DATE.date()), "HAC lag rule": "round(N^0.25) for each estimation sample",
    "Refined cubic terms (VIX)": str(refined),
    "Refined cubic terms (RVI)": str(m2_refined_terms),
    "Additional moderator RVI": "RVI = (Volume_AplusC / SPX) / minimum positive finite full-dataset (Volume_AplusC / SPX); constant rescaling only",
    "RVI scaling divisor": rnd(RVI_MIN),
    "Coefficient equality tests": "Pooled regressions interact the group dummy with intercept and all six refined signal terms; rank-based HAC Wald chi-square tests",
    "Extreme x definitions": "Central 95 retains x between 2.5th and 97.5th percentiles; central 90 retains between 5th and 95th percentiles",
    "Rounding": f"{SIG} significant digits"})

# ── Export ──
with pd.ExcelWriter(OUT, engine="openpyxl") as writer:
    for sheet in sheets:
        pd.DataFrame(out[sheet]).to_excel(writer, sheet_name=sheet[:31], index=False)
print(f"Saved workbook: {OUT}")
print(f"Saved graphs: {GRAPH_DIR}")
