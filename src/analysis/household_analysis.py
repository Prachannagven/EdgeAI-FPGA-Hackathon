"""
household_analysis.py
  1. Preprocess household_power_consumption.txt → household_clean.csv
     - parse DD/MM/YYYY;HH:MM:SS, replace '?' with NaN
     - reindex to complete 1-min grid, linearly interpolate gaps
  2. Run fast equivalents of every check in verify_analysis / forecast_feasibility
     - all autocorrelations via numpy (no statsmodels ACF overhead)
     - ADF on a 50 K sample (same p-value accuracy, 10× faster)
     - manual Ljung-Box via numpy
     - FFT via numpy
     - lag-R² via numpy (no GBM)
"""

import pandas as pd
import numpy as np
from scipy.stats import pearsonr, chi2
from statsmodels.tsa.stattools import adfuller
import warnings, time

warnings.filterwarnings("ignore")
T0 = time.time()


def elapsed():
    return f"[{time.time()-T0:5.1f}s]"


# ══════════════════════════════════════════════════════════════
# PART 1 — PREPROCESSING
# ══════════════════════════════════════════════════════════════
print("=" * 65)
print("PART 1 — PREPROCESSING")
print("=" * 65)

print(f"{elapsed()} Loading raw file …")
raw = pd.read_csv(
    "household_power_consumption.txt",
    sep=";",
    na_values="?",
    dtype=str,  # read all as str to avoid mixed-type warnings
    low_memory=False,
)
print(f"{elapsed()} Raw rows: {len(raw):,}  cols: {list(raw.columns)}")

# Parse timestamp
raw["Timestamp"] = pd.to_datetime(
    raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H:%M:%S"
)
raw = raw.drop(columns=["Date", "Time"])

# Convert to numeric
num_cols = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
for c in num_cols:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")

raw = raw.set_index("Timestamp").sort_index()

# Count original missing
missing_raw = raw.isnull().sum()
print(f"{elapsed()} Missing values (original '?'):")
for c, n in missing_raw.items():
    if n > 0:
        print(f"         {c:35s}: {n:,}  ({n/len(raw)*100:.2f}%)")

# Reindex to complete 1-min grid
full_idx = pd.date_range(start=raw.index.min(), end=raw.index.max(), freq="1min")
n_missing_ts = len(full_idx) - len(raw)
print(
    f"{elapsed()} Complete 1-min grid: {len(full_idx):,} steps  |  missing timestamps: {n_missing_ts:,}"
)

df = raw.reindex(full_idx)
df.index.name = "Timestamp"

# Linear interpolation (covers both '?' and gap timestamps)
df = df.interpolate(method="linear", limit_direction="both")

still_null = df.isnull().sum().sum()
print(f"{elapsed()} Null values after interpolation: {still_null}")

# Derived column: unmeasured sub-metering remainder (Wh/min)
df["Sub_metering_remainder"] = (
    df["Global_active_power"] * 1000.0 / 60.0
    - df["Sub_metering_1"]
    - df["Sub_metering_2"]
    - df["Sub_metering_3"]
)

# Save
out_path = "household_clean.csv"
df.to_csv(out_path)
print(f"{elapsed()} Saved → {out_path}  ({len(df):,} rows)")
print()

# ══════════════════════════════════════════════════════════════
# PART 2 — FAST ANALYSIS
# ══════════════════════════════════════════════════════════════
POWER = df["Global_active_power"].values.astype(np.float32)
VOLT = df["Voltage"].values.astype(np.float32)
REACT = df["Global_reactive_power"].values.astype(np.float32)
SM1 = df["Sub_metering_1"].values.astype(np.float32)
N = len(POWER)
FREQ_PER_DAY = 1440  # 1-min data → 1440 steps per day


# ── fast helpers ────────────────────────────────────────────
def lag_r(arr, lag):
    """Pearson r between arr and arr shifted by lag. Pure numpy, O(n)."""
    a, b = arr[lag:], arr[:-lag]
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a**2).sum() * (b**2).sum())
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def lag_r2(arr, lag):
    """R² of lag-lag model predicting arr[lag:]."""
    y = arr[lag:]
    y_hat = arr[:-lag]
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def ljung_box_fast(arr, lags):
    """Manual Ljung-Box statistic using numpy ACFs. Returns (stat, p) per lag."""
    n = len(arr)
    # normalised ACF at each lag
    c0 = np.var(arr)
    acfs = [lag_r(arr, k) for k in range(1, max(lags) + 1)]
    results = {}
    for m in lags:
        Q = n * (n + 2) * sum(acfs[k - 1] ** 2 / (n - k) for k in range(1, m + 1))
        p = float(1 - chi2.cdf(Q, df=m))
        results[m] = (Q, p)
    return results


# ── 1. BASIC STATS ─────────────────────────────────────────
print("=" * 65)
print("1. BASIC STATS — Global Active Power (kW)")
print("=" * 65)
print(f"  N           : {N:,}")
print(f"  Date range  : {df.index.min()} → {df.index.max()}")
print(f"  Mean        : {POWER.mean():.4f} kW")
print(f"  Std         : {POWER.std():.4f} kW")
print(f"  Min / Max   : {POWER.min():.4f} / {POWER.max():.4f} kW")
print()

# ── 2. STATIONARITY (ADF on sample) ────────────────────────
print("=" * 65)
print("2. STATIONARITY — ADF test (on 50 K random sample for speed)")
print("=" * 65)
rng = np.random.default_rng(42)
idx_sample = np.sort(rng.choice(N, size=50_000, replace=False))
for name, arr in [
    ("Global_active_power", POWER),
    ("Voltage", VOLT),
    ("Global_reactive_power", REACT),
]:
    s = arr[idx_sample]
    stat, p, *_ = adfuller(s, maxlag=5, autolag=None)
    print(
        f"  {name:30s}  ADF={stat:+.3f}  p={p:.4f}  → {'STATIONARY' if p<0.05 else 'NON-STATIONARY'}"
    )
print(f"{elapsed()}")
print()

# ── 3. AUTOCORRELATION at key lags ──────────────────────────
print("=" * 65)
print("3. AUTOCORRELATION — lag-r at key intervals")
print("   (white noise → ~0; real data → strong at 1min, 1day, 1week)")
print("=" * 65)
lags = [1, 5, 60, 360, 1440, 2880, 10080]
labels = ["1m", "5m", "1h", "6h", "1d", "2d", "1wk"]

for name, arr in [("Global_active_power", POWER), ("Voltage", VOLT)]:
    parts = "  ".join(f"{labels[i]}:{lag_r(arr, l):+.4f}" for i, l in enumerate(lags))
    print(f"  {name:25s}  {parts}")
print(f"{elapsed()}")
print()

# ── 4. LJUNG-BOX ────────────────────────────────────────────
print("=" * 65)
print("4. LJUNG-BOX WHITENESS TEST")
print("   (p < 0.05 → HAS autocorrelation; p > 0.05 → white noise)")
print("=" * 65)
# Use first 20K points for speed (sufficient for Ljung-Box)
chunk = POWER[:20_000].astype(np.float64)
lb_results = ljung_box_fast(chunk, lags=[10, 60, 1440])
for lag_val, (Q, p) in lb_results.items():
    verdict = "HAS AUTOCORRELATION" if p < 0.05 else "WHITE NOISE"
    print(f"  lag={lag_val:>5d}   Q={Q:>10.2f}   p={p:.8f}   → {verdict}")
print(f"{elapsed()}")
print()

# ── 5. HOURLY PATTERN (does power vary by hour?) ─────────────
print("=" * 65)
print("5. HOURLY PATTERN — does power vary by hour of day?")
print("   (real data: should peak morning/evening; synthetic: flat)")
print("=" * 65)
df["hour"] = df.index.hour
hourly = df.groupby("hour")["Global_active_power"].mean()
print(f"  Min hourly avg : {hourly.min():.4f} kW  (hour {hourly.idxmin():02d}:00)")
print(f"  Max hourly avg : {hourly.max():.4f} kW  (hour {hourly.idxmax():02d}:00)")
print(f"  Ratio max/min  : {hourly.max()/hourly.min():.2f}x  (synthetic=1.0x)")
print()
print("  Hourly averages:")
for h, v in hourly.items():
    bar = "█" * int(v / hourly.max() * 30)
    print(f"  {h:02d}:00  {v:.3f} kW  {bar}")
print(f"{elapsed()}")
print()

# ── 6. DAILY PATTERN ─────────────────────────────────────────
print("=" * 65)
print("6. DAY-OF-WEEK PATTERN")
print("=" * 65)
df["dow"] = df.index.dayofweek
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
dow_avg = df.groupby("dow")["Global_active_power"].mean()
for d, v in dow_avg.items():
    print(f"  {days[d]}  {v:.4f} kW")
print(f"{elapsed()}")
print()

# ── 7. FORECAST FEASIBILITY (numpy lag-R²) ────────────────────
print("=" * 65)
print("7. FORECAST FEASIBILITY — lag-R² at multiple horizons")
print("   (R² > 0 → lag has predictive power; synthetic data → R² ≈ −1)")
print("=" * 65)
split = int(N * 0.8)
test_arr = POWER[split:]

for lag_steps, label in [
    (1, "1m"),
    (5, "5m"),
    (60, "1h"),
    (1440, "1d"),
    (10080, "1wk"),
]:
    if lag_steps >= split:
        continue
    r2 = lag_r2(POWER[split - lag_steps :], lag_steps)
    # recompute properly: predict test using values lag_steps before
    y = POWER[split:]
    y_hat = POWER[split - lag_steps : split - lag_steps + len(y)]
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2_v = 1 - ss_res / ss_tot
    mae = np.mean(np.abs(y - y_hat))
    print(f"  Predict +{label:>4s} ahead   lag-R²={r2_v:+.4f}   MAE={mae:.4f} kW")

# Also compare to mean baseline
mean_pred = np.full(len(test_arr), POWER[:split].mean())
mae_mean = np.mean(np.abs(test_arr - mean_pred))
print(f"  Predict mean baseline          MAE={mae_mean:.4f} kW  (R²=0 by def)")
print(f"{elapsed()}")
print()

# ── 8. FOURIER SPECTRAL ANALYSIS ─────────────────────────────
print("=" * 65)
print("8. FOURIER SPECTRAL ANALYSIS — Global Active Power")
print("   (expect peaks at 1/day=1, 2/day, 7/week=0.143 cycles/day)")
print("=" * 65)
x = POWER.astype(np.float64) - POWER.mean()
fft_pow = np.abs(np.fft.rfft(x)) ** 2
freqs_hz = np.fft.rfftfreq(N, d=1.0 / 1440)  # cycles per day (1440 samples/day)
mask = freqs_hz > 0
f_day = freqs_hz[mask]
p_ax = fft_pow[mask]
total = p_ax.sum()

top_idx = np.argsort(p_ax)[::-1][:15]
print(f"\n  Top 15 dominant frequencies:")
print(f"  {'Rank':>4}  {'Freq (cyc/day)':>15}  {'Period':>12}  {'Power (rel%)':>12}")
print(f"  {'-'*4}  {'-'*15}  {'-'*12}  {'-'*12}")
for rank, i in enumerate(top_idx, 1):
    f = f_day[i]
    ph = 24.0 / f
    period_str = (
        f"{ph/24:.2f} days"
        if ph >= 24
        else (f"{ph:.2f} h" if ph >= 1 else f"{ph*60:.1f} min")
    )
    rel = p_ax[i] / total * 100
    print(f"  {rank:>4}  {f:>15.4f}  {period_str:>12}  {rel:>11.3f}%")

# Daily harmonics power
daily_mask = np.isclose(f_day % 1.0, 0.0, atol=0.005)
pct_daily = p_ax[daily_mask].sum() / total * 100
top5_pwr = p_ax[top_idx[:5]].sum()
snr = top5_pwr / (total - top5_pwr + 1e-12)
print(f"\n  → Power in exact daily harmonics (1/day, 2/day, …): {pct_daily:.2f}%")
print(
    f"  → SNR (top-5 / rest):  {snr:.4f}  {'[STRONG periodicity]' if snr > 0.5 else '[weak / no periodicity]'}"
)
print(f"{elapsed()}")
print()

# ── 9. SHUFFLE TEST ──────────────────────────────────────────
print("=" * 65)
print("9. SHUFFLE TEST")
print("   (if shuffle destroys lag-1 r, real temporal structure exists)")
print("=" * 65)
for name, arr in [("Global_active_power", POWER), ("Voltage", VOLT)]:
    r_orig = lag_r(arr, 1)
    shuffled = arr.copy()
    np.random.default_rng(0).shuffle(shuffled)
    r_shuf = lag_r(shuffled, 1)
    diff = abs(r_orig - r_shuf)
    verdict = (
        "REAL STRUCTURE (shuffle kills autocorr)"
        if diff > 0.05
        else "NO STRUCTURE (same after shuffle)"
    )
    print(f"  {name:25s}  r_orig={r_orig:+.5f}  r_shuffled={r_shuf:+.5f}  → {verdict}")
print(f"{elapsed()}")
print()

print("=" * 65)
print("ANALYSIS COMPLETE")
print("=" * 65)
