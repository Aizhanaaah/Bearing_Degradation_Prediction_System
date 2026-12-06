
import numpy as np
import pandas as pd

from data_loader import load_features
from validation import evaluate_indicator, PROCESSED_DIR

FAILED = {
    "T1_B3": ("1st_test", 3, "Bx_3", "abs_mean"),
    "T1_B4": ("1st_test", 4, "Bx_4", "abs_mean"),
    "T2_B1": ("2nd_test", 1, "B1", "shape_factor"),
    "T3_B3": ("3rd_test", 3, "B3", "shape_factor"),
}
SINGLE_FEATURES = ["rms", "kurtosis"]  # classic features, plus the best-ranked one


def prepare_like_hi(values):
    """Min-max normalise and align the direction, as in construct_health_indicator()."""
    values = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    lo, hi = np.nanmin(values), np.nanmax(values)
    if np.isclose(hi, lo):
        return None
    norm = (values - lo) / (hi - lo)
    valid = np.isfinite(norm)
    r = np.corrcoef(norm[valid], np.arange(len(norm))[valid])[0, 1]
    return 1.0 - norm if r < 0 else norm


rows = []
for bearing_id, (dataset, number, channel, best) in FAILED.items():
    his = pd.read_csv(PROCESSED_DIR / dataset / "health_indicators.csv")
    features = load_features(dataset)

    candidates = [
        ("HI (raw)", his[f"Bearing_{number}_HI_raw"].to_numpy()),
        ("HI (smoothed)", his[f"Bearing_{number}_HI_smoothed"].to_numpy()),
    ]
    for name in dict.fromkeys(SINGLE_FEATURES + [best]):  # keeps order, no duplicates
        prepared = prepare_like_hi(features[f"{channel}_{name}"])
        if prepared is not None:
            label = f"{name} ({channel})" + (" *" if name == best else "")
            candidates.append((label, prepared))

    for label, values in candidates:
        m = evaluate_indicator(values)
        rows.append({
            "bearing": bearing_id,
            "indicator": label,
            "signed_monotonicity": m["monotonicity"],
            "spearman_rho": m["spearman_rho"],
            "dynamic_range": m["HI_range"],
            "endpoint_change": m["endpoint_change"],
            "normalised_roughness": m["normalized_roughness"],
        })

table = pd.DataFrame(rows)
out = PROCESSED_DIR / "hi_vs_features.csv"
table.to_csv(out, index=False, float_format="%.3f")
print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print(f"\nSaved: {out}   (* = best-ranked feature of the channel)")