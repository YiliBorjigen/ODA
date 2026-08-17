"""
Experiment 01: Oracle centroid baseline.

Question:
If one ommatidium disappears, but we already know which six ommatidia
surrounded it, how accurately can we reconstruct its 3D centre?

This is deliberately an easy/oracle benchmark.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests/d_mauritiana_ct_stack/ommatidial_data.csv"


def parse_neighbors(text):
    return np.fromstring(
        str(text).strip("[]"),
        sep=" ",
        dtype=int,
    )


df = pd.read_csv(DATA)

df["neighbor_list"] = df["neighbors"].apply(parse_neighbors)
df["n_neighbors"] = df["neighbor_list"].apply(len)

by_label = df.set_index("label")


# Select strong interior lenses:
# target has 6 neighbors, and every one of those neighbors also has 6.
good = []

for _, row in df.iterrows():

    if row["n_neighbors"] != 6:
        continue

    neighbors = row["neighbor_list"]

    if all(
        n in by_label.index
        and by_label.loc[n, "n_neighbors"] == 6
        for n in neighbors
    ):
        good.append(int(row["label"]))


results = []

for label in good:

    true_xyz = by_label.loc[
        label, ["x", "y", "z"]
    ].to_numpy(dtype=float)

    neighbors = by_label.loc[label, "neighbor_list"]

    neighbor_xyz = by_label.loc[
        neighbors, ["x", "y", "z"]
    ].to_numpy(dtype=float)

    # Pretend the target is absent.
    # Baseline prediction = centroid of its 6 neighbors.
    predicted_xyz = neighbor_xyz.mean(axis=0)

    error = np.linalg.norm(predicted_xyz - true_xyz)

    local_spacing = np.linalg.norm(
        neighbor_xyz - true_xyz,
        axis=1,
    ).mean()

    results.append({
        "label": label,
        "error": error,
        "local_spacing": local_spacing,
        "normalized_error": error / local_spacing,
    })


res = pd.DataFrame(results)


print("N tested:", len(res))

print("\nNORMALIZED ERROR")
print("mean:  ", 100 * res["normalized_error"].mean(), "%")
print("median:", 100 * res["normalized_error"].median(), "%")
print("90%:   ", 100 * res["normalized_error"].quantile(0.90), "%")
print("95%:   ", 100 * res["normalized_error"].quantile(0.95), "%")

print("\nSUCCESS RATES")
print("< 5% spacing:",
      100 * (res["normalized_error"] < 0.05).mean(), "%")
print("<10% spacing:",
      100 * (res["normalized_error"] < 0.10).mean(), "%")
print("<20% spacing:",
      100 * (res["normalized_error"] < 0.20).mean(), "%")

print("\nWorst 5:")
print(
    res.nlargest(5, "normalized_error")
       .to_string(index=False)
)
