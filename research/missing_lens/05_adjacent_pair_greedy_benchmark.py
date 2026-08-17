"""
Experiment 05: greedy blind reconstruction of two adjacent missing lenses.

Run from the ODA repository root:
    ./oda_env/bin/python research/missing_lens/05_adjacent_pair_greedy_benchmark.py

This script tests a reproducible random sample of 200 adjacent strong-interior
pairs. The detector is not given the hidden lenses' original positions or
neighbor lists. The intact neighbor graph is used only to choose evaluation
pairs that are truly adjacent.

Method:
    delete both -> refit sphere -> detect strongest hole -> insert prediction
    -> detect strongest hole again -> optimally match predictions to truth.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import Voronoi, cKDTree, ConvexHull, Delaunay
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests/d_mauritiana_ct_stack/ommatidial_data.csv"
OUTDIR = ROOT / "research/missing_lens/results"
OUTDIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 20260817
SAMPLE_SIZE = 200
MERGE_FACTOR = 0.40
ANGLE_GAP_LIMIT = 150

def parse_neighbors(text):
    return np.fromstring(str(text).strip("[]"), sep=" ", dtype=int)

def fit_sphere(xyz):
    A = np.column_stack([2 * xyz, np.ones(len(xyz))])
    b = np.sum(xyz ** 2, axis=1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    center = sol[:3]
    radius = float(np.sqrt(sol[3] + np.dot(center, center)))
    return center, radius

def surface_map(observed_xyz, truth_xyzs):
    center, _ = fit_sphere(observed_xyz)
    v = observed_xyz - center
    r = np.linalg.norm(v, axis=1)
    theta = np.arccos(np.clip(v[:, 2] / r, -1, 1))
    phi = np.arctan2(v[:, 1], v[:, 0])
    scale_phi = float(np.sin(np.median(theta)))
    points = np.column_stack([phi * scale_phi, theta])

    tv = np.atleast_2d(truth_xyzs) - center
    tr = np.linalg.norm(tv, axis=1)
    tt = np.arccos(np.clip(tv[:, 2] / tr, -1, 1))
    tp = np.arctan2(tv[:, 1], tv[:, 0])
    truths = np.column_stack([tp * scale_phi, tt])
    return points, truths

def detect_holes(points):
    vor = Voronoi(points)
    candidates = vor.vertices

    hull = ConvexHull(points)
    hull_test = Delaunay(points[hull.vertices])
    candidates = candidates[hull_test.find_simplex(candidates) >= 0]

    tree = cKDTree(points)
    all_nn, _ = tree.query(points, k=2)
    nearest_other = all_nn[:, 1]

    distances, inds = tree.query(candidates, k=6)
    local_spacing = np.median(nearest_other[inds], axis=1)
    gap_score = distances[:, 0] / local_spacing

    nearby = points[inds]
    vectors = nearby - candidates[:, None, :]
    angles = np.sort(np.arctan2(vectors[:, :, 1], vectors[:, :, 0]), axis=1)
    circular_gaps = np.diff(
        np.concatenate([angles, angles[:, :1] + 2*np.pi], axis=1),
        axis=1,
    )
    max_angle_gap = np.degrees(circular_gaps.max(axis=1))

    keep = max_angle_gap <= ANGLE_GAP_LIMIT
    candidates = candidates[keep]
    local_spacing = local_spacing[keep]
    gap_score = gap_score[keep]

    if len(candidates) == 0:
        return np.empty((0, 2)), np.empty((0,))

    eps = MERGE_FACTOR * float(np.median(local_spacing))
    cluster_ids = DBSCAN(eps=eps, min_samples=1).fit_predict(candidates)
    n_clusters = int(cluster_ids.max()) + 1

    weight_sum = np.bincount(cluster_ids, weights=gap_score, minlength=n_clusters)
    x_sum = np.bincount(
        cluster_ids, weights=gap_score*candidates[:, 0], minlength=n_clusters
    )
    y_sum = np.bincount(
        cluster_ids, weights=gap_score*candidates[:, 1], minlength=n_clusters
    )
    centers = np.column_stack([x_sum/weight_sum, y_sum/weight_sum])

    max_score = np.full(n_clusters, -np.inf)
    np.maximum.at(max_score, cluster_ids, gap_score)

    order = np.argsort(max_score)[::-1]
    return centers[order], max_score[order]

def run_pair(df, pair):
    a, b = pair
    truth = df[df["label"].isin([a, b])]
    observed = df[~df["label"].isin([a, b])]

    points, truth_points = surface_map(
        observed[["x", "y", "z"]].to_numpy(float),
        truth[["x", "y", "z"]].to_numpy(float),
    )

    tree = cKDTree(points)
    truth_nn_distances, _ = tree.query(truth_points, k=6)
    spacing = float(truth_nn_distances.mean())

    work = points.copy()
    predictions = []
    scores = []

    for _ in range(2):
        centers, hole_scores = detect_holes(work)
        if len(centers) == 0:
            return None
        predictions.append(centers[0])
        scores.append(float(hole_scores[0]))
        work = np.vstack([work, centers[0]])

    predictions = np.asarray(predictions)

    cost = np.linalg.norm(
        predictions[:, None, :] - truth_points[None, :, :], axis=2
    )
    pred_idx, truth_idx = linear_sum_assignment(cost)
    errors = cost[pred_idx, truth_idx] / spacing

    return {
        "label_a": a,
        "label_b": b,
        "error_1": float(errors[0]),
        "error_2": float(errors[1]),
        "mean_error": float(errors.mean()),
        "max_error": float(errors.max()),
        "score_first": scores[0],
        "score_second": scores[1],
    }

df = pd.read_csv(DATA)

tmp = df.copy()
tmp["neighbor_list"] = tmp["neighbors"].apply(parse_neighbors)
tmp["n_neighbors"] = tmp["neighbor_list"].apply(len)
by_label = tmp.set_index("label")

strong = []
for _, row in tmp.iterrows():
    if row["n_neighbors"] != 6:
        continue
    ns = row["neighbor_list"]
    if all(
        n in by_label.index and by_label.loc[n, "n_neighbors"] == 6
        for n in ns
    ):
        strong.append(int(row["label"]))

strong_set = set(strong)
pairs = set()
for a in strong:
    for b in by_label.loc[a, "neighbor_list"]:
        b = int(b)
        if b in strong_set:
            pairs.add(tuple(sorted((a, b))))
pairs = sorted(pairs)

rng = np.random.default_rng(RANDOM_SEED)
sample_idx = np.sort(
    rng.choice(len(pairs), size=min(SAMPLE_SIZE, len(pairs)), replace=False)
)
sample_pairs = [pairs[i] for i in sample_idx]

records = [run_pair(df, pair) for pair in sample_pairs]
records = [r for r in records if r is not None]
results = pd.DataFrame(records)
results.to_csv(
    OUTDIR / "05_adjacent_pair_greedy_results.csv",
    index=False
)

print("Adjacent pairs available:", len(pairs))
print("Pairs tested:", len(results))
print(
    "Both <10% spacing:",
    100 * (results["max_error"] < 0.10).mean(),
    "%"
)
print(
    "Both <20% spacing:",
    100 * (results["max_error"] < 0.20).mean(),
    "%"
)
print(
    "Both <30% spacing:",
    100 * (results["max_error"] < 0.30).mean(),
    "%"
)
print(
    "Median worst-lens error:",
    100 * results["max_error"].median(),
    "%"
)
print(
    "90th-percentile worst-lens error:",
    100 * results["max_error"].quantile(.90),
    "%"
)
