"""
Experiment 08: unknown-count reconstruction of 3–5 adjacent missing lenses.

Question
--------
If a contiguous patch of 3, 4, or 5 ommatidia disappears, can the detector
infer BOTH:
    1) how many lenses are missing, and
    2) approximately where they were?

This is deliberately a simple baseline. It extends the single-hole detector
by iteratively inserting the strongest blind hole until the remaining
strongest gap looks no more abnormal than ordinary intact-eye gaps.

Scientific separation
---------------------
The intact neighbor graph is used ONLY to construct synthetic connected
evaluation patches. It is never supplied to the blind detector.

Development cohort:
    30 connected patches for each hidden count (3, 4, 5).
    Used only to select the stopping threshold.

Independent holdout:
    50 different connected patches for each hidden count.
    Evaluated once after the threshold is frozen.

Run from the ODA repository root:
    ./oda_env/bin/python research/missing_lens/08_unknown_count_3to5_baseline.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import Voronoi, cKDTree, ConvexHull, Delaunay
from sklearn.cluster import DBSCAN

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests/d_mauritiana_ct_stack/ommatidial_data.csv"
OUTDIR = ROOT / "research/missing_lens/results"
OUTDIR.mkdir(parents=True, exist_ok=True)

HIDDEN_COUNTS = (3, 4, 5)
PATCHES_PER_COUNT = 120
DEVELOPMENT_PER_COUNT = 30
HOLDOUT_PER_COUNT = 50
MAX_INSERTIONS = 8

PATCH_SEED_BASE = 20260830
THRESHOLD_GRID = np.arange(0.82, 0.951, 0.005)

MERGE_FACTOR = 0.40
ANGLE_GAP_LIMIT = 150


def parse_neighbors(text):
    return np.fromstring(str(text).strip("[]"), sep=" ", dtype=int)


def fit_sphere(xyz):
    A = np.column_stack([2 * xyz, np.ones(len(xyz))])
    b = np.sum(xyz ** 2, axis=1)
    solution, *_ = np.linalg.lstsq(A, b, rcond=None)
    center = solution[:3]
    radius = float(np.sqrt(solution[3] + np.dot(center, center)))
    return center, radius


def surface_map(observed_xyz, truth_xyzs):
    center, _ = fit_sphere(observed_xyz)

    vectors = observed_xyz - center
    radii = np.linalg.norm(vectors, axis=1)

    theta = np.arccos(np.clip(vectors[:, 2] / radii, -1, 1))
    phi = np.arctan2(vectors[:, 1], vectors[:, 0])

    phi_scale = float(np.sin(np.median(theta)))
    points = np.column_stack([phi * phi_scale, theta])

    truth_vectors = np.atleast_2d(truth_xyzs) - center
    truth_radii = np.linalg.norm(truth_vectors, axis=1)

    truth_theta = np.arccos(
        np.clip(truth_vectors[:, 2] / truth_radii, -1, 1)
    )
    truth_phi = np.arctan2(truth_vectors[:, 1], truth_vectors[:, 0])

    truth_points = np.column_stack([
        truth_phi * phi_scale,
        truth_theta,
    ])

    return points, truth_points


def strongest_physical_hole(points):
    """
    Return the strongest blind physical empty-region hypothesis.
    """
    vor = Voronoi(points)
    candidates = vor.vertices

    hull = ConvexHull(points)
    hull_test = Delaunay(points[hull.vertices])

    candidates = candidates[
        hull_test.find_simplex(candidates) >= 0
    ]

    tree = cKDTree(points)

    nearest_distances, _ = tree.query(points, k=2)
    nearest_other = nearest_distances[:, 1]

    distances, indices = tree.query(candidates, k=6)

    local_spacing = np.median(
        nearest_other[indices],
        axis=1,
    )

    gap_score = distances[:, 0] / local_spacing

    nearby = points[indices]
    vectors = nearby - candidates[:, None, :]

    angles = np.sort(
        np.arctan2(vectors[:, :, 1], vectors[:, :, 0]),
        axis=1,
    )

    circular_gaps = np.diff(
        np.concatenate([
            angles,
            angles[:, :1] + 2 * np.pi,
        ], axis=1),
        axis=1,
    )

    max_angle_gap = np.degrees(circular_gaps.max(axis=1))

    keep = max_angle_gap <= ANGLE_GAP_LIMIT

    candidates = candidates[keep]
    local_spacing = local_spacing[keep]
    gap_score = gap_score[keep]

    if len(candidates) == 0:
        return None

    merge_radius = (
        MERGE_FACTOR
        * float(np.median(local_spacing))
    )

    cluster_ids = DBSCAN(
        eps=merge_radius,
        min_samples=1,
    ).fit_predict(candidates)

    best = None

    for cluster_id in np.unique(cluster_ids):
        use = cluster_ids == cluster_id

        vertices = candidates[use]
        scores = gap_score[use]

        center = np.average(
            vertices,
            axis=0,
            weights=scores,
        )

        score = float(scores.max())

        if best is None or score > best["score"]:
            best = {
                "center": center,
                "score": score,
            }

    return best


def insertion_sequence(df, hidden_labels):
    """
    Hide a connected patch, then repeatedly insert the strongest detected hole.

    The full score sequence is generated on development cases so that a
    stopping threshold can be chosen without looking at holdout outcomes.
    """
    truth = df[df["label"].isin(hidden_labels)]
    observed = df[~df["label"].isin(hidden_labels)]

    points, truth_points = surface_map(
        observed[["x", "y", "z"]].to_numpy(float),
        truth[["x", "y", "z"]].to_numpy(float),
    )

    evaluation_tree = cKDTree(points)

    truth_neighbor_distances, _ = evaluation_tree.query(
        truth_points,
        k=6,
    )

    evaluation_spacing = float(
        truth_neighbor_distances.mean()
    )

    work = points.copy()
    predictions = []
    scores = []

    for _ in range(MAX_INSERTIONS):
        hole = strongest_physical_hole(work)

        if hole is None:
            break

        predictions.append(hole["center"])
        scores.append(hole["score"])

        work = np.vstack([
            work,
            hole["center"],
        ])

    return {
        "truth_points": truth_points,
        "predictions": np.asarray(predictions),
        "scores": np.asarray(scores),
        "spacing": evaluation_spacing,
    }


def count_from_scores(scores, threshold):
    """
    Stop at the first iteration whose strongest gap is below threshold.
    """
    for index, score in enumerate(scores):
        if score < threshold:
            return index

    return len(scores)


def build_strong_graph(df):
    working = df.copy()

    working["neighbor_list"] = (
        working["neighbors"]
        .apply(parse_neighbors)
    )

    working["n_neighbors"] = (
        working["neighbor_list"]
        .apply(len)
    )

    by_label = working.set_index("label")

    strong = []

    for _, row in working.iterrows():
        if row["n_neighbors"] != 6:
            continue

        neighbors = row["neighbor_list"]

        if all(
            neighbor in by_label.index
            and by_label.loc[neighbor, "n_neighbors"] == 6
            for neighbor in neighbors
        ):
            strong.append(int(row["label"]))

    strong_set = set(strong)

    graph = {
        label: [
            int(neighbor)
            for neighbor in by_label.loc[label, "neighbor_list"]
            if int(neighbor) in strong_set
        ]
        for label in strong
    }

    return graph


def sample_connected_patches(graph, size, n_patches, seed):
    """
    Create unique connected patches using only the intact graph for evaluation
    design. The detector never sees this graph.
    """
    rng = np.random.default_rng(seed)

    nodes = np.array(sorted(graph))
    patches = set()

    attempts = 0

    while (
        len(patches) < n_patches
        and attempts < 200000
    ):
        attempts += 1

        seed_node = int(rng.choice(nodes))
        patch = {seed_node}

        while len(patch) < size:
            frontier = set()

            for label in patch:
                frontier.update(
                    neighbor
                    for neighbor in graph[label]
                    if neighbor not in patch
                )

            if not frontier:
                break

            patch.add(
                int(rng.choice(sorted(frontier)))
            )

        if len(patch) == size:
            patches.add(tuple(sorted(patch)))

    if len(patches) < n_patches:
        raise RuntimeError(
            f"Could only sample {len(patches)} connected patches of size {size}."
        )

    return sorted(patches)


def evaluate_predictions(sequence, true_count, threshold):
    predicted_count = count_from_scores(
        sequence["scores"],
        threshold,
    )

    predictions = sequence["predictions"][:predicted_count]
    truth_points = sequence["truth_points"]
    spacing = sequence["spacing"]

    if predicted_count == 0:
        matched_errors = np.array([])
    else:
        cost = np.linalg.norm(
            predictions[:, None, :]
            - truth_points[None, :, :],
            axis=2,
        ) / spacing

        predicted_indices, truth_indices = linear_sum_assignment(cost)

        matched_errors = cost[
            predicted_indices,
            truth_indices,
        ]

    recovered_10 = int((matched_errors < 0.10).sum())
    recovered_20 = int((matched_errors < 0.20).sum())
    recovered_30 = int((matched_errors < 0.30).sum())

    exact_count = predicted_count == true_count

    worst_error_if_exact = (
        float(matched_errors.max())
        if exact_count and len(matched_errors) == true_count
        else np.nan
    )

    return {
        "true_count": true_count,
        "predicted_count": predicted_count,
        "count_error": predicted_count - true_count,
        "count_correct": exact_count,
        "truth_recovered_lt10": recovered_10 / true_count,
        "truth_recovered_lt20": recovered_20 / true_count,
        "truth_recovered_lt30": recovered_30 / true_count,
        "worst_error_if_exact": worst_error_if_exact,
    }


df = pd.read_csv(DATA)
graph = build_strong_graph(df)

patches = {}

for hidden_count in HIDDEN_COUNTS:
    patches[hidden_count] = sample_connected_patches(
        graph=graph,
        size=hidden_count,
        n_patches=PATCHES_PER_COUNT,
        seed=PATCH_SEED_BASE + hidden_count,
    )


print("Building development sequences...")

development_sequences = []

for hidden_count in HIDDEN_COUNTS:
    for patch in patches[hidden_count][:DEVELOPMENT_PER_COUNT]:
        sequence = insertion_sequence(df, patch)

        development_sequences.append({
            "hidden_count": hidden_count,
            "patch": patch,
            "sequence": sequence,
        })


# Choose ONE stopping threshold on development data only.
threshold_records = []

for threshold in THRESHOLD_GRID:
    predictions = [
        count_from_scores(
            record["sequence"]["scores"],
            threshold,
        )
        for record in development_sequences
    ]

    truths = [
        record["hidden_count"]
        for record in development_sequences
    ]

    predictions = np.asarray(predictions)
    truths = np.asarray(truths)

    threshold_records.append({
        "threshold": float(threshold),
        "count_accuracy": float(
            (predictions == truths).mean()
        ),
        "count_mae": float(
            np.abs(predictions - truths).mean()
        ),
    })


threshold_df = pd.DataFrame(threshold_records)

threshold_df = threshold_df.sort_values(
    ["count_accuracy", "count_mae", "threshold"],
    ascending=[False, True, True],
).reset_index(drop=True)

chosen_threshold = float(
    threshold_df.iloc[0]["threshold"]
)


print("\nDEVELOPMENT")
print("-----------")
print(
    "Chosen stopping threshold:",
    chosen_threshold,
)
print(
    "Development count accuracy:",
    100 * threshold_df.iloc[0]["count_accuracy"],
    "%",
)


# Independent holdout starts after the development block.
holdout_start = DEVELOPMENT_PER_COUNT
holdout_end = holdout_start + HOLDOUT_PER_COUNT

print("\nEvaluating independent holdout...")

holdout_records = []

for hidden_count in HIDDEN_COUNTS:
    for patch in patches[hidden_count][holdout_start:holdout_end]:
        sequence = insertion_sequence(df, patch)

        result = evaluate_predictions(
            sequence=sequence,
            true_count=hidden_count,
            threshold=chosen_threshold,
        )

        result["labels"] = " ".join(map(str, patch))
        holdout_records.append(result)


holdout = pd.DataFrame(holdout_records)

holdout.to_csv(
    OUTDIR / "08_unknown_count_holdout_results.csv",
    index=False,
)


print("\nINDEPENDENT HOLDOUT")
print("-------------------")
print("N patches:", len(holdout))

print(
    "Overall exact count accuracy:",
    100 * holdout["count_correct"].mean(),
    "%",
)

print(
    "Mean absolute count error:",
    np.abs(holdout["count_error"]).mean(),
)

print(
    "Truth recovered within 10% spacing:",
    100 * holdout["truth_recovered_lt10"].mean(),
    "%",
)

print(
    "Truth recovered within 20% spacing:",
    100 * holdout["truth_recovered_lt20"].mean(),
    "%",
)

print(
    "Truth recovered within 30% spacing:",
    100 * holdout["truth_recovered_lt30"].mean(),
    "%",
)


for hidden_count in HIDDEN_COUNTS:
    subset = holdout[
        holdout["true_count"] == hidden_count
    ]

    print(f"\nHidden count = {hidden_count}")

    print(
        "  Exact count accuracy:",
        100 * subset["count_correct"].mean(),
        "%",
    )

    print(
        "  Mean predicted count:",
        subset["predicted_count"].mean(),
    )

    exact = subset[
        subset["count_correct"]
    ]["worst_error_if_exact"].dropna()

    if len(exact):
        print(
            "  Median worst-lens localization error "
            "(exact-count cases):",
            100 * exact.median(),
            "%",
        )


print(
    "\nSaved results in:",
    OUTDIR,
)
