"""
Experiment 07: failure-aware adjacent-pair validation.

Purpose
-------
Experiment 06 showed that the joint two-lens method is strong, but a small
failure mode appeared in which the two inferred lenses collapse toward each
other. This script adds a *frozen* collapse check and then evaluates it on a
new untouched holdout cohort.

Important scientific bookkeeping
--------------------------------
Development cohort:
    200 pairs, seed 20260817.

Diagnostic holdout #1:
    200 different pairs, seed 20260818.
    This cohort was inspected to understand the collapse failure mode, so it is
    no longer an independent final validation set.

Final untouched holdout #2:
    200 pairs selected from the remaining pairs, seed 20260819.
    The method is frozen before this cohort is evaluated.

The collapse rescue rule:
    1. Run the Experiment-06 joint optimizer.
    2. Measure inferred pair separation relative to local spacing.
    3. If separation < 0.78, flag a collapse.
    4. Replace the collapsed pair with two high-scoring physical Voronoi-hole
       centers that are locally separated.

The final holdout is used once. If the rescue is never triggered on that
holdout, the holdout validates the underlying joint method but does not by
itself validate the rescue rule.

Run from ODA repository root:
    ./oda_env/bin/python research/missing_lens/07_failure_aware_adjacent_pair_validation.py
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial import Voronoi, cKDTree, ConvexHull, Delaunay
from sklearn.cluster import DBSCAN


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests/d_mauritiana_ct_stack/ommatidial_data.csv"
OUTDIR = ROOT / "research/missing_lens/results"
OUTDIR.mkdir(parents=True, exist_ok=True)

DEVELOPMENT_SEED = 20260817
DIAGNOSTIC_SEED = 20260818
FINAL_HOLDOUT_SEED = 20260819
COHORT_SIZE = 200

MERGE_FACTOR = 0.40
ANGLE_GAP_LIMIT = 150

COLLAPSE_THRESHOLD = 0.78
SECOND_HOLE_MIN_SEP = 0.65
SECOND_HOLE_MAX_SEP = 2.00


def parse_neighbors(text):
    return np.fromstring(
        str(text).strip("[]"),
        sep=" ",
        dtype=int,
    )


def fit_sphere(xyz):
    A = np.column_stack([2 * xyz, np.ones(len(xyz))])
    b = np.sum(xyz ** 2, axis=1)

    solution, *_ = np.linalg.lstsq(
        A,
        b,
        rcond=None,
    )

    center = solution[:3]
    radius = float(
        np.sqrt(
            solution[3]
            + np.dot(center, center)
        )
    )

    return center, radius


def surface_map(observed_xyz, truth_xyzs):
    center, _ = fit_sphere(observed_xyz)

    vectors = observed_xyz - center
    radii = np.linalg.norm(vectors, axis=1)

    theta = np.arccos(
        np.clip(
            vectors[:, 2] / radii,
            -1,
            1,
        )
    )

    phi = np.arctan2(
        vectors[:, 1],
        vectors[:, 0],
    )

    phi_scale = float(
        np.sin(np.median(theta))
    )

    points = np.column_stack([
        phi * phi_scale,
        theta,
    ])

    truth_vectors = (
        np.atleast_2d(truth_xyzs)
        - center
    )

    truth_radii = np.linalg.norm(
        truth_vectors,
        axis=1,
    )

    truth_theta = np.arccos(
        np.clip(
            truth_vectors[:, 2]
            / truth_radii,
            -1,
            1,
        )
    )

    truth_phi = np.arctan2(
        truth_vectors[:, 1],
        truth_vectors[:, 0],
    )

    truth_points = np.column_stack([
        truth_phi * phi_scale,
        truth_theta,
    ])

    return points, truth_points


def hole_groups(points):
    """
    Convert Voronoi vertices into physical empty-region hypotheses.
    """
    voronoi = Voronoi(points)
    candidates = voronoi.vertices

    hull = ConvexHull(points)
    hull_test = Delaunay(
        points[hull.vertices]
    )

    candidates = candidates[
        hull_test.find_simplex(candidates) >= 0
    ]

    tree = cKDTree(points)

    nearest_distances, _ = tree.query(
        points,
        k=2,
    )

    nearest_other = nearest_distances[:, 1]

    distances, indices = tree.query(
        candidates,
        k=6,
    )

    local_spacing = np.median(
        nearest_other[indices],
        axis=1,
    )

    gap_score = (
        distances[:, 0]
        / local_spacing
    )

    nearby = points[indices]
    vectors = (
        nearby
        - candidates[:, None, :]
    )

    angles = np.sort(
        np.arctan2(
            vectors[:, :, 1],
            vectors[:, :, 0],
        ),
        axis=1,
    )

    circular_gaps = np.diff(
        np.concatenate(
            [
                angles,
                angles[:, :1]
                + 2 * np.pi,
            ],
            axis=1,
        ),
        axis=1,
    )

    max_angle_gap = np.degrees(
        circular_gaps.max(axis=1)
    )

    keep = (
        max_angle_gap
        <= ANGLE_GAP_LIMIT
    )

    candidates = candidates[keep]
    local_spacing = local_spacing[keep]
    gap_score = gap_score[keep]

    merge_radius = (
        MERGE_FACTOR
        * float(
            np.median(local_spacing)
        )
    )

    cluster_ids = DBSCAN(
        eps=merge_radius,
        min_samples=1,
    ).fit_predict(candidates)

    groups = []

    for cluster_id in np.unique(
        cluster_ids
    ):

        use = (
            cluster_ids
            == cluster_id
        )

        vertices = candidates[use]
        scores = gap_score[use]

        center = np.average(
            vertices,
            axis=0,
            weights=scores,
        )

        groups.append({
            "score": float(
                scores.max()
            ),
            "center": center,
            "vertices": vertices,
        })

    groups.sort(
        key=lambda group: group["score"],
        reverse=True,
    )

    return groups, tree, nearest_other


def experiment06_joint_prediction(points):
    """
    Original Experiment-06 joint method.
    """
    groups, tree, nearest_other = (
        hole_groups(points)
    )

    strongest = groups[0]
    hole_center = strongest["center"]

    _, local_indices = tree.query(
        hole_center,
        k=10,
    )

    spacing = float(
        np.median(
            nearest_other[
                np.atleast_1d(
                    local_indices
                )
            ]
        )
    )

    candidate_pool = []

    for group in groups[:20]:

        if (
            np.linalg.norm(
                group["center"]
                - hole_center
            )
            <= 2.0 * spacing
            and
            group["score"]
            >= 0.70
            * strongest["score"]
        ):

            candidate_pool.extend(
                list(
                    group["vertices"]
                )
            )

            candidate_pool.append(
                group["center"]
            )

    top_vertices = (
        strongest["vertices"]
    )

    if len(top_vertices) >= 2:

        centered = (
            top_vertices
            - top_vertices.mean(axis=0)
        )

        _, _, vh = np.linalg.svd(
            centered,
            full_matrices=False,
        )

        long_axis = vh[0]

        candidate_pool.extend([
            hole_center
            + 0.5
            * spacing
            * long_axis,

            hole_center
            - 0.5
            * spacing
            * long_axis,
        ])

    for angle in np.linspace(
        0,
        np.pi,
        6,
        endpoint=False,
    ):

        direction = np.array([
            np.cos(angle),
            np.sin(angle),
        ])

        candidate_pool.extend([
            hole_center
            + 0.5
            * spacing
            * direction,

            hole_center
            - 0.5
            * spacing
            * direction,
        ])

    candidate_pool = np.asarray(
        candidate_pool
    )

    _, unique_indices = np.unique(
        np.round(
            candidate_pool
            / spacing,
            3,
        ),
        axis=0,
        return_index=True,
    )

    candidate_pool = (
        candidate_pool[
            np.sort(
                unique_indices
            )
        ]
    )

    def residual(parameters):

        point_1 = parameters[:2]
        point_2 = parameters[2:]

        distances_1 = np.sort(
            tree.query(
                point_1,
                k=5,
            )[0]
            / spacing
        )

        distances_2 = np.sort(
            tree.query(
                point_2,
                k=5,
            )[0]
            / spacing
        )

        pair_distance = (
            np.linalg.norm(
                point_1 - point_2
            )
            / spacing
        )

        midpoint = (
            point_1 + point_2
        ) / 2

        values = list(
            distances_1 - 1
        )

        values += list(
            distances_2 - 1
        )

        values.append(
            1.4
            * (
                pair_distance
                - 1
            )
        )

        values += list(
            0.15
            * (
                midpoint
                - hole_center
            )
            / spacing
        )

        for point in (
            point_1,
            point_2,
        ):

            radial_distance = (
                np.linalg.norm(
                    point
                    - hole_center
                )
                / spacing
            )

            if radial_distance > 1.2:
                values.append(
                    0.5
                    * (
                        radial_distance
                        - 1.2
                    )
                )
            else:
                values.append(0)

        return np.asarray(values)

    initializations = []

    for i, j in combinations(
        range(
            len(candidate_pool)
        ),
        2,
    ):

        distance = (
            np.linalg.norm(
                candidate_pool[i]
                - candidate_pool[j]
            )
            / spacing
        )

        midpoint_distance = (
            np.linalg.norm(
                (
                    candidate_pool[i]
                    + candidate_pool[j]
                ) / 2
                - hole_center
            )
            / spacing
        )

        if (
            0.55 <= distance <= 1.45
            and midpoint_distance < 0.75
        ):

            initial = np.r_[
                candidate_pool[i],
                candidate_pool[j],
            ]

            initial_loss = np.mean(
                residual(initial) ** 2
            )

            initializations.append(
                (
                    initial_loss,
                    initial,
                )
            )

    initializations.sort(
        key=lambda item: item[0]
    )

    initializations = (
        initializations[:12]
    )

    lower_bound = np.r_[
        hole_center
        - 1.5 * spacing,

        hole_center
        - 1.5 * spacing,
    ]

    upper_bound = np.r_[
        hole_center
        + 1.5 * spacing,

        hole_center
        + 1.5 * spacing,
    ]

    best = None

    for _, initial in initializations:

        fit = least_squares(
            residual,
            initial,
            bounds=(
                lower_bound,
                upper_bound,
            ),
            max_nfev=300,
        )

        loss = float(
            np.mean(
                residual(fit.x) ** 2
            )
        )

        if (
            best is None
            or loss < best["loss"]
        ):
            best = {
                "loss": loss,
                "parameters": fit.x,
            }

    prediction = (
        best["parameters"]
        .reshape(2, 2)
    )

    inferred_separation = (
        np.linalg.norm(
            prediction[0]
            - prediction[1]
        )
        / spacing
    )

    return (
        prediction,
        best["loss"],
        inferred_separation,
        groups,
        tree,
        nearest_other,
        spacing,
    )


def two_hole_rescue(
    groups,
    tree,
    nearest_other,
):
    """
    Failure-aware rescue for a collapsed inferred pair.

    The strongest physical hole is kept. A second high-score physical
    hole is selected locally, with a separation-compatible score.
    """
    strongest = groups[0]
    first_center = (
        strongest["center"]
    )

    _, local_indices = tree.query(
        first_center,
        k=10,
    )

    spacing = float(
        np.median(
            nearest_other[
                np.atleast_1d(
                    local_indices
                )
            ]
        )
    )

    best = None

    for index, group in enumerate(
        groups[1:30],
        start=1,
    ):

        separation = (
            np.linalg.norm(
                group["center"]
                - first_center
            )
            / spacing
        )

        if not (
            SECOND_HOLE_MIN_SEP
            <= separation
            <= SECOND_HOLE_MAX_SEP
        ):
            continue

        score_ratio = (
            group["score"]
            / strongest["score"]
        )

        quality = (
            score_ratio
            - 0.20
            * abs(
                separation
                - 1.25
            )
        )

        if (
            best is None
            or quality > best["quality"]
        ):
            best = {
                "quality": quality,
                "index": index,
                "separation": separation,
            }

    if best is None:
        return None

    second_center = groups[
        best["index"]
    ]["center"]

    return np.vstack([
        first_center,
        second_center,
    ])


def failure_aware_prediction(points):
    """
    Frozen Experiment-07 method.
    """
    (
        prediction,
        fit_loss,
        inferred_separation,
        groups,
        tree,
        nearest_other,
        spacing,
    ) = experiment06_joint_prediction(
        points
    )

    rescue_used = False

    if (
        inferred_separation
        < COLLAPSE_THRESHOLD
    ):

        rescued = two_hole_rescue(
            groups,
            tree,
            nearest_other,
        )

        if rescued is not None:
            prediction = rescued
            rescue_used = True

    return {
        "prediction": prediction,
        "fit_loss": fit_loss,
        "initial_separation": inferred_separation,
        "rescue_used": rescue_used,
    }


def evaluate_pair(df, pair):
    label_a, label_b = pair

    truth = df[
        df["label"].isin(
            [
                label_a,
                label_b,
            ]
        )
    ]

    observed = df[
        ~df["label"].isin(
            [
                label_a,
                label_b,
            ]
        )
    ]

    points, truth_points = (
        surface_map(
            observed[
                ["x", "y", "z"]
            ].to_numpy(float),

            truth[
                ["x", "y", "z"]
            ].to_numpy(float),
        )
    )

    evaluation_tree = cKDTree(
        points
    )

    truth_neighbor_distances, _ = (
        evaluation_tree.query(
            truth_points,
            k=6,
        )
    )

    evaluation_spacing = float(
        truth_neighbor_distances.mean()
    )

    result = (
        failure_aware_prediction(
            points
        )
    )

    prediction = result[
        "prediction"
    ]

    cost = np.linalg.norm(
        prediction[:, None, :]
        - truth_points[None, :, :],
        axis=2,
    )

    predicted_indices, truth_indices = (
        linear_sum_assignment(cost)
    )

    errors = (
        cost[
            predicted_indices,
            truth_indices,
        ]
        / evaluation_spacing
    )

    return {
        "label_a": label_a,
        "label_b": label_b,

        "error_1": float(
            errors[0]
        ),

        "error_2": float(
            errors[1]
        ),

        "mean_error": float(
            errors.mean()
        ),

        "max_error": float(
            errors.max()
        ),

        "fit_loss": result[
            "fit_loss"
        ],

        "initial_separation": result[
            "initial_separation"
        ],

        "rescue_used": result[
            "rescue_used"
        ],
    }


def make_adjacent_pairs(df):
    working = df.copy()

    working["neighbor_list"] = (
        working["neighbors"]
        .apply(parse_neighbors)
    )

    working["n_neighbors"] = (
        working["neighbor_list"]
        .apply(len)
    )

    by_label = (
        working.set_index("label")
    )

    strong = []

    for _, row in working.iterrows():

        if row["n_neighbors"] != 6:
            continue

        neighbors = row[
            "neighbor_list"
        ]

        if all(
            neighbor in by_label.index
            and by_label.loc[
                neighbor,
                "n_neighbors",
            ] == 6
            for neighbor in neighbors
        ):

            strong.append(
                int(row["label"])
            )

    strong_set = set(strong)

    pairs = set()

    for label_a in strong:

        for label_b in by_label.loc[
            label_a,
            "neighbor_list",
        ]:

            label_b = int(label_b)

            if label_b in strong_set:

                pairs.add(
                    tuple(
                        sorted(
                            (
                                label_a,
                                label_b,
                            )
                        )
                    )
                )

    return sorted(pairs)


def sample_cohorts(pairs):
    development_rng = (
        np.random.default_rng(
            DEVELOPMENT_SEED
        )
    )

    development_indices = np.sort(
        development_rng.choice(
            len(pairs),
            size=COHORT_SIZE,
            replace=False,
        )
    )

    development = [
        pairs[index]
        for index
        in development_indices
    ]

    development_set = set(
        development
    )

    after_development = [
        pair
        for pair in pairs
        if pair
        not in development_set
    ]

    diagnostic_rng = (
        np.random.default_rng(
            DIAGNOSTIC_SEED
        )
    )

    diagnostic_indices = np.sort(
        diagnostic_rng.choice(
            len(after_development),
            size=COHORT_SIZE,
            replace=False,
        )
    )

    diagnostic = [
        after_development[index]
        for index
        in diagnostic_indices
    ]

    used = (
        development_set
        | set(diagnostic)
    )

    final_pool = [
        pair
        for pair in pairs
        if pair not in used
    ]

    final_rng = (
        np.random.default_rng(
            FINAL_HOLDOUT_SEED
        )
    )

    final_indices = np.sort(
        final_rng.choice(
            len(final_pool),
            size=COHORT_SIZE,
            replace=False,
        )
    )

    final_holdout = [
        final_pool[index]
        for index
        in final_indices
    ]

    return (
        development,
        diagnostic,
        final_holdout,
    )


def summarize(results, title):
    max_error = results[
        "max_error"
    ]

    print(f"\n{title}")
    print("-" * len(title))

    print(
        "Both <10% spacing:",
        100
        * (max_error < 0.10).mean(),
        "%"
    )

    print(
        "Both <20% spacing:",
        100
        * (max_error < 0.20).mean(),
        "%"
    )

    print(
        "Both <30% spacing:",
        100
        * (max_error < 0.30).mean(),
        "%"
    )

    print(
        "Median worst-lens error:",
        100
        * max_error.median(),
        "%"
    )

    print(
        "90th-percentile worst-lens error:",
        100
        * max_error.quantile(0.90),
        "%"
    )

    print(
        "95th-percentile worst-lens error:",
        100
        * max_error.quantile(0.95),
        "%"
    )

    print(
        "Collapse rescues triggered:",
        int(
            results[
                "rescue_used"
            ].sum()
        ),
        "/",
        len(results),
    )


df = pd.read_csv(DATA)

pairs = make_adjacent_pairs(df)

development, diagnostic, final_holdout = (
    sample_cohorts(pairs)
)

print(
    "Adjacent strong-interior pairs:",
    len(pairs),
)

print(
    "Development:",
    len(development),
)

print(
    "Diagnostic holdout #1:",
    len(diagnostic),
)

print(
    "Final untouched holdout #2:",
    len(final_holdout),
)


# We print the diagnostic cohort because it explains the failure-aware rule,
# but it is NOT treated as the final independent validation.
diagnostic_results = pd.DataFrame([
    evaluate_pair(df, pair)
    for pair in diagnostic
])

summarize(
    diagnostic_results,
    "DIAGNOSTIC HOLDOUT #1 — NOT FINAL VALIDATION",
)

diagnostic_results.to_csv(
    OUTDIR
    / "07_diagnostic_holdout_results.csv",
    index=False,
)


# Final untouched holdout: evaluate once with the frozen method.
final_results = pd.DataFrame([
    evaluate_pair(df, pair)
    for pair in final_holdout
])

summarize(
    final_results,
    "FINAL UNTOUCHED HOLDOUT #2",
)

final_results.to_csv(
    OUTDIR
    / "07_final_holdout_results.csv",
    index=False,
)


print(
    "\nSaved results in:",
    OUTDIR,
)
