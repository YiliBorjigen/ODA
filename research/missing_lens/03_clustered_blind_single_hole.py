"""
Experiment 02: Blind detection of one missing ommatidium.

Lens 1 is removed completely.

The detector is NOT allowed to use:
- lens 1 position
- lens 1 neighbor list
- lens 1 size
- any other information from lens 1

Only after detection do we reveal the true position for evaluation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial import Voronoi, cKDTree, ConvexHull, Delaunay
from sklearn.cluster import DBSCAN


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tests/d_mauritiana_ct_stack/ommatidial_data.csv"

TARGET = 1


# ------------------------------------------------------------
# 1. Load complete data
# ------------------------------------------------------------

df = pd.read_csv(DATA)

# Hide the target.
truth = df.loc[df["label"] == TARGET].iloc[0].copy()

observed = df.loc[df["label"] != TARGET].copy()

print("Original lenses:", len(df))
print("Observed lenses after hiding target:", len(observed))


# ------------------------------------------------------------
# 2. Make a simple 2D map of the curved eye surface
# ------------------------------------------------------------

# theta = vertical spherical angle
# phi   = horizontal spherical angle
#
# Horizontal physical distance represented by phi depends on theta.
# For this first baseline we correct it using the median theta.

theta0 = observed["theta"].median()

scale_phi = np.sin(theta0)

points = np.column_stack([
    observed["phi"].to_numpy() * scale_phi,
    observed["theta"].to_numpy(),
])


# ------------------------------------------------------------
# 3. Construct Voronoi geometry
# ------------------------------------------------------------

vor = Voronoi(points)

candidate_points = vor.vertices


# ------------------------------------------------------------
# 4. Remove candidates outside the observed eye
# ------------------------------------------------------------

hull = ConvexHull(points)

hull_points = points[hull.vertices]

hull_test = Delaunay(hull_points)

inside = hull_test.find_simplex(candidate_points) >= 0

candidate_points = candidate_points[inside]


# ------------------------------------------------------------
# 5. Score every possible hole
# ------------------------------------------------------------

tree = cKDTree(points)

records = []

for candidate in candidate_points:

    # Six nearest surviving lenses
    distances, inds = tree.query(candidate, k=6)

    nearby = points[inds]

    # Estimate ordinary local lens spacing.
    #
    # For every nearby lens, find its nearest OTHER lens.
    _, nearest = tree.query(nearby, k=2)

    local_neighbor_distances = []

    for p in nearby:
        ds, _ = tree.query(p, k=2)
        local_neighbor_distances.append(ds[1])

    local_spacing = np.median(local_neighbor_distances)

    # Radius of empty region around candidate
    empty_radius = distances[0]

    # Dimensionless score:
    #
    # ordinary Voronoi gap -> smaller score
    # missing lens hole    -> larger score

    gap_score = empty_radius / local_spacing

    # Boundary protection.
    #
    # Look at directions from candidate to its six nearest lenses.
    # A real internal hole should be surrounded from many directions.
    vectors = nearby - candidate

    angles = np.sort(
        np.arctan2(vectors[:, 1], vectors[:, 0])
    )

    circular_gaps = np.diff(
        np.r_[angles, angles[0] + 2*np.pi]
    )

    max_angle_gap = np.degrees(circular_gaps.max())

    # Ignore candidates that clearly sit beside an open boundary.
    if max_angle_gap > 150:
        continue

    records.append({
        "x": candidate[0],
        "y": candidate[1],
        "empty_radius": empty_radius,
        "local_spacing": local_spacing,
        "gap_score": gap_score,
        "max_angle_gap": max_angle_gap,
    })


candidates = pd.DataFrame(records)

candidates = candidates.sort_values(
    "gap_score",
    ascending=False
).reset_index(drop=True)


# ------------------------------------------------------------
# 6. Merge nearby Voronoi vertices into physical hole hypotheses
# ------------------------------------------------------------

# A single empty region often generates several neighboring
# Voronoi vertices. We do not want to count those as different holes.
#
# Use the typical lens spacing to define a clustering distance.

typical_spacing = candidates["local_spacing"].median()
merge_radius = 0.40 * typical_spacing

xy = candidates[["x", "y"]].to_numpy()

cluster_ids = DBSCAN(
    eps=merge_radius,
    min_samples=1
).fit_predict(xy)

candidates["cluster"] = cluster_ids


hole_records = []

for cluster_id, group in candidates.groupby("cluster"):

    # Stronger candidate vertices contribute more to the
    # estimated centre of this physical hole.
    weights = group["gap_score"].to_numpy()

    centre = np.average(
        group[["x", "y"]].to_numpy(),
        axis=0,
        weights=weights
    )

    hole_records.append({
        "cluster": cluster_id,
        "x": centre[0],
        "y": centre[1],

        # Use the strongest vertex as the score of the whole hole.
        "gap_score": group["gap_score"].max(),

        "n_vertices": len(group),
    })


holes = pd.DataFrame(hole_records)

holes = holes.sort_values(
    "gap_score",
    ascending=False
).reset_index(drop=True)


# ------------------------------------------------------------
# 7. BLIND prediction
# ------------------------------------------------------------

prediction = holes.iloc[0]

print("\nTypical local spacing:", typical_spacing)
print("Candidate merge radius:", merge_radius)

print("\nTOP 10 PHYSICAL HOLE HYPOTHESES:")
print(
    holes.head(10).to_string(
        index=True,
        columns=[
            "x",
            "y",
            "gap_score",
            "n_vertices",
        ]
    )
)


# ------------------------------------------------------------
# 8. Only NOW reveal the hidden answer
# ------------------------------------------------------------

true_map_position = np.array([
    truth["phi"] * scale_phi,
    truth["theta"],
])

pred_map_position = prediction[
    ["x", "y"]
].to_numpy(dtype=float)

error = np.linalg.norm(
    pred_map_position - true_map_position
)

# Estimate local spacing near true position
truth_distances, _ = tree.query(
    true_map_position,
    k=6
)

truth_spacing = truth_distances.mean()

normalized_error = error / truth_spacing


# Find which candidate was nearest to the hidden truth
hole_xy = holes[
    ["x", "y"]
].to_numpy()

truth_hole_distances = np.linalg.norm(
    hole_xy - true_map_position,
    axis=1
)

truth_hole_rank = (
    np.argmin(truth_hole_distances) + 1
)


print("\nBLIND RESULT")

print("Predicted hole:", pred_map_position)
print("True hidden position:", true_map_position)

print("\nPrediction error:", error)

print(
    "Error / local spacing:",
    normalized_error
)

print(
    "Error percent:",
    normalized_error * 100,
    "%"
)

print(
    "\nRank of physical hole nearest the true hidden lens:",
    truth_hole_rank
)


# ------------------------------------------------------------
# 9. Plot
# ------------------------------------------------------------

plt.figure(figsize=(8, 8))

plt.scatter(
    points[:, 0],
    points[:, 1],
    s=8,
    alpha=0.35,
    label="observed lenses"
)

top = holes.head(10)

plt.scatter(
    top["x"],
    top["y"],
    s=50,
    label="top 10 physical holes"
)

plt.scatter(
    prediction["x"],
    prediction["y"],
    s=180,
    marker="X",
    label="blind prediction"
)

# Truth is displayed ONLY for evaluation.
plt.scatter(
    true_map_position[0],
    true_map_position[1],
    s=180,
    marker="*",
    label="hidden true lens"
)

plt.xlabel("surface x")
plt.ylabel("theta")
plt.title("Blind detection after removing lens 1")
plt.legend()

plt.show()
