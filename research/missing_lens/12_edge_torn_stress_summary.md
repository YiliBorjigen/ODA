# Edge / torn-off preservation stress test

## Why this test was added

The earlier proof-of-concept deliberately used **internal synthetic omissions**.
That design was useful because the original lens positions are known and the
missing region remains surrounded by surviving lattice information.

It does **not** represent every form of incomplete fossil preservation.

A local edge break is a different geometric problem: the missing region is no
longer enclosed by surviving lenses, so reconstruction requires extrapolating
the eye boundary and local lattice rather than interpolating an interior hole.

## Controlled test

The complete ODA CT lens-center dataset contains 40 ommatidia on the outer
convex-hull sequence in the fitted surface map.

For each of 1, 2, 3, 4, and 5 missing lenses, every possible consecutive
outer-hull segment was removed in turn (40 cases per hidden count; 200 total
stress-test cases).

The **existing interior Voronoi-hole detector was left unchanged**. This is a
stress test of generalization, not a new edge-specific algorithm.

## Result

| Torn edge loss | Cases | True region ranked #1 | True region ranked top-5 | Median rank of nearest true-region candidate |
|---|---:|---:|---:|---:|
| 1 lens | 40 | 12.5% | 12.5% | 138 |
| 2 lenses | 40 | 2.5% | 5.0% | 144.5 |
| 3 lenses | 40 | 2.5% | 2.5% | 144 |
| 4 lenses | 40 | 2.5% | 2.5% | 143.5 |
| 5 lenses | 40 | 2.5% | 2.5% | 162.5 |

The current detector therefore **fails as an edge-loss method**.

This is not surprising. The detector intentionally searches Voronoi hole
hypotheses **inside the convex hull of the surviving lenses**. A torn edge can
lie outside that hull, so the geometry has changed from interpolation to
extrapolation.

## Scientific interpretation

This negative result is useful because it defines the scope of the current
prototype:

- **Supported by current synthetic tests:** internal missing lenses / internal
  missing patches.
- **Not supported:** torn or truncated eye boundaries.
- **Next methodological problem:** edge-aware reconstruction using local
  boundary continuation, surface curvature, and lattice extrapolation.

A future edge-aware model should be validated separately rather than presenting
the present interior method as a general solution to incomplete preservation.
