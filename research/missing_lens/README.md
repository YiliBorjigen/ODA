# Exploratory 3D reconstruction of incomplete compound-eye lens arrays

## Motivation

This small proof-of-concept was developed after working through the public
ODA/ODA-3D workflow and its micro-CT test dataset.

The question is deliberately narrow:

> If known ommatidia are removed from a reconstructed 3D compound-eye lens
> array, how much of their position and number can be recovered from the
> surviving local geometry?

This is a **controlled synthetic validation**, not a claim that fossil
preservation has already been solved.

## Data and provenance

The analysis uses the public ODA test data and ODA-derived ommatidial
measurements from:

- ODA repository: https://github.com/jpcurrea/ODA
- ODA/ODA-3D methods paper:
  https://www.nature.com/articles/s42003-023-04575-x

ODA is distributed under the MIT License. The original authors and software
should be cited in any scientific use.

## Strategy

The current prototype works at the level of the 3D ommatidial centers produced
by ODA-3D.

For controlled tests:

1. known ommatidia are hidden;
2. the eye surface is refitted from the surviving `(x, y, z)` centers;
3. local missing regions are detected from the surviving geometry;
4. missing positions are reconstructed against the local lens-spacing pattern;
5. development and holdout cases are separated;
6. the hidden ground truth is revealed only for evaluation.

## Current results

### One internal missing lens

Strict leave-one-out test across 743 interior ommatidia:

- top-1 blind hole detection: **97.7%**
- top-5 detection: **99.7%**
- median localization error: **1.85% of local lens spacing**

### Two adjacent internal missing lenses

Joint reconstruction on an untouched 200-pair holdout:

- both reconstructed within 10% of local spacing: **94.0%**
- both within 20%: **97.5%**
- median worst-lens error: **2.78%**

### Three to five internal missing lenses, unknown count

On a fresh 120-patch holdout, geometric model selection over `k = 3, 4, 5`
gave:

- exact missing-count accuracy: **92.5%**
- true positions recovered within 10% local spacing: **90.5%**
- within 20%: **96.2%**
- within 30%: **98.3%**

A score-based count classifier on the same holdout reached 93.3% count
accuracy, showing that count inference remains model-dependent.

## Important limitation: torn edges are different

The successful tests above deliberately remove **internal** lenses, where the
missing region remains surrounded by surviving lattice information.

I separately stress-tested the unchanged interior detector by removing
consecutive ommatidia from the outer boundary. It failed badly: for 2–5-lens
edge tears, the true torn region was ranked #1 in only 2.5% of cases.

That failure is expected and scientifically important.

The current method is fundamentally an **interpolation** method inside the
surviving eye surface. A broken/torn edge requires **extrapolation** of both the
boundary and local lattice, and should be treated as a separate reconstruction
problem.

## Current scope

This repository should therefore be read as an exploratory geometric
proof-of-concept for:

- internal missing ommatidia;
- controlled multi-lens synthetic damage;
- quantitative holdout validation.

It has **not** yet been validated on:

- true fossil incompleteness;
- torn/truncated outer eye boundaries;
- compression or taphonomic deformation;
- raw damaged CT volumes re-segmented through ODA-3D;
- an independent second specimen/species.

## Next steps

The next useful experiments are not further tuning on the same internal
holdouts. They are:

1. develop an edge-aware boundary/lattice extrapolation model;
2. simulate damage directly in CT voxels and rerun ODA-3D;
3. test an independent eye/species;
4. only then test genuinely incomplete fossil material, if available.

## Status

Exploratory research prototype. Results are intended to demonstrate a
controlled 3D-geometry analysis workflow and to identify where a dedicated
incomplete-preservation method is still needed.
