# 07 — Terrain Example

A self-contained walkthrough of ANYA's terrain bucket demonstration: classical
shape recognition, unknown-bucket clustering, and one-shot human teaching of
the concept "mountain". **The runnable demo lives on the `terrain` branch**
under `demos/terrain_bucket_demo.py` — it is **not** present on `hardening`
and is **not imported** here (this is a docs-only change).

To run the real demo, switch to the `terrain` branch:

```bash
git log terrain
git checkout terrain
python3 demos/terrain_bucket_demo.py
```

Assumes you have read `01_introduction.md` and `02_architecture.md`.

## What the terrain demo is

ANYA is shown line drawings of four terrain types: mountain, hill, plain,
sea. At first it recognizes none of them (empty Object Book → all UNKNOWN).
They enter the Unknown Bucket, which clusters similar shapes. A human then
teaches ONE mountain example with a single rule. After that, ANYA recognizes
mountains (including new mountain drawings never seen before) and rejects
hills, plains, and seas.

No neural networks, no LLMs, no gradients. Classical shape signatures
(Fourier + Hu moments + curvature) + bucket clustering + one-shot teacher
rule.

## The four terrain contours

Closed 2D contours (lists of (x, y) points):

| Terrain | Shape |
|---------|-------|
| Mountain | tall narrow spike |
| Hill | short broad hump |
| Plain | flat rectangle |
| Sea | low wavy line |

Example contours (from `demos/terrain_bucket_demo.py`):

```
MOUNTAIN = [(0, 0), (1, 0), (2, 1), (3, 5), (4, 9), (5, 5), (6, 1),
            (7, 0), (7, 1), (6, 1), (5, 1), (4, 1), (3, 1), (2, 1),
            (1, 1), (0, 1)]
HILL     = [(0, 0), (2, 0), (4, 0.4), (6, 0.9), (8, 1.4), (10, 1.9),
            (12, 1.4), (14, 0.9), (16, 0.4), (18, 0), (20, 0),
            (20, 1), (18, 1), (16, 1), (14, 1), (12, 1), (10, 1),
            (8, 1), (6, 1), (4, 1), (2, 1), (0, 1)]
PLAIN    = [(0, 0), (15, 0), (15, 1), (0, 1), (0, 0)]
SEA      = [(0, 0), (1, 0.2), (2, 0), (3, 0.2), (4, 0), ...]
```

## Step 1 — Extract classical shape signatures (`core.signature`)

For each contour, `build_visual_signature(contour=contour)` extracts:

| Channel | Length | What it captures |
|---------|--------|------------------|
| shape | 41 values | Fourier descriptors (16), Hu moments (7), curvature histogram (16), aspect ratio, fill ratio |
| movement | None | no trajectory provided |
| acceleration | None | no trajectory provided |

Returns a signature dict and a validity mask. For contours, only `shape` is
valid.

Example output:
```
mountain  type=mountain   aspect=1.125   shape_valid=True
hill      type=hill       aspect=0.078   shape_valid=True
plain     type=plain      aspect=0.067   shape_valid=True
sea       type=sea        aspect=0.0     shape_valid=True
```

The `make_terrain_object` helper builds each `Object` with `signature` and
`signature_valid` from `build_visual_signature`, plus `domain_state`
containing `symbol`, `terrain_type`, `width`, `height`, `aspect_ratio`,
`point_count`, and `metadata` with `terrain_type` and `contour`.

## Step 2 — Classify against an empty Object Book (`core.book`)

An empty `ObjectBook()` has no concepts, so every object classifies as
`UNKNOWN`. This is expected: ANYA starts with no terrain concepts.

All four objects enter the Unknown Bucket.

## Step 3 — Unknown Bucket clustering (`core.memory`)

`MemorySystem().bucket` is an `UnknownBucket` (leader clustering). Each
object's signature is compared to existing cluster means by signature
distance; if within `radius = 0.2`, it joins that cluster, otherwise a new
cluster is created.

Result: mountain, hill, plain, and sea each form their own cluster (their
shapes are far apart). Clusters start with status `"collecting"`.

## Step 4 — One-shot teaching: create the "mountain" concept (`core.teacher`)

A human teaches ONE mountain example using a structured rule language:

```
concept mountain:
  when has_property(terrain_type, mountain)
  properties symbol: mountain, terrain_type: mountain
  actions []
  threshold 0.3
```

`compile_rule(rule_text, book=book, bucket_members=[positive],
             positive_example=positive, negative_examples=[hill, plain, sea],
             bucket=bucket, cluster_id=pos_cluster, memory=memory)`

The teacher:
1. Parses the rule into a `RuleAST` (no `eval`, no `exec`, no dynamic imports,
   no LLM — deterministic interpreter).
2. Validates against the positive example (must match) and negative examples
   (must not match). A failed positive or matching negative raises
   `TeacherError`.
3. Creates a `Concept` named "mountain" with the positive example's signature
   as the template.
4. Adds it to the `ObjectBook`.

The mountain cluster is marked `taught` / `archived`.

## Step 5 — Recognition: does ANYA spot a mountain?

After teaching, `book.classify(obj)` is called on each terrain:

| Object | Terrain type | Result | Concept |
|--------|--------------|--------|---------|
| mountain | mountain | MATCH | mountain |
| hill | hill | UNKNOWN | — |
| plain | plain | UNKNOWN | — |
| sea | sea | UNKNOWN | — |

Only the mountain is recognized.

## Step 6 — Generalization: new drawings never seen before

Four NEW drawings (different contours, never shown in training):

| New drawing | Terrain type | Result | Concept |
|-------------|--------------|--------|---------|
| new_mountain | mountain | MATCH | mountain |
| new_hill | hill | UNKNOWN | — |
| new_plain | plain | UNKNOWN | — |
| new_sea | sea | UNKNOWN | — |

The new mountain (a different spike shape) is recognized because its classical
shape signature is close enough to the mountain template (within the distance
threshold). Hills, plains, and seas are rejected because their signatures are
far from the mountain template.

This is one-shot generalization: one human-taught example generalizes to
future mountain-like drawings.

## Key concepts demonstrated

| Concept | Where it appears |
|---------|------------------|
| `Object` | each terrain drawing is an `Object` with `signature` and `domain_state` |
| `build_visual_signature` | `core.signature` — Fourier + Hu + curvature extraction |
| `ObjectBook()` (empty) | `core.book` — no concepts → everything UNKNOWN |
| `MemorySystem().bucket` | `core.memory` — UnknownBucket leader clustering |
| `compile_rule` | `core.teacher` — one-shot human teaching, no LLM |
| `book.classify(obj)` | `core.book` — signature-based matching |

## Branch note

- Demo: `demos/terrain_bucket_demo.py` on the `terrain` branch (commit
  `4800f7a`, which also updates `domains/av/__init__.py`).
- `hardening` does **not** contain `demos/terrain_bucket_demo.py`. This
  document is self-contained; the flow above matches the `terrain` branch
  implementation.
- The AV domain (`domains/av/`) on `hardening` is a related physical-profile
  reference that also uses shape/movement/acceleration signatures from
  `core.signature.py`.
