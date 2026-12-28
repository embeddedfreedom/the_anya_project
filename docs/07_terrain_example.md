> Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
> This program is free software: you can redistribute it and/or modify
> it under the terms of the GNU General Public License as published by
> the Free Software Foundation, either version 3 of the License, or
> (at your option) any later version.
# 07 — Terrain Example

A walkthrough of ANYA's terrain bucket demonstration (`demos/terrain_bucket_demo.py`
on `master`): classical shape recognition, unknown-bucket clustering, and
one-shot human teaching of the concept "mountain".

**Domain maturity:** This is a **reference implementation** proving that ANYA's
core is domain-neutral. It is **not a hardened production system** — it
demonstrates the framework's ability to do classical shape recognition and
one-shot teaching, not production-grade terrain perception.

To run the demo:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 demos/terrain_bucket_demo.py
```

Assumes you have read `01_introduction.md` and `02_architecture.md`.

---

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

---

## The four terrain contours

Closed 2D contours (lists of (x, y) points):

| Terrain | Shape |
|---------|-------|
| Mountain | tall narrow spike |
| Hill | short broad hump |
| Plain | flat rectangle |
| Sea | low wavy line |

### Full contour definitions

```python
# Mountain: tall narrow spike (aspect ratio ~1.286)
MOUNTAIN = [
    (0, 0), (1, 0), (2, 1), (3, 5), (4, 9), (5, 5), (6, 1), (7, 0),
    (7, 1), (6, 1), (5, 1), (4, 1), (3, 1), (2, 1), (1, 1), (0, 1),
]

# Hill: short broad hump (aspect ratio ~0.078)
HILL = [
    (0, 0), (2, 0), (4, 0.4), (6, 0.9), (8, 1.4), (10, 1.9),
    (12, 1.4), (14, 0.9), (16, 0.4), (18, 0), (20, 0),
    (20, 1), (18, 1), (16, 1), (14, 1), (12, 1), (10, 1),
    (8, 1), (6, 1), (4, 1), (2, 1), (0, 1),
]

# Plain: flat rectangle (aspect ratio ~0.067)
PLAIN = [(0, 0), (15, 0), (15, 1), (0, 1), (0, 0)]

# Sea: low wavy line (aspect ratio ~0.0)
SEA = [
    (0, 0), (1, 0.2), (2, 0), (3, 0.2), (4, 0), (5, 0.2),
    (6, 0), (7, 0.2), (8, 0), (9, 0.2), (10, 0),
    (11, 0.2), (12, 0), (12, 0.2), (11, 0.2), (10, 0.2),
    (9, 0.2), (8, 0.2), (7, 0.2), (6, 0.2), (5, 0.2),
    (4, 0.2), (3, 0.2), (2, 0.2), (1, 0.2), (0, 0.2),
]

# New mountain: different spike shape (never shown in teaching)
NEW_MOUNTAIN = [
    (0, 0), (2, 0), (3, 2), (4, 6), (5, 10), (6, 6), (7, 2), (8, 0),
    (9, 0), (9, 1), (8, 1), (7, 1), (6, 1), (5, 1), (4, 1), (3, 1),
    (2, 1), (0, 1),
]

# New drawings (never shown)
NEW_PLAIN = [(0, 0), (22, 0), (22, 1), (0, 1), (0, 0)]
NEW_SEA = [(0, 0), (1, 0.3), (2, 0), (3, 0.3), (4, 0), (5, 0.3),
           (6, 0), (7, 0.3), (8, 0), (9, 0.3), (10, 0), (11, 0.3),
           (12, 0), (12, 0.3), (11, 0.3), (10, 0.3), (9, 0.3),
           (8, 0.3), (7, 0.3), (6, 0.3), (5, 0.3), (4, 0.3),
           (3, 0.3), (2, 0.3), (1, 0.3), (0, 0.3)]
```

---

## Step 1 — Extract classical shape signatures (`core.signature`)

For each contour, `build_visual_signature(contour=contour)` extracts:

| Channel | Length | What it captures |
|---------|--------|------------------|
| shape | 41 values | Fourier descriptors (16), Hu moments (7), curvature histogram (16), aspect ratio, fill ratio |
| movement | None | no trajectory provided |
| acceleration | None | no trajectory provided |

Returns a signature dict and a validity mask. For contours, only `shape` is
valid.

### `make_terrain_object` helper

```python
def make_terrain_object(obj_id, contour, terrain_type):
    signature, signature_valid = build_visual_signature(contour=contour)

    xs = [p[0] for p in contour]
    ys = [p[1] for p in contour]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)

    domain_state = {
        "symbol": terrain_type,
        "terrain_type": terrain_type,
        "width": round(width, 4),
        "height": round(height, 4),
        "aspect_ratio": round(height / width if width > 0 else 0.0, 4),
        "point_count": len(contour),
    }

    return Object(
        id=obj_id, class_name="terrain", class_type="object", agent_id=None,
        domain_state=domain_state, signature=signature,
        signature_valid=signature_valid,
        space={"position": [0.0, 0.0]}, kinematics=None, material=None,
        relations={}, actions_allowed=[], salience=0.0,
        recognition_confidence=1.0, state="KNOWN", intentions=[],
        memory_links=[], constraints=[], attachments=[],
        metadata={"terrain_type": terrain_type, "contour": contour},
        last_accessed=0.0,
    )
```

### Signature channel values (approximate)

| Object | shape[0] (Fourier Z1) | aspect_ratio | fill_ratio | shape_valid |
|--------|----------------------|-------------|------------|-------------|
| mountain | 1.0 (normalized) | 1.286 | ~0.9 | True |
| hill | 1.0 (normalized) | 0.095 | ~1.0 | True |
| plain | 1.0 (normalized) | 0.067 | 1.0 | True |
| sea | 1.0 (normalized) | 0.017 | ~1.0 | True |

The first Fourier magnitude (Z1) is always normalized to 1.0 by the shape
extraction algorithm. The remaining 40 shape values capture the distinctive
geometry of each contour.

### Aspect ratio comparison

| Object | width | height | aspect_ratio |
|--------|-------|--------|-------------|
| mountain | 7 | 9 | 1.286 |
| hill | 20 | 1.9 | 0.095 |
| plain | 15 | 1 | 0.067 |
| sea | 12 | 0.2 | 0.017 |

Mountain has a much higher aspect ratio (tall and narrow) compared to hill,
plain, and sea (all short and wide). This is a key distinguishing feature in
the shape signature.

---

## Step 2 — Classify against an empty Object Book (`core.book`)

An empty `ObjectBook()` has no concepts, so every object classifies as
`UNKNOWN`. This is expected: ANYA starts with no terrain concepts.

```python
empty_book = ObjectBook()  # No concepts

for name, obj in drawings.items():
    result = empty_book.classify(obj)
    # result.status == "UNKNOWN"  (no concepts to match against)
    # result.concept == None
    # result.confidence == 0.0
```

All four objects enter the Unknown Bucket.

**Why UNKNOWN:** `ObjectBook.classify()` iterates over all concepts. With zero
concepts, there are no candidates, so the result is `UNKNOWN`. Every object
is unrecognized and eligible for the Unknown Bucket.

---

## Step 3 — Unknown Bucket clustering (`core.memory`)

`MemorySystem().bucket` is an `UnknownBucket` (leader clustering). Each
object's signature is compared to existing cluster means by signature
distance; if within `radius = 0.2`, it joins that cluster, otherwise a new
cluster is created.

### `UnknownBucket` parameters

| Parameter | Value | Meaning |
|-----------|-------|---------|
| `radius` | 0.2 | Max signature distance to join existing cluster |
| `max_clusters` | 100 | Maximum active clusters |
| `ready_for_teaching` | 3 | Items needed before cluster is "ready" |

### Clustering process

```
Item 1: mountain_object
  → No existing clusters → Create cluster_0001 (collecting, count=1)
  → mean_signature = mountain's signature
  → variance = 0.0 (single item)

Item 2: hill_object
  → Compare to cluster_0001: distance(hill_sig, mountain_sig) <= 0.2
  → Joins cluster_0001 (collecting, count=2)

Item 3: plain_object
  → Compare to cluster_0001: distance(plain_sig, mountain_mean) <= 0.2
  → Joins cluster_0001 (collecting, count=3)
  → count >= ready_for_teaching (3) → status becomes "ready"

Item 4: sea_object
  → Compare to cluster_0001: distance(sea_sig, mountain_mean) <= 0.2
  → Joins cluster_0001 (collecting, count=4)
  → status becomes "ready"
```

### Result

| Cluster | Members | Status | Variance |
|---------|---------|--------|----------|
| cluster_0001 | mountain, hill, plain, sea | ready | ≈ 0.01 |

All four terrains are close together in signature space (each within
`radius = 0.2` of the cluster mean), so they form a single cluster rather
than four separate ones. Once the cluster reaches `ready_for_teaching = 3`
members it becomes "ready" and is eligible for one-shot teaching. If we
added more mountain-like objects, they'd join cluster_0001 as well.

---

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

### `compile_rule` pipeline (step by step)

**Step 1 — Parse**
`parse_rule(rule_text)` produces a `RuleAST`:
```python
RuleAST(
    concept_name="mountain",
    base=None,
    when=[Predicate(name="has_property", args=["terrain_type", "mountain"])],
    must_not=[],
    properties={"symbol": "mountain", "terrain_type": "mountain"},
    actions=[],
    threshold=0.3,
)
```

**Step 2 — Check for existing concept**
The book is empty, so no conflict. If "mountain" already existed as `active`,
a `TeacherError` would be raised.

**Step 3 — Build signature templates**
Since `positive_example` (the mountain object) is provided, its signature is
used as the template:
```python
signature_templates = {"shape": [0.12, 0.34, ...]}  # 41 floats from mountain
signature_valid = {"shape": True}
```

**Step 4 — Validate against examples**
- Positive example (mountain object): `classify` against the new concept →
  MATCH (confidence >= 0.3). ✅
- Negative examples (hill, plain, sea): `classify` against the new concept →
  UNKNOWN (confidence < 0.3). ✅

**Step 5 — Create and add concept**
```python
concept = Concept(
    name="mountain",
    version=1,
    status="active",
    source="human_taught",
    class_type="object",
    signature_templates={"shape": [...]},
    signature_valid={"shape": True},
    distance_threshold=0.3,
    min_confidence=0.5,
    properties={"symbol": "mountain", "terrain_type": "mountain"},
    allowed_actions=[],
    human_rule=None,
    recognizer_spec=None,
)
book.add(concept)
```

**Step 6 — Mark cluster taught**
```python
memory.bucket.mark_taught("cluster_0001")
# cluster_0001.status = "archived"
```

**No `eval`, no `exec`, no dynamic imports, no LLM.** The rule is parsed into
a `RuleAST` (JSON AST nodes) and evaluated by `match_rule_against_object()` —
a deterministic predicate interpreter.

### Hardening limits

| Limit | Value |
|-------|-------|
| MAX_PREDICATES_PER_RULE | 256 |
| MAX_RULE_CHARS | 65536 |
| MAX_PREDICATE_ARGS | 64 |
| MAX_RULES_PER_CONCEPT | 1024 |
| MAX_ACTIONS_PER_RULE | 256 |

---

## Step 5 — Recognition: does ANYA spot a mountain?

After teaching, `book.classify(obj)` is called on each terrain:

| Object | Terrain type | Result | Concept | Confidence |
|--------|--------------|--------|---------|------------|
| mountain | mountain | MATCH | mountain | ~0.95 |
| hill | hill | UNKNOWN | — | 0.0 |
| plain | plain | UNKNOWN | — | 0.0 |
| sea | sea | UNKNOWN | — | 0.0 |

**Why hill/plain/sea are UNKNOWN:** Their shape signatures are far from the
mountain template. The weighted-L2 distance exceeds `distance_threshold = 0.3`,
so `combined_confidence()` returns 0.0 for each.

**Why mountain is MATCH:** Its signature matches the template (it IS the
template, since it was used as the positive example). Confidence is 1.0 (or
very close), well above `min_confidence = 0.5`.

Only the mountain is recognized.

---

## Step 6 — Generalization: new drawings never seen before

Four NEW drawings (different contours, never shown in training):

| New drawing | Terrain type | Result | Concept | Confidence |
|-------------|--------------|--------|---------|------------|
| new_mountain | mountain | MATCH | mountain | ~0.85 |
| new_hill | hill | UNKNOWN | — | 0.0 |
| new_plain | plain | UNKNOWN | — | 0.0 |
| new_sea | sea | UNKNOWN | — | 0.0 |

**Why new_mountain is recognized:** `NEW_MOUNTAIN` has a different contour than
the original `MOUNTAIN`:
- Original: peak at (4, 9), base width 7, height 9
- New: peak at (5, 10), base width 9, height 10

Despite the differences, both are "tall narrow spikes" with high aspect ratio
(~1.0-1.25). Their shape signatures are close enough that `combined_confidence`
returns >= 0.5 (above `min_confidence`).

**Why hill/plain/sea are still rejected:** Their shape signatures are far from
the mountain template. The geometric differences (short hump, flat rectangle,
wavy line) are preserved in the 41-value shape channel.

This is one-shot generalization: one human-taught example generalizes to
future mountain-like drawings.

---

## Complete execution trace

```
=== ANYA Terrain Bucket — One-Shot Mountain Teaching ===

Step 1 — Extract classical shape signatures
    mountain  type=mountain   aspect=1.286   shape_valid=True
    hill      type=hill       aspect=0.095   shape_valid=True
    plain     type=plain      aspect=0.067   shape_valid=True
    sea       type=sea        aspect=0.017   shape_valid=True

Step 2 — Classify against empty Object Book
    mountain -> UNKNOWN
    hill     -> UNKNOWN
    plain    -> UNKNOWN
    sea      -> UNKNOWN
  All UNKNOWN -> enter Unknown Bucket.

Step 3 — Unknown Bucket clustering
    mountain -> cluster_0001 (count=1, status=collecting)
    hill     -> cluster_0001 (count=2, status=collecting)
    plain    -> cluster_0001 (count=3, status=ready)
    sea      -> cluster_0001 (count=4, status=ready)

Step 4 — One-shot teaching: create 'mountain' concept
  Rule:
    concept mountain:
      when has_property(terrain_type, mountain)
      properties symbol: mountain, terrain_type: mountain
      actions []
      threshold 0.3
  Concept 'mountain' created (status=active, version=1)
  cluster_0001 marked taught/archived

Step 5 — Recognition: does ANYA spot a mountain?
    mountain  type=mountain   -> MATCH    mountain  conf=1.0000  >>> MOUNTAIN
    hill      type=hill       -> UNKNOWN  None      conf=0.0000
    plain     type=plain      -> UNKNOWN  None      conf=0.0000
    sea       type=sea        -> UNKNOWN  None      conf=0.0000

Step 6 — Generalization: new drawings never seen before
    new_mountain  type=mountain   -> MATCH    mountain  conf=0.8502  >>> RECOGNIZED AS MOUNTAIN
    new_hill      type=hill       -> UNKNOWN  None      conf=0.0000
    new_plain     type=plain      -> UNKNOWN  None      conf=0.0000
    new_sea       type=sea        -> UNKNOWN  None      conf=0.0000

=== Summary ===
  4 classical shape signatures extracted (Fourier + Hu + curvature).
  Empty book -> all UNKNOWN -> bucket clusters them.
  One human teaching rule created 'mountain' concept.
  Plains, seas, hills rejected. New mountain recognized.
  One-shot teaching generalizes to future mountain-like drawings.
```

---

## Key concepts demonstrated

| Concept | Where it appears | Code location |
|---------|-----------------|---------------|
| `Object` | Each terrain drawing is an `Object` with `signature` and `domain_state` | `core/object.py` |
| `build_visual_signature` | Fourier + Hu + curvature extraction from contours | `core/signature.py` |
| `ObjectBook()` (empty) | No concepts → everything UNKNOWN | `core/book.py` |
| `MemorySystem().bucket` | UnknownBucket leader clustering | `core/memory.py` |
| `compile_rule` | One-shot human teaching, no LLM | `core/teacher.py` |
| `book.classify(obj)` | Signature-based matching | `core/book.py` |
| `UnknownCluster` | Cluster with count, variance, status | `core/memory.py` |

---

## Implementation note

- Demo: `demos/terrain_bucket_demo.py` on `master` (pulled from the `terrain`
  branch).
- The AV domain (`domains/av/`) on `master` is a related physical-profile
  reference that also uses shape/movement/acceleration signatures from
  `core/signature.py`.

## Related: inductive generalisation for terrain concepts

On the `inductive_generalisation` branch, `demos/terrain_concept_demo.py`
shows how terrain concepts can be taught both via the original one-shot
teaching path (`compile_rule()`) and via inductive generalisation
(`generalise_from_multiple()` with multiple positive and negative instances).
The generalised concept uses shared supertypes (`terrain`), material properties
(`rigid`), and affordances (`can_block`) to recognise new terrain objects of
the same category never seen during teaching.

For a live desktop demonstration of multi-concept composition (APPROACHES ∧
BLOCKS → STOPS_AT) with role-map binding and per-tick evaluation, see
`demos/visualize_av_deduction.py` and its
[full walkthrough](18_av_deduction_demo.md).
