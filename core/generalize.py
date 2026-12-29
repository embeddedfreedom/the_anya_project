# Copyright (C) 2026 Diptopal Basu <embeddedfreedom@gmail.com>
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""Inductive generalisation engine (multi-object, spatiotemporal, multi-example).

Full inductive generalisation over multiple taught instances:

1. Extract descriptors from every object in every instance.
2. Structural alignment: map object roles across instances (e.g. ball in
   instance 1 <-> car in instance 2) based on shared supertype, attributes,
   and relation patterns.
3. Multi-example Least General Generalisation (LGG): compute the most specific
   description that covers ALL positive instances.
4. Negative example refinement: drop constraints that would cause the rule to
   match a negative instance; add must_not constraints for features present
   in negatives but not positives.
5. Compile the generalised rule into an executable predicate so the rule can
   be evaluated against new objects at runtime (``match_concept_against_objects``).

This is deterministic, attribute-based deduction — no neural networks, no
embeddings, no gradient training.  The human always supplies the label and
approves or corrects ANYA's proposed generalisation.
"""

from __future__ import annotations

import copy
import re
import time
from dataclasses import asdict, dataclass
from typing import Any

from core.book import Concept
from core.object import Object

# Reserved variable prefix for generalised object slots.
OBJ_VAR_PREFIX = "obj_"

# Default cap on deduced concept layers (human layer is 0).
DEFAULT_MAX_DEDUCTION_LAYERS = 3

# Attributes considered concrete constraints worth keeping when shared.
CONCRETE_ATTR_KEYS = (
    "material",
    "rigid",
    "deformable",
    "breakable",
    "size",
    "mass",
    "color",
    "shape",
)


# ============================================================================
# Instance descriptor
# ============================================================================

@dataclass
class InstanceDescriptor:
    """Flattened descriptor of one taught instance (N objects over M steps)."""

    instance_id: str
    objects: dict[str, dict[str, Any]]  # object_id -> descriptor
    steps: list[int]
    label: str

    @property
    def object_ids(self) -> list[str]:
        return list(self.objects.keys())


def _promote_to_supertype(class_names: list[str], supertypes: list[str | None] | None = None) -> str:
    """Given concrete class names (and optional supertypes), return the most specific shared supertype."""
    if not class_names:
        return "object"
    if supertypes:
        non_none = [s for s in supertypes if s]
        if non_none and all(s == non_none[0] for s in non_none):
            return non_none[0]
    if all(name == class_names[0] for name in class_names):
        return class_names[0]
    return "object"


def extract_instance_descriptor(
    instance_id: str,
    objects: dict[str, Object],
    steps: list[int] | None,
    label: str,
) -> InstanceDescriptor:
    """Flatten a taught instance of N objects into a comparable descriptor."""
    obj_descs: dict[str, dict[str, Any]] = {}
    for oid, obj in objects.items():
        obj_descs[oid] = extract_object_descriptor(obj)
    return InstanceDescriptor(
        instance_id=instance_id,
        objects=obj_descs,
        steps=steps or [],
        label=label,
    )


def extract_object_descriptor(obj: Object) -> dict[str, Any]:
    """Flatten an Object into a comparable descriptor dict."""
    desc: dict[str, Any] = {
        "class_name": obj.class_name,
        "supertype": obj.supertype or obj.class_name,
        "domain_state": copy.deepcopy(obj.domain_state or {}),
        "space": copy.deepcopy(obj.space) if obj.space is not None else None,
        "kinematics": copy.deepcopy(obj.kinematics) if obj.kinematics is not None else None,
        "material": copy.deepcopy(obj.material) if obj.material is not None else None,
        "relations": copy.deepcopy(obj.relations) if obj.relations is not None else {},
        "trajectory": copy.deepcopy(obj.trajectory) if obj.trajectory else [],
        "affordances": list(obj.affordances or []),
    }
    return desc


def _normalise_descriptor_relations(
    desc: dict[str, Any], mapping: dict[str, str]
) -> dict[str, Any]:
    """Map relation target object IDs to aligned role names.

    This makes relations comparable across positives whose concrete object
    IDs differ (e.g. ``wall_1`` vs ``barrier_1`` both become ``obj_2``).
    """
    normalised = copy.deepcopy(desc)
    relations: dict[str, Any] = {}
    for rel_name, targets in (desc.get("relations") or {}).items():
        if isinstance(targets, (list, tuple, set)):
            mapped = [mapping.get(str(t), str(t)) for t in targets]
            relations[rel_name] = sorted(dict.fromkeys(mapped))
        elif isinstance(targets, str):
            relations[rel_name] = [mapping.get(targets, targets)]
        else:
            relations[rel_name] = targets
    normalised["relations"] = relations
    return normalised


# ============================================================================
# Structural alignment across instances
# ============================================================================

def align_instances(
    instances: list[InstanceDescriptor],
) -> list[dict[str, str]]:
    """Align object roles across multiple instances.

    Returns a list of mappings, one per instance, mapping local object IDs
    to aligned role names (obj_1, obj_2, ...).  Objects are aligned by
    shared supertype, similar attribute profiles, and similar relation
    patterns.

    For a single instance, returns identity mapping (object_id -> obj_N).
    """
    if not instances:
        return []

    if len(instances) == 1:
        inst = instances[0]
        return [
            {oid: f"obj_{i+1}" for i, oid in enumerate(inst.object_ids)}
        ]

    # Use the first instance as the reference template.
    ref = instances[0]
    ref_ids = ref.object_ids
    ref_descs = ref.objects

    alignments: list[dict[str, str]] = []

    for inst in instances:
        if inst is ref:
            alignments.append(
                {oid: f"obj_{i+1}" for i, oid in enumerate(inst.object_ids)}
            )
            continue

        inst_ids = inst.object_ids
        inst_descs = inst.objects

        used_inst: set[str] = set()
        mapping: dict[str, str] = {}

        # Order ref objects so rare supertypes get matched first.
        ref_order = sorted(
            ref_ids,
            key=lambda oid: (
                ref_descs[oid].get("supertype") or "",
                len(ref_descs[oid].get("affordances") or []),
            ),
        )

        for ref_oid in ref_order:
            ref_desc = ref_descs[ref_oid]
            best_inst_oid: str | None = None
            best_score = -1.0

            for inst_oid in inst_ids:
                if inst_oid in used_inst:
                    continue
                inst_desc = inst_descs[inst_oid]
                score = _similarity(ref_desc, inst_desc)
                if score > best_score:
                    best_score = score
                    best_inst_oid = inst_oid

            if best_inst_oid is not None:
                used_inst.add(best_inst_oid)
                ref_index = ref_ids.index(ref_oid)
                mapping[best_inst_oid] = f"obj_{ref_index + 1}"
            else:
                new_index = len([v for v in mapping.values() if v]) + 1
                for inst_oid in inst_ids:
                    if inst_oid not in used_inst:
                        used_inst.add(inst_oid)
                        mapping[inst_oid] = f"obj_{new_index}"
                        break

        alignments.append(mapping)

    return alignments


def _similarity(desc_a: dict[str, Any], desc_b: dict[str, Any]) -> float:
    """Compute similarity between two object descriptors."""
    score = 0.0

    if desc_a.get("supertype") == desc_b.get("supertype"):
        score += 2.0

    if desc_a.get("class_name") == desc_b.get("class_name"):
        score += 1.0

    mat_a = desc_a.get("material") or {}
    mat_b = desc_b.get("material") or {}
    common_keys = set(mat_a.keys()) & set(mat_b.keys())
    if common_keys:
        matches = sum(1 for k in common_keys if mat_a[k] == mat_b[k])
        score += matches / len(common_keys)

    aff_a = set(desc_a.get("affordances") or [])
    aff_b = set(desc_b.get("affordances") or [])
    if aff_a or aff_b:
        union = aff_a | aff_b
        inter = aff_a & aff_b
        score += len(inter) / len(union) if union else 0.0

    rel_a = set((desc_a.get("relations") or {}).keys())
    rel_b = set((desc_b.get("relations") or {}).keys())
    if rel_a or rel_b:
        union = rel_a | rel_b
        inter = rel_a & rel_b
        score += len(inter) / len(union) if union else 0.0

    return score


# ============================================================================
# Multi-example LGG (Least General Generalisation)
# ============================================================================

def generalise_from_multiple(
    positives: list[InstanceDescriptor],
    negatives: list[InstanceDescriptor] | None = None,
    label: str = "concept",
    min_confidence: float = 0.5,
) -> Concept:
    """Generalise from multiple positive instances, refined by negatives.

    This is the core inductive generalisation:

    1. Align object roles across all positive instances.
    2. For each aligned role, compute the LGG of attributes across positives.
    3. Check the generalised rule against negatives; if it matches any
       negative, add must_not constraints to exclude it.
    4. Compile into an executable predicate (stored as recognizer_spec).

    Parameters
    ----------
    positives : list[InstanceDescriptor]
        One or more taught positive instances.  Must be non-empty.
    negatives : list[InstanceDescriptor] | None
        Negative instances that the generalised rule must NOT match.
    label : str
        The human-provided name for the concept.
    min_confidence : float
        Confidence threshold.

    Returns
    -------
    Concept
        A provisional Concept with the generalised rule as human_rule and
        a compiled recognizer_spec for runtime evaluation.
    """
    if not positives:
        raise ValueError("at least one positive instance is required")

    negatives = negatives or []

    # Align instances.
    alignments = align_instances(positives)
    if negatives:
        neg_alignments = align_instances([positives[0]] + negatives)[1:]
    else:
        neg_alignments = []

    # Determine the maximum number of object slots across positives.
    max_slots = max(len(inst.objects) for inst in positives)

    # Build aligned role descriptors: role_name -> list of descriptors across positives.
    role_descriptors: dict[str, list[dict[str, Any]]] = {}
    for inst, mapping in zip(positives, alignments):
        for local_oid, role in mapping.items():
            desc = _normalise_descriptor_relations(
                inst.objects[local_oid], mapping
            )
            role_descriptors.setdefault(role, []).append(desc)

    # Also align negatives for constraint checking.
    neg_role_descriptors: dict[str, list[dict[str, Any]]] = {}
    for inst, mapping in zip(negatives, neg_alignments):
        for local_oid, role in mapping.items():
            desc = inst.objects[local_oid]
            neg_role_descriptors.setdefault(role, []).append(desc)

    # Compute LGG per role.
    role_lgg: dict[str, dict[str, Any]] = {}
    for role, descs in role_descriptors.items():
        role_lgg[role] = _lgg_descriptors(descs)

    # Determine object_slots from the aligned roles.
    max_index = 0
    for role in role_descriptors:
        if role.startswith(OBJ_VAR_PREFIX):
            try:
                idx = int(role[len(OBJ_VAR_PREFIX):])
                max_index = max(max_index, idx)
            except ValueError:
                pass
    object_slots = max(max_index, max_slots)

    # Determine shared supertype across all objects in all positives.
    all_class_names: list[str] = []
    all_supertypes: list[str | None] = []
    for inst in positives:
        for desc in inst.objects.values():
            all_class_names.append(desc["class_name"])
            all_supertypes.append(desc["supertype"])
    shared_supertype = _promote_to_supertype(all_class_names, all_supertypes)
    subtypes = sorted(set(all_class_names))

    # Build the human_rule string.
    rule_lines: list[str] = []
    sorted_roles = sorted(
        role_descriptors.keys(),
        key=lambda r: int(r[len(OBJ_VAR_PREFIX):]) if r.startswith(OBJ_VAR_PREFIX) else 999,
    )
    role_vars = [r for r in sorted_roles if r.startswith(OBJ_VAR_PREFIX)]

    rule_lines.append(f"when {' and '.join(role_vars)} are objects")
    role_supertypes = {
        role: (role_lgg.get(role, {}) or {}).get("supertype")
        for role in role_vars
    }
    st_values = [v for v in role_supertypes.values() if v]
    if (
        st_values
        and len(st_values) == len(role_vars)
        and len(set(st_values)) == 1
    ):
        rule_lines.append(
            f"  and {', '.join(role_vars)} share supertype {st_values[0]!r}"
        )
    else:
        for role in role_vars:
            st = role_supertypes.get(role)
            if st:
                rule_lines.append(f"  and {role} has supertype {st!r}")

    # If every positive object carries trajectory observations, enforce the
    # observed temporal span when matching new objects.
    steps = positives[0].steps
    trajectory_points: int | None = None
    if steps:
        traj_lengths = [
            len(desc.get("trajectory") or [])
            for inst in positives
            for desc in inst.objects.values()
        ]
        if traj_lengths and all(n > 0 for n in traj_lengths):
            trajectory_points = min(traj_lengths)

    # Add per-role concrete constraints from LGG.
    for role in role_vars:
        lgg = role_lgg.get(role, {})
        mat = lgg.get("material") or {}
        if mat:
            for key in CONCRETE_ATTR_KEYS:
                if key in mat:
                    rule_lines.append(
                        f"  and {role}.material.{key} == {mat[key]!r}"
                    )
        aff = lgg.get("affordances") or []
        if aff:
            rule_lines.append(f"  and {role}.affordances contains {aff[0]!r}")
        if trajectory_points is not None:
            rule_lines.append(
                f"  and {role}.trajectory has at least "
                f"{trajectory_points} points"
            )

    # Add spatiotemporal relations from LGG (targets are already role names).
    for role in role_vars:
        lgg = role_lgg.get(role, {})
        rels = lgg.get("relations") or {}
        for rel_name in sorted(rels):
            targets = rels[rel_name]
            if not targets:
                continue
            if not isinstance(targets, (list, tuple, set)):
                targets = [targets]
            target_str = ", ".join(str(t) for t in targets)
            if steps:
                rule_lines.append(
                    f"  and {role}.relations.{rel_name} contains {target_str} over steps {steps}"
                )
            else:
                rule_lines.append(
                    f"  and {role}.relations.{rel_name} contains {target_str}"
                )

    # Negative refinement.
    if negatives:
        neg_constraints = _negative_refinement(
            role_vars, role_lgg, neg_role_descriptors
        )
        if neg_constraints:
            rule_lines.append("  and must_not:")
            for nc in neg_constraints:
                rule_lines.append(f"    {nc}")

    rule_lines.append(f"then concept = {label}")
    human_rule = "\n".join(rule_lines)

    # Compile into executable RuleAST.
    recognizer_spec = _compile_rule_ast(
        role_vars,
        role_lgg,
        shared_supertype,
        steps,
        negatives,
        neg_role_descriptors,
        trajectory_points=trajectory_points,
    )

    temporal_horizon = len(steps) if steps else 1

    concept = Concept(
        name=label,
        version=1,
        status="provisional",
        source="human_taught",
        class_type="object",
        supertype=shared_supertype,
        subtypes=subtypes,
        object_slots=object_slots,
        temporal_horizon=temporal_horizon,
        generalized_from=[oid for inst in positives for oid in inst.object_ids],
        proposed_by="induction",
        layer="deduced",
        human_rule=human_rule,
        recognizer_spec=recognizer_spec,
        allowed_actions=[],
        min_confidence=min_confidence,
        distance_threshold=0.3,
        created_at=time.time(),
        updated_at=time.time(),
    )
    return concept



def _lgg_descriptors(
    descriptors: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute the Least General Generalisation of multiple descriptors.

    For each attribute, keep the value only if it is identical across ALL
    descriptors; otherwise drop it (generalise to "any").
    """
    if not descriptors:
        return {}

    result: dict[str, Any] = {}

    # Simple keys: keep if identical across all.
    for key in ("class_name", "supertype"):
        values = [d.get(key) for d in descriptors]
        if values and all(v == values[0] for v in values):
            result[key] = values[0]

    # domain_state: keep key only if identical across all.
    ds_values: dict[str, list[Any]] = {}
    for d in descriptors:
        for k, v in (d.get("domain_state") or {}).items():
            ds_values.setdefault(k, []).append(v)
    result["domain_state"] = {
        k: vals[0] for k, vals in ds_values.items() if all(x == vals[0] for x in vals)
    }

    # space: keep if identical across all.
    space_values = [d.get("space") for d in descriptors]
    result["space"] = space_values[0] if all(s == space_values[0] for s in space_values) else None

    # kinematics: keep if identical across all.
    kin_values = [d.get("kinematics") for d in descriptors]
    result["kinematics"] = kin_values[0] if all(k == kin_values[0] for k in kin_values) else None

    # material: keep key only if identical across all.
    mat_values: dict[str, list[Any]] = {}
    for d in descriptors:
        for k, v in (d.get("material") or {}).items():
            mat_values.setdefault(k, []).append(v)
    result["material"] = {
        k: vals[0] for k, vals in mat_values.items() if all(x == vals[0] for x in vals)
    }

    # affordances: intersection (must be present in all).
    aff_sets = [set(d.get("affordances") or []) for d in descriptors]
    result["affordances"] = sorted(set.intersection(*aff_sets)) if aff_sets else []

    # relations: keep relation name if present in all.
    rel_values: dict[str, list[Any]] = {}
    for d in descriptors:
        for k, v in (d.get("relations") or {}).items():
            rel_values.setdefault(k, []).append(v)
    result["relations"] = {}
    for k, vals in rel_values.items():
        if all(v == vals[0] for v in vals):
            result["relations"][k] = vals[0]

    return result


def _negative_refinement(
    role_vars: list[str],
    role_lgg: dict[str, dict[str, Any]],
    neg_role_descriptors: dict[str, list[dict[str, Any]]],
) -> list[str]:
    """Generate must_not constraints to exclude negative instances.

    For each negative object descriptor, find features that are present in the
    negative but not generalised in the positive LGG.
    """
    constraints: list[str] = []

    if not neg_role_descriptors:
        return constraints

    seen: set[str] = set()
    for neg_role, neg_descs in sorted(neg_role_descriptors.items()):
        for neg_desc in neg_descs:
            pos_lgg = role_lgg.get(neg_role, {}) or {}
            pos_mat = pos_lgg.get("material") or {}
            neg_mat = neg_desc.get("material") or {}
            for key in sorted(neg_mat):
                val = neg_mat[key]
                if key in pos_mat and pos_mat[key] == val:
                    continue
                line = f"{neg_role}.material.{key} != {val!r}"
                if line not in seen:
                    seen.add(line)
                    constraints.append(line)

            pos_aff = set(pos_lgg.get("affordances") or [])
            neg_aff = set(neg_desc.get("affordances") or [])
            for aff in sorted(neg_aff - pos_aff):
                line = f"{neg_role}.affordances != {aff!r}"
                if line not in seen:
                    seen.add(line)
                    constraints.append(line)

    return constraints


def _compile_rule_ast(
    role_vars: list[str],
    role_lgg: dict[str, dict[str, Any]],
    shared_supertype: str,
    steps: list[int] | None,
    negatives: list[InstanceDescriptor] | None,
    neg_role_descriptors: dict[str, list[dict[str, Any]]],
    trajectory_points: int | None = None,
) -> dict[str, Any] | None:
    """Compile the generalised rule into an executable RuleAST dict.

    The AST uses predicate ops that the teacher's _evaluate_predicate can
    handle, with role variable names resolved at match time.
    """
    when_predicates: list[dict[str, Any]] = []

    # Per-role supertype constraints (roles may have different supertypes).
    for role in role_vars:
        role_supertype = (role_lgg.get(role, {}) or {}).get("supertype")
        if role_supertype:
            when_predicates.append({
                "op": "has_property",
                "args": [f"{role}.supertype", role_supertype],
            })

    # Material constraints.
    for role in role_vars:
        lgg = role_lgg.get(role, {})
        mat = lgg.get("material") or {}
        for key in CONCRETE_ATTR_KEYS:
            if key in mat:
                when_predicates.append({
                    "op": "has_property",
                    "args": [f"{role}.material.{key}", mat[key]],
                })

    # Affordance constraints.
    for role in role_vars:
        lgg = role_lgg.get(role, {})
        aff = lgg.get("affordances") or []
        for a in aff:
            when_predicates.append({
                "op": "has_property",
                "args": [f"{role}.affordances", a],
            })

    # Temporal trajectory requirement when the positives carried trajectories.
    if trajectory_points is not None:
        for role in role_vars:
            when_predicates.append({
                "op": "trajectory",
                "args": [role, int(trajectory_points)],
            })

    # Relation constraints. Targets are aligned role names (e.g. "obj_2").
    seen_relations: set[tuple[str, str, str]] = set()
    for role in role_vars:
        lgg = role_lgg.get(role, {})
        rels = lgg.get("relations") or {}
        for rel_name in sorted(rels):
            targets = rels[rel_name]
            if not targets:
                continue
            if not isinstance(targets, (list, tuple, set)):
                targets = [targets]
            for target in targets:
                key = (role, rel_name, str(target))
                if key in seen_relations:
                    continue
                seen_relations.add(key)
                when_predicates.append({
                    "op": "relation",
                    "args": [role, rel_name, str(target)],
                })

    # must_not predicates from negative refinement.
    must_not_predicates: list[dict[str, Any]] = []
    seen_must_not: set[tuple[str, str, str]] = set()
    if negatives:
        for neg_role, neg_descs in sorted(neg_role_descriptors.items()):
            for neg_desc in neg_descs:
                neg_mat = neg_desc.get("material") or {}
                pos_lgg = role_lgg.get(neg_role, {}) or {}
                pos_mat = pos_lgg.get("material") or {}
                for key in sorted(neg_mat):
                    val = neg_mat[key]
                    if key in pos_mat and pos_mat[key] == val:
                        continue
                    dedupe_key = ("material", f"{neg_role}.material.{key}", repr(val))
                    if dedupe_key in seen_must_not:
                        continue
                    seen_must_not.add(dedupe_key)
                    must_not_predicates.append({
                        "op": "has_property",
                        "args": [f"{neg_role}.material.{key}", val],
                    })
                pos_aff = set(pos_lgg.get("affordances") or [])
                for aff in sorted(set(neg_desc.get("affordances") or []) - pos_aff):
                    dedupe_key = ("aff", f"{neg_role}.affordances", repr(aff))
                    if dedupe_key in seen_must_not:
                        continue
                    seen_must_not.add(dedupe_key)
                    must_not_predicates.append({
                        "op": "has_property",
                        "args": [f"{neg_role}.affordances", aff],
                    })

    if not when_predicates and not must_not_predicates:
        return None

    return {
        "op": "rule",
        "concept_name": "generalised",
        "roles": list(role_vars),
        "base": None,
        "when": when_predicates,
        "must_not": must_not_predicates,
        "properties": {},
        "actions": [],
        "threshold": 0.3,
    }


# ============================================================================
# Multi-object rule matching
# ============================================================================

def match_concept_against_objects(
    recognizer_spec: dict[str, Any] | None,
    bound_objects: dict[str, Object],
    book: Any = None,
) -> bool:
    """Evaluate a compiled recognizer_spec against a set of bound objects.

    ``bound_objects`` maps role names (e.g. "obj_1", "obj_2") to Object
    instances.  The recognizer_spec's predicates reference these role names
    (e.g. "obj_1.supertype", "obj_1.approaches obj_2").

    Parameters
    ----------
    recognizer_spec : dict | None
        The compiled rule AST from _compile_rule_ast.
    bound_objects : dict[str, Object]
        Role name -> Object mapping for the current candidate match.
    book : Any | None
        The ObjectBook (passed to predicate evaluators that need it).

    Returns
    -------
    bool
        True if all when predicates are satisfied and no must_not predicates
        are satisfied.
    """
    if recognizer_spec is None:
        return True

    # Resolve role variables to actual objects for predicate evaluation.
    def resolve_obj(role_or_id: str) -> Object | None:
        """Resolve a role name (obj_1) or object ID to the bound Object."""
        if role_or_id in bound_objects:
            return bound_objects[role_or_id]
        # Try as a direct object ID.
        for obj in bound_objects.values():
            if obj.id == role_or_id:
                return obj
        return None

    def get_prop(obj: Object, path: str) -> Any:
        """Get a property by dotted path, e.g. 'material.rigid' or 'supertype'."""
        if path == "supertype":
            value = getattr(obj, "supertype", None)
            return value if value is not None else getattr(obj, "class_name", None)
        parts = path.split(".")
        val: Any = obj
        for part in parts:
            if isinstance(val, dict):
                val = val.get(part)
            elif hasattr(val, part):
                val = getattr(val, part)
            else:
                return None
            if val is None:
                return None
        return val

    def eval_predicate(pred: dict[str, Any]) -> bool:
        op = pred.get("op", "")
        args = pred.get("args", [])

        if op == "has_property":
            prop_path = str(args[0])
            expected = args[1] if len(args) > 1 else None
            # Split role from property path: "obj_1.material.rigid" -> role="obj_1", path="material.rigid"
            parts = prop_path.split(".", 1)
            role_name = parts[0]
            prop_path_rest = parts[1] if len(parts) > 1 else ""
            obj = resolve_obj(role_name)
            if obj is None:
                return False
            val = get_prop(obj, prop_path_rest)
            if expected is None:
                return val is not None
            # If the resolved value is a list, check membership.
            if isinstance(val, (list, tuple, set)):
                return any(
                    str(item).lower() == str(expected).lower()
                    for item in val
                )
            return val == expected or str(val).lower() == str(expected).lower()

        if op == "trajectory":
            role = str(args[0])
            required = int(args[1]) if len(args) > 1 else 0
            obj = resolve_obj(role)
            if obj is None:
                return False
            trajectory = getattr(obj, "trajectory", None) or []
            return len(trajectory) >= required

        if op == "relation":
            a_role, rel, b_role = str(args[0]), str(args[1]), str(args[2])
            obj_a = resolve_obj(a_role)
            obj_b = resolve_obj(b_role)
            if obj_a is None:
                return False
            relations = obj_a.relations or {}
            targets = relations.get(rel, [])
            if isinstance(targets, (list, tuple, set)):
                target_ids = [str(t) for t in targets]
            elif isinstance(targets, str):
                target_ids = [targets]
            else:
                return False
            if obj_b is not None:
                return obj_b.id in target_ids
            if b_role in bound_objects:
                return False
            return b_role in target_ids

        return False

    # Evaluate when predicates.
    for pred in recognizer_spec.get("when", []):
        if not eval_predicate(pred):
            return False

    # Evaluate must_not predicates.
    for pred in recognizer_spec.get("must_not", []):
        if eval_predicate(pred):
            return False

    return True


def _parse_rule_literal(text: str) -> Any:
    """Parse a literal value used in generalised rule text."""
    stripped = text.strip()
    try:
        import ast

        return ast.literal_eval(stripped)
    except Exception:
        lowered = stripped.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        if lowered in ("none", "null"):
            return None
        return stripped.strip("'\"")


def _values_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, (list, tuple, set)):
        return any(_values_equal(item, expected) for item in actual)
    if isinstance(actual, bool) or isinstance(expected, bool):
        return str(actual).lower() == str(expected).lower()
    try:
        return float(actual) == float(expected)
    except (TypeError, ValueError):
        return str(actual).lower() == str(expected).lower()


def _get_object_path(obj: Object, path: str) -> Any:
    value: Any = obj
    for part in path.split("."):
        if isinstance(value, dict):
            value = value.get(part)
        else:
            value = getattr(value, part, None)
        if value is None:
            return None
    return value


def _match_generalised_text(
    rule_text: str | None,
    bound_objects: dict[str, Object],
) -> bool | None:
    """Evaluate generated pseudo-rule text against bound role objects.

    Returns ``None`` when the text contains no recognisable constraints (i.e.
    the concept has no executable rule in this format).
    """
    if not rule_text or not isinstance(rule_text, str):
        return None
    saw_constraint = False
    matched = True
    in_must_not = False

    for raw_line in rule_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("when "):
            rest = line[len("when "):].strip()
            if " hits " in rest:
                left, right = rest.split(" hits ", 1)
                left = left.strip()
                right = right.split(" over steps", 1)[0].strip()
                saw_constraint = True
                if left in bound_objects and right in bound_objects:
                    left_obj = bound_objects[left]
                    right_obj = bound_objects[right]
                    relations = getattr(left_obj, "relations", None) or {}
                    targets = (
                        relations.get("hits", [])
                        if isinstance(relations, dict)
                        else []
                    )
                    if not isinstance(targets, (list, tuple, set)):
                        targets = [targets]
                    target_ids = {str(target) for target in targets}
                    if str(getattr(right_obj, "id", "")) not in target_ids:
                        matched = False
                else:
                    # Literal object IDs from the taught-instance human layer.
                    # Both IDs must be bound in the taught order; reversed
                    # role bindings must not satisfy the rule.
                    def _role_order_key(role: str) -> tuple[str, int, str]:
                        prefix, sep, suffix = str(role).rpartition("_")
                        if sep and suffix.isdigit():
                            return prefix, int(suffix), str(role)
                        return str(role), 0, str(role)

                    roles = sorted(
                        bound_objects.keys(), key=_role_order_key
                    )
                    left_roles = [
                        role
                        for role in roles
                        if str(getattr(bound_objects[role], "id", ""))
                        == left
                    ]
                    right_roles = [
                        role
                        for role in roles
                        if str(getattr(bound_objects[role], "id", ""))
                        == right
                    ]
                    if (
                        not left_roles
                        or not right_roles
                        or roles.index(left_roles[0])
                        >= roles.index(right_roles[0])
                    ):
                        matched = False
            continue
        if line.startswith("then concept"):
            continue
        if line in ("and must_not:", "must_not:"):
            in_must_not = True
            continue
        if line.startswith("and "):
            line = line[4:].strip()
        if not line:
            continue

        if ".trajectory has at least " in line:
            lhs, rhs = line.split(".trajectory has at least ", 1)
            role = lhs.strip()
            try:
                required = int(rhs.split()[0])
            except (ValueError, IndexError):
                required = 0
            saw_constraint = True
            obj = bound_objects.get(role)
            condition = obj is not None and len(
                getattr(obj, "trajectory", None) or []
            ) >= required
            if in_must_not:
                if condition:
                    matched = False
            elif not condition:
                matched = False
            continue

        if " share supertype " in line:
            roles_part, value_part = line.split(" share supertype ", 1)
            roles = [
                role.strip()
                for role in roles_part.replace("and ", "").split(",")
                if role.strip()
            ]
            expected = _parse_rule_literal(value_part)
            saw_constraint = True
            for role in roles:
                obj = bound_objects.get(role)
                if obj is None:
                    condition = False
                else:
                    supertype = getattr(obj, "supertype", None) or getattr(
                        obj, "class_name", None
                    )
                    condition = _values_equal(supertype, expected)
                if in_must_not:
                    if condition:
                        matched = False
                elif not condition:
                    matched = False
            continue

        if " has supertype " in line:
            role, value_part = line.split(" has supertype ", 1)
            role = role.strip()
            expected = _parse_rule_literal(value_part)
            saw_constraint = True
            obj = bound_objects.get(role)
            supertype = (
                (getattr(obj, "supertype", None) or getattr(obj, "class_name", None))
                if obj is not None
                else None
            )
            condition = obj is not None and _values_equal(supertype, expected)
            if in_must_not:
                if condition:
                    matched = False
            elif not condition:
                matched = False
            continue

        if " != " in line and in_must_not:
            lhs, rhs = line.split(" != ", 1)
            lhs = lhs.strip()
            expected = _parse_rule_literal(rhs)
            saw_constraint = True
            role, _, path = lhs.partition(".")
            obj = bound_objects.get(role)
            if obj is not None and path == "affordances":
                value = getattr(obj, "affordances", None) or []
                if any(_values_equal(item, expected) for item in value):
                    matched = False
            elif obj is not None:
                value = _get_object_path(obj, path)
                if _values_equal(value, expected):
                    matched = False
            continue

        if " contains " in line:
            lhs, rhs = line.split(" contains ", 1)
            lhs = lhs.strip()
            rhs = rhs.split(" over steps", 1)[0].strip()
            saw_constraint = True
            role, _, path = lhs.partition(".")
            obj = bound_objects.get(role)
            condition = False
            if obj is not None and path.startswith("relations."):
                rel_name = path.split(".", 1)[1]
                relations = getattr(obj, "relations", None) or {}
                targets = relations.get(rel_name, [])
                if not isinstance(targets, (list, tuple, set)):
                    targets = [targets]
                target_ids = [str(t) for t in targets]
                condition = True
                for token in [
                    item.strip() for item in rhs.split(",") if item.strip()
                ]:
                    target_obj = bound_objects.get(token)
                    if target_obj is not None:
                        if str(getattr(target_obj, "id", "")) not in target_ids:
                            condition = False
                            break
                    else:
                        expected = _parse_rule_literal(token)
                        if not any(
                            _values_equal(tid, expected) or str(tid) == str(expected)
                            for tid in target_ids
                        ):
                            condition = False
                            break
            elif obj is not None:
                value = _get_object_path(obj, path)
                expected = _parse_rule_literal(rhs)
                condition = _values_equal(value, expected)
            if in_must_not:
                if condition:
                    matched = False
            elif not condition:
                matched = False
            continue

        if " == " in line:
            lhs, rhs = line.split(" == ", 1)
            lhs = lhs.strip()
            expected = _parse_rule_literal(rhs)
            saw_constraint = True
            role, _, path = lhs.partition(".")
            obj = bound_objects.get(role)
            condition = False
            if obj is not None:
                value = _get_object_path(obj, path)
                condition = _values_equal(value, expected)
            if in_must_not:
                if condition:
                    matched = False
            elif not condition:
                matched = False
            continue

    if not saw_constraint:
        return None
    return matched


def concept_has_executable_rule(concept: Concept) -> bool:
    """True when a concept has a recogniser spec or parseable rule text."""
    if concept.recognizer_spec:
        return True
    text = concept.human_rule
    if not text:
        return False
    try:
        from core.teacher import parse_rule

        parse_rule(text)
        return True
    except Exception:
        pass
    return _match_generalised_text(text, {}) is not None


# Backward-compatible private alias.
_concept_has_executable_rule = concept_has_executable_rule


def _own_concept_match(
    concept: Concept,
    bound_objects: dict[str, Object],
    book: Any,
) -> bool | None:
    """Evaluate a concept's own rule; ``None`` means no executable rule."""
    if concept.recognizer_spec:
        spec = concept.recognizer_spec
        if isinstance(spec, dict) and "roles" in spec:
            return match_concept_against_objects(spec, bound_objects, book=book)
        primary = next(iter(bound_objects.values()), None)
        if primary is None:
            return False
        try:
            from core.teacher import match_rule_spec

            return bool(match_rule_spec(spec, primary, book=book))
        except Exception:
            return False

    if concept.human_rule:
        primary = next(iter(bound_objects.values()), None)
        if primary is not None:
            try:
                from core.teacher import parse_rule, match_rule_against_object

                ast = parse_rule(concept.human_rule)
                return bool(match_rule_against_object(ast, primary, book=book))
            except Exception:
                pass
        text_match = _match_generalised_text(concept.human_rule, bound_objects)
        if text_match is not None:
            return text_match
    return None


def _evaluate_chain(
    concept: Concept,
    bound_objects: dict[str, Object],
    book: Any,
    max_layers: int,
    depth: int,
    visited: set[str],
) -> tuple[bool | None, list[str]]:
    if depth > max_layers:
        return False, []

    chain_trace: list[str] = [concept.name]
    own_match = _own_concept_match(concept, bound_objects, book)

    parent_match: bool | None = None
    if concept.parent_concept and book is not None:
        parent = getattr(book, "concepts", {}).get(concept.parent_concept)
        if parent is not None and parent.name not in visited:
            parent_match, parent_trace = _evaluate_chain(
                parent,
                bound_objects,
                book,
                max_layers,
                depth + 1,
                visited | {parent.name},
            )
            chain_trace.extend(parent_trace)

    composition_match: bool | None = None
    if concept.composition and book is not None:
        bases = concept.composition.get("bases", []) or []
        operator = str(concept.composition.get("operator", "AND")).upper()
        params = concept.composition.get("parameters") or {}
        role_map = params.get("role_map") if isinstance(params, dict) else None
        base_matches: list[bool] = []
        for base_name in bases:
            base = getattr(book, "concepts", {}).get(base_name)
            if base is None or base.name in visited:
                chain_trace.append(str(base_name))
                base_matches.append(False)
                continue
            base_bound = bound_objects
            if isinstance(role_map, dict):
                mapping = role_map.get(base.name, role_map.get(base_name))
                if isinstance(mapping, dict):
                    base_bound = {}
                    missing = False
                    for base_role, global_role in mapping.items():
                        if global_role in bound_objects:
                            base_bound[str(base_role)] = bound_objects[global_role]
                        else:
                            missing = True
                    if missing:
                        chain_trace.append(base.name)
                        base_matches.append(False)
                        continue
            base_match, base_trace = _evaluate_chain(
                base,
                base_bound,
                book,
                max_layers,
                depth + 1,
                visited | {base.name},
            )
            chain_trace.extend(base_trace)
            # A composition base that cannot be evaluated (no executable
            # rule, e.g. an unruled concept) does not satisfy the base.
            base_matches.append(bool(base_match))
        if base_matches:
            composition_match = (
                any(base_matches) if operator == "OR" else all(base_matches)
            )

    # Own rule is primary. Parent lineage is provenance/fallback; explicit
    # composition constrains the concept when present.
    if own_match is not None:
        matched: bool | None = own_match
        if composition_match is not None:
            matched = matched and composition_match
        return matched, chain_trace

    if composition_match is not None and parent_match is not None:
        return bool(composition_match or parent_match), chain_trace
    if composition_match is not None:
        return composition_match, chain_trace
    if parent_match is not None:
        return parent_match, chain_trace
    return None, chain_trace


def evaluate_concept_chain(
    concept: Concept,
    bound_objects: dict[str, Object],
    book: Any,
    max_layers: int = DEFAULT_MAX_DEDUCTION_LAYERS,
    current_layer: int = 0,
) -> tuple[bool, list[str]]:
    """Evaluate a concept with chained parent/composition evaluation.

    At most ``max_layers`` parent/composition hops are followed (the
    evaluated concept is depth 0, so ``max_layers=3`` reaches through a
    layer-3 deduction to its layer-0 human root; ``max_layers=0`` evaluates
    only the concept itself).  A concept with no executable rule is not
    acted upon: it returns ``False`` for a root concept, and is neutral
    (ignored rather than failing) when encountered inside a chain.

    Returns ``(matched, chain_trace)`` where ``chain_trace`` lists concept
    names visited in order.
    """
    try:
        max_layers = max(0, int(max_layers))
    except (TypeError, ValueError):
        max_layers = DEFAULT_MAX_DEDUCTION_LAYERS
    try:
        start_layer = max(0, int(current_layer))
    except (TypeError, ValueError):
        start_layer = 0
    matched, chain_trace = _evaluate_chain(
        concept,
        bound_objects,
        book,
        max_layers,
        start_layer,
        {concept.name},
    )
    return (bool(matched) if matched is not None else False), chain_trace


def log_unruled_concept(
    memory: Any,
    concept: Concept,
    domain: str,
    decision_trace_id: str | None = None,
    objects_involved: list[str] | None = None,
    reason: str = "concept has no executable rule",
    episode_id: str | None = None,
) -> str | None:
    """Log a concept that has no executable rule as a discrepancy.

    The concept is NOT acted upon — it is only recorded for later human
    review.  Returns the discrepancy ID (or ``None`` when no memory is given).
    """
    if memory is None:
        return None
    record = memory.log_discrepancy(
        domain=domain or "engine",
        kind="unruled_concept",
        severity="info",
        episode_id=episode_id,
        decision_trace_id=decision_trace_id,
        expected={
            "status": "has_executable_rule",
            "concept": concept.name,
            "layer_index": concept.layer_index,
        },
        actual={
            "status": "no_executable_rule",
            "concept": concept.name,
            "layer_index": concept.layer_index,
            "parent_concept": concept.parent_concept,
            "concept_chain": list(concept.concept_chain or []),
            "reason": reason,
        },
        context={
            "concept_name": concept.name,
            "concept_layer": concept.layer_index,
            "objects_involved": list(objects_involved or []),
            "has_human_rule": concept.human_rule is not None,
            "has_recognizer_spec": concept.recognizer_spec is not None,
            "has_composition": concept.composition is not None,
        },
    )
    return getattr(record, "id", None)


def _layer_index_of(concept: Concept, default: int = 0) -> int:
    value = getattr(concept, "layer_index", default)
    try:
        return int(default if value is None else value)
    except (TypeError, ValueError):
        return default


def _same_induced_concept(
    existing: Concept,
    layer_index: int,
    parent_name: str | None,
) -> bool:
    return (
        getattr(existing, "proposed_by", None) == "induction"
        and getattr(existing, "layer", None) == "deduced"
        and _layer_index_of(existing, -1) == layer_index
        and getattr(existing, "parent_concept", None) == parent_name
    )


def induce_from_interaction(
    objects: dict[str, Object],
    label: str,
    book: Any,
    steps: list[int] | None = None,
    max_layers: int = DEFAULT_MAX_DEDUCTION_LAYERS,
    memory: Any = None,
    domain: str = "engine",
    decision_trace_id: str | None = None,
    min_confidence: float = 0.5,
    parent_concept: str | Concept | None = None,
    episode_id: str | None = None,
) -> dict[str, Any]:
    """Induce a provisional concept from interacting objects at runtime.

    The concept is deduced at layer 1 (or ``parent.layer_index + 1`` when a
    parent concept is supplied).  ``max_layers`` caps the allowed layer depth;
    when exceeded no concept is created.  Existing induced concepts are reused
    rather than overwritten, and existing human/other concepts are never
    clobbered.  Concepts without an executable rule are logged as
    ``unruled_concept`` discrepancies and not acted upon.

    Returns a dict with keys ``concept``, ``induced``, ``logged_unruled``,
    ``has_rule``, ``discrepancy_id``, ``reason``.
    """
    try:
        max_layers = int(max_layers)
    except (TypeError, ValueError):
        max_layers = 0

    parent: Concept | None = None
    if parent_concept is not None and book is not None:
        if isinstance(parent_concept, Concept):
            parent = parent_concept
        else:
            parent = getattr(book, "concepts", {}).get(str(parent_concept))
    elif book is not None:
        # If a human root concept already uses this label, link the induced
        # layer beneath it instead of clobbering or orphaning it.
        existing_root = getattr(book, "concepts", {}).get(label)
        if (
            existing_root is not None
            and getattr(existing_root, "layer", None) == "human"
            and _layer_index_of(existing_root, -1) == 0
        ):
            parent = existing_root
    parent_name = parent.name if parent is not None else None
    layer_index = (_layer_index_of(parent, 0) + 1) if parent is not None else 1
    if layer_index < 1:
        layer_index = 1

    if max_layers < 1 or layer_index > max_layers:
        return {
            "concept": None,
            "induced": False,
            "logged_unruled": False,
            "has_rule": False,
            "discrepancy_id": None,
            "reason": "layer_cap",
            "layer_index": layer_index,
        }

    inst = extract_instance_descriptor("inst_runtime", objects, steps, label)
    concept = generalise_from_multiple(
        positives=[inst],
        negatives=None,
        label=label,
        min_confidence=min_confidence,
    )
    concept.name = label
    concept.layer_index = layer_index
    concept.proposed_by = "induction"
    concept.layer = "deduced"
    concept.parent_concept = parent_name
    parent_chain = list(parent.concept_chain) if (
        parent is not None and parent.concept_chain
    ) else ([parent.name] if parent is not None else [])
    concept.concept_chain = parent_chain + [label]

    has_rule = concept_has_executable_rule(concept)
    if book is not None:
        concepts = getattr(book, "concepts", {})
        candidate_name = label
        existing = concepts.get(candidate_name)
        reusable = (
            existing is not None
            and _same_induced_concept(existing, layer_index, parent_name)
            and not (
                has_rule and not concept_has_executable_rule(existing)
            )
        )
        if reusable:
            return {
                "concept": existing,
                "induced": False,
                "logged_unruled": False,
                "has_rule": concept_has_executable_rule(existing),
                "discrepancy_id": None,
                "reason": "already_exists",
                "layer_index": layer_index,
            }
        if existing is not None:
            candidate_name = f"{label}::L{layer_index}"
            existing = concepts.get(candidate_name)
            reusable = (
                existing is not None
                and _same_induced_concept(existing, layer_index, parent_name)
                and not (
                    has_rule and not concept_has_executable_rule(existing)
                )
            )
            if reusable:
                return {
                    "concept": existing,
                    "induced": False,
                    "logged_unruled": False,
                    "has_rule": concept_has_executable_rule(existing),
                    "discrepancy_id": None,
                    "reason": "already_exists",
                    "layer_index": layer_index,
                }
            suffix = 2
            base_candidate = candidate_name
            while candidate_name in concepts:
                candidate_name = f"{base_candidate}::{suffix}"
                suffix += 1
        concept.name = candidate_name
        book.add(concept)

    logged_unruled = False
    discrepancy_id = None
    if not has_rule:
        discrepancy_id = log_unruled_concept(
            memory=memory,
            concept=concept,
            domain=domain,
            decision_trace_id=decision_trace_id,
            objects_involved=list(objects.keys()),
            reason="induced concept has no executable rule — not acted upon",
            episode_id=episode_id,
        )
        logged_unruled = discrepancy_id is not None

    return {
        "concept": concept,
        "induced": True,
        "logged_unruled": logged_unruled,
        "has_rule": has_rule,
        "discrepancy_id": discrepancy_id,
        "reason": "induced",
        "layer_index": layer_index,
    }


# ============================================================================
# Public API (backward compatible)
# ============================================================================

def generalise_instance(
    objects: dict[str, Object],
    label: str,
    steps: list[int] | None = None,
    min_confidence: float = 0.5,
) -> Concept:
    """Generalise a single taught instance (backward-compatible wrapper).

    This creates one InstanceDescriptor and calls generalise_from_multiple.
    For full inductive generalisation with multiple examples and negatives,
    use generalise_from_multiple() directly.
    """
    inst = extract_instance_descriptor("inst_1", objects, steps, label)
    return generalise_from_multiple(
        positives=[inst],
        negatives=None,
        label=label,
        min_confidence=min_confidence,
    )


def refine_concept(
    concept: Concept,
    correction: str,
    new_label: str | None = None,
) -> Concept:
    """Apply a human correction to a proposed concept.

    Parameters
    ----------
    concept : Concept
        The provisional concept ANYA proposed.
    correction : str
        Human feedback.  Examples: "this is collision, not sanction",
        "restrict to economic context", "require two objects".
    new_label : str | None
        If the human wants to rename the concept (e.g. from "sanction" to
        "collision"), provide the new name here.

    Returns
    -------
    Concept
        A new (or updated) Concept reflecting the correction.
    """
    import copy as _copy
    prior = _copy.deepcopy(concept.__dict__)
    concept.version = int(concept.version) + 1
    concept.updated_at = time.time()

    if new_label is not None:
        concept.name = new_label

    concept.version_history.append(
        {
            "version": concept.version,
            "timestamp": concept.updated_at,
            "change_type": "correction",
            "summary": f"human correction: {correction}",
            "previous_snapshot": prior,
            "author": "human",
            "reason": correction,
        }
    )

    lowered = correction.lower()
    if "collision" in lowered and "sanction" in lowered:
        concept.status = "retired"
        concept.proposed_by = "induction"
    elif "restrict" in lowered or "economic" in lowered:
        if concept.human_rule:
            concept.human_rule += f"\n  and context matches {correction}"

    return concept


# ============================================================================
# Automatic concept composition from co-occurring shared-object matches
# ============================================================================

def _strip_layer_suffix(name: str) -> str:
    return re.sub(r"::L\d+(?:::\d+)?$", "", str(name)) or str(name)


def _is_lineage_pair(concept_a: Concept, concept_b: Concept) -> bool:
    """True when one concept is a direct parent/ancestor of the other."""
    return (
        concept_a.parent_concept == concept_b.name
        or concept_b.parent_concept == concept_a.name
        or (
            concept_a.name in (concept_b.concept_chain or [])
            and concept_a.name != concept_b.name
        )
        or (
            concept_b.name in (concept_a.concept_chain or [])
            and concept_a.name != concept_b.name
        )
    )


def _composition_signature(
    bases: list[str],
    role_map: dict[str, dict[str, str]],
) -> tuple[tuple[str, ...], tuple[tuple[str, tuple[tuple[str, str], ...]], ...]]:
    """Canonical deduplication key for an AND composition."""
    sorted_bases = tuple(sorted(bases))
    sorted_map = tuple(
        (b, tuple(sorted((role_map.get(b) or {}).items())))
        for b in sorted_bases
    )
    return (sorted_bases, sorted_map)


def compose_concepts_from_matches(
    matches: list[dict[str, Any]],
    book: Any,
    max_compositions: int = 8,
    max_slots: int = 6,
    *,
    add_to_book: bool = True,
    existing_proposals: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Auto-propose provisional composed concepts from co-occurring matches.

    Inspects pairs of distinct non-composed concepts that matched in the same
    thought step and share at least one object ID.  For each new canonical
    ``(bases, role_map)`` combination, creates a ``status="provisional"``
    composed ``Concept`` (operator ``"AND"``) with unified global role names
    (``obj_1``, ``obj_2``, ...).

    When ``add_to_book`` is true (default) the provisional concept is added
    to ``book``.  When false, ``book`` is treated as read-only: the concept
    is only returned in the proposal summaries (which include a
    JSON-serializable ``definition`` that can be passed to
    ``Concept(**definition)`` after review).  ``existing_proposals`` lets
    non-committing callers deduplicate against proposals made earlier in the
    same decision.

    Safety & anti-explosion invariants:
    - Never self-promotes: every proposed concept stays ``provisional`` until
      a human reviews and promotes it.
    - Never composes composed concepts, retired concepts, self-pairs, or
      parent/child lineage pairs.
    - Deduplicates by canonical ``(bases, role_map)`` and never overwrites an
      existing concept in ``book`` (chooses ``::2``, ``::3``, ... on name
      collision).
    - Bounded by ``max_compositions`` and ``max_slots``.

    Returns a list of summary dicts for newly proposed concepts.
    """
    if book is None or not matches or max_compositions <= 0:
        return []
    concepts_dict = getattr(book, "concepts", {}) or {}
    if not concepts_dict:
        return []

    used_names: set[str] = set(concepts_dict.keys())
    # Build deduplication set of existing AND compositions in the book.
    existing_sigs: set[Any] = set()
    for existing in concepts_dict.values():
        comp = getattr(existing, "composition", None)
        if not isinstance(comp, dict):
            continue
        if str(comp.get("operator", "AND")).upper() != "AND":
            continue
        bases = [str(b) for b in (comp.get("bases") or [])]
        params = comp.get("parameters") or {}
        rmap = params.get("role_map") if isinstance(params, dict) else {}
        if isinstance(rmap, dict) and bases:
            existing_sigs.add(_composition_signature(bases, rmap))

    # Deduplicate against earlier non-committing proposals (e.g. other
    # candidates/steps in the same decision).
    for proposal in existing_proposals or []:
        if not isinstance(proposal, dict):
            continue
        proposal_name = proposal.get("name")
        if isinstance(proposal_name, str) and proposal_name:
            used_names.add(proposal_name)
        proposal_bases = [str(b) for b in (proposal.get("bases") or [])]
        proposal_rmap = proposal.get("role_map")
        if proposal_bases and isinstance(proposal_rmap, dict):
            existing_sigs.add(
                _composition_signature(proposal_bases, proposal_rmap)
            )

    # Filter to valid atomic/deduced match entries with non-empty object bindings.
    eligible: list[tuple[str, Concept, dict[str, str]]] = []
    for rec in matches:
        cname = str(rec.get("concept", ""))
        objs = rec.get("objects")
        if not cname or not isinstance(objs, dict) or not objs:
            continue
        concept = concepts_dict.get(cname)
        if concept is None:
            continue
        if getattr(concept, "status", "provisional") == "retired":
            continue
        if getattr(concept, "composition", None):
            continue
        eligible.append((cname, concept, {str(k): str(v) for k, v in objs.items()}))

    proposed: list[dict[str, Any]] = []
    for i in range(len(eligible)):
        if len(proposed) >= max_compositions:
            break
        name_i, concept_i, objs_i = eligible[i]
        for j in range(i + 1, len(eligible)):
            if len(proposed) >= max_compositions:
                break
            name_j, concept_j, objs_j = eligible[j]
            if name_i == name_j:
                continue
            if _is_lineage_pair(concept_i, concept_j):
                continue

            # Canonical ordering so (A, B) and (B, A) produce the same key.
            if name_i < name_j:
                name_a, concept_a, objs_a = name_i, concept_i, objs_i
                name_b, concept_b, objs_b = name_j, concept_j, objs_j
            else:
                name_a, concept_a, objs_a = name_j, concept_j, objs_j
                name_b, concept_b, objs_b = name_i, concept_i, objs_i

            shared_ids = set(objs_a.values()) & set(objs_b.values())
            if not shared_ids:
                continue

            # Unify object IDs into deterministic global roles (obj_1, obj_2, ...).
            id_to_global: dict[str, str] = {}
            global_to_id: dict[str, str] = {}

            def _assign(oid: str) -> str:
                if oid not in id_to_global:
                    grole = f"obj_{len(id_to_global) + 1}"
                    id_to_global[oid] = grole
                    global_to_id[grole] = oid
                return id_to_global[oid]

            map_a: dict[str, str] = {}
            for base_role in sorted(objs_a):
                map_a[base_role] = _assign(objs_a[base_role])
            map_b: dict[str, str] = {}
            for base_role in sorted(objs_b):
                map_b[base_role] = _assign(objs_b[base_role])

            if len(id_to_global) > max_slots:
                continue

            role_map = {name_a: map_a, name_b: map_b}
            bases = [name_a, name_b]
            sig = _composition_signature(bases, role_map)
            if sig in existing_sigs:
                continue

            shared_roles = sorted(id_to_global[oid] for oid in shared_ids)
            base_name = (
                f"{_strip_layer_suffix(name_a)}_AND_{_strip_layer_suffix(name_b)}"
            )
            candidate_name = base_name
            suffix = 2
            while candidate_name in used_names:
                candidate_name = f"{base_name}::{suffix}"
                suffix += 1

            subtypes = sorted(
                set(concept_a.subtypes or []) | set(concept_b.subtypes or [])
            )
            generalized_from = list(
                dict.fromkeys(
                    list(concept_a.generalized_from or [])
                    + list(concept_b.generalized_from or [])
                )
            )
            composed = Concept(
                name=candidate_name,
                version=1,
                status="provisional",
                source="composed",
                class_type="object",
                supertype=concept_a.supertype or concept_b.supertype,
                subtypes=subtypes,
                object_slots=len(id_to_global),
                temporal_horizon=max(
                    int(getattr(concept_a, "temporal_horizon", 1) or 1),
                    int(getattr(concept_b, "temporal_horizon", 1) or 1),
                ),
                generalized_from=generalized_from,
                proposed_by="auto_composition",
                layer_index=0,
                parent_concept=None,
                concept_chain=[name_a, name_b, candidate_name],
                layer="composed",
                human_rule=None,
                recognizer_spec=None,
                composition={
                    "operator": "AND",
                    "bases": bases,
                    "parameters": {
                        "shared_object": shared_roles[0],
                        "shared_objects": shared_roles,
                        "role_map": role_map,
                    },
                },
                allowed_actions=[],
                min_confidence=min(
                    float(getattr(concept_a, "min_confidence", 0.5) or 0.5),
                    float(getattr(concept_b, "min_confidence", 0.5) or 0.5),
                ),
                distance_threshold=0.3,
                created_at=time.time(),
                updated_at=time.time(),
            )
            if add_to_book:
                book.add(composed)
            used_names.add(candidate_name)
            existing_sigs.add(sig)
            proposed.append(
                {
                    "name": candidate_name,
                    "concept": candidate_name,
                    "bases": bases,
                    "role_map": role_map,
                    "shared_objects": shared_roles,
                    "objects": global_to_id,
                    "status": "provisional",
                    "definition": asdict(composed),
                }
            )

    return proposed
