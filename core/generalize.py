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
import time
from dataclasses import dataclass
from typing import Any

from core.book import Concept
from core.object import Object

# Reserved variable prefix for generalised object slots.
OBJ_VAR_PREFIX = "obj_"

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
    neg_alignments = align_instances(negatives) if negatives else []

    # Determine the maximum number of object slots across positives.
    max_slots = max(len(inst.objects) for inst in positives)

    # Build aligned role descriptors: role_name -> list of descriptors across positives.
    role_descriptors: dict[str, list[dict[str, Any]]] = {}
    for inst, mapping in zip(positives, alignments):
        for local_oid, role in mapping.items():
            desc = inst.objects[local_oid]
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
    rule_lines.append(f"  and {', '.join(role_vars)} share supertype {shared_supertype!r}")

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

    # Add spatiotemporal relations from LGG.
    all_rel_names: set[str] = set()
    for role in role_vars:
        lgg = role_lgg.get(role, {})
        rels = lgg.get("relations") or {}
        all_rel_names.update(rels.keys())

    steps = positives[0].steps
    for rel_name in sorted(all_rel_names):
        roles_with_rel = []
        for role in role_vars:
            lgg = role_lgg.get(role, {})
            rels = lgg.get("relations") or {}
            if rel_name in rels and rels[rel_name]:
                roles_with_rel.append((role, rels[rel_name]))

        for role, targets in roles_with_rel:
            # Map target object IDs to their aligned roles.
            mapped = []
            for t in targets:
                mapped.append(_resolve_target_to_role(t, role, positives, alignments))
            target_str = ", ".join(mapped)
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
        role_vars, role_lgg, shared_supertype, steps, negatives, neg_role_descriptors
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


def _resolve_target_to_role(
    target_id: str,
    source_role: str,
    positives: list[InstanceDescriptor],
    alignments: list[dict[str, str]],
) -> str:
    """Map a target object ID to its aligned role name across instances."""
    # Find which instance contains this target_id and what role it maps to.
    for inst, mapping in zip(positives, alignments):
        if target_id in mapping:
            return mapping[target_id]
    return repr(target_id)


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

    for neg_role, neg_descs in neg_role_descriptors.items():
        for neg_desc in neg_descs:
            pos_mat = (role_lgg.get(neg_role, {}) or {}).get("material") or {}
            neg_mat = neg_desc.get("material") or {}
            for key, val in neg_mat.items():
                if key not in pos_mat:
                    constraints.append(
                        f"{neg_role}.material.{key} != {val!r}"
                    )

            pos_aff = set((role_lgg.get(neg_role, {}) or {}).get("affordances") or [])
            neg_aff = set(neg_desc.get("affordances") or [])
            extra_aff = neg_aff - pos_aff
            for aff in sorted(extra_aff):
                constraints.append(f"{neg_role}.affordances != {aff!r}")

    return constraints


def _compile_rule_ast(
    role_vars: list[str],
    role_lgg: dict[str, dict[str, Any]],
    shared_supertype: str,
    steps: list[int] | None,
    negatives: list[InstanceDescriptor] | None,
    neg_role_descriptors: dict[str, list[dict[str, Any]]],
) -> dict[str, Any] | None:
    """Compile the generalised rule into an executable RuleAST dict.

    The AST uses predicate ops that the teacher's _evaluate_predicate can
    handle, with role variable names resolved at match time.
    """
    when_predicates: list[dict[str, Any]] = []

    # Supertype constraint for each role.
    for role in role_vars:
        when_predicates.append({
            "op": "has_property",
            "args": [f"{role}.supertype", shared_supertype],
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

    # Relation constraints.
    for role in role_vars:
        lgg = role_lgg.get(role, {})
        rels = lgg.get("relations") or {}
        for rel_name, targets in rels.items():
            if not targets:
                continue
            when_predicates.append({
                "op": "relation",
                "args": [role, rel_name, targets[0]],
            })

    # must_not predicates from negative refinement.
    must_not_predicates: list[dict[str, Any]] = []
    if negatives:
        for neg_role, neg_descs in neg_role_descriptors.items():
            for neg_desc in neg_descs:
                neg_mat = neg_desc.get("material") or {}
                pos_mat = (role_lgg.get(neg_role, {}) or {}).get("material") or {}
                for key, val in neg_mat.items():
                    if key not in pos_mat:
                        must_not_predicates.append({
                            "op": "has_property",
                            "args": [f"{neg_role}.material.{key}", val],
                        })

    if not when_predicates and not must_not_predicates:
        return None

    return {
        "op": "rule",
        "concept_name": "generalised",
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
                if obj_b is not None:
                    return obj_b.id in target_ids
                return len(target_ids) > 0
            return False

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


def evaluate_concept_chain(
    concept: Concept,
    bound_objects: dict[str, Object],
    book: Any,
    max_layers: int = 3,
    current_layer: int = 0,
) -> tuple[bool, list[str]]:
    """Recursively evaluate a concept by walking its parent chain and
    composition, up to ``max_layers`` deep.

    Returns ``(matched, chain_trace)`` where ``chain_trace`` lists the concept
    names visited in order.  If a concept has no rule (no ``human_rule`` and
    no ``recognizer_spec``) and is not the root concept being evaluated, it is
    treated as "no rule — not acted upon" and does not contribute to a match.

    Parameters
    ----------
    concept : Concept
        The concept to evaluate.
    bound_objects : dict[str, Object]
        Role name -> Object mapping for the current candidate match.
    book : Any
        The ObjectBook (used to look up parent concepts by name).
    max_layers : int
        Maximum chain depth (default 3).
    current_layer : int
        Current recursion depth (internal).

    Returns
    -------
    tuple[bool, list[str]]
        ``(matched, chain_trace)``.
    """
    if current_layer >= max_layers:
        return False, []

    chain_trace: list[str] = [concept.name]

    # --- Evaluate this concept's own rule -----------------------------------
    own_match = False
    if concept.recognizer_spec:
        own_match = match_concept_against_objects(
            concept.recognizer_spec, bound_objects, book=book
        )
    elif concept.human_rule:
        # Parse the human_rule text into a RuleAST and evaluate it.
        try:
            from core.teacher import parse_rule, match_rule_against_object

            ast = parse_rule(concept.human_rule)
            # Evaluate against the primary bound object (first role).
            if bound_objects:
                primary = next(iter(bound_objects.values()))
                own_match = bool(
                    match_rule_against_object(ast, primary, book=book)
                )
            else:
                own_match = False
        except Exception:
            own_match = False
    # If no rule at all: not acted upon (logged elsewhere by caller).
    if not concept.recognizer_spec and not concept.human_rule:
        own_match = False

    # --- Recurse into parent concept ----------------------------------------
    parent_match = False
    if concept.parent_concept and book is not None:
        parent = book.concepts.get(concept.parent_concept)
        if parent is not None:
            parent_match, parent_trace = evaluate_concept_chain(
                parent, bound_objects, book, max_layers, current_layer + 1
            )
            chain_trace.extend(parent_trace)

    # --- Recurse into composition bases -------------------------------------
    composition_match = False
    if concept.composition and book is not None:
        bases = concept.composition.get("bases", [])
        operator = str(concept.composition.get("operator", "AND")).upper()
        base_matches: list[bool] = []
        for base_name in bases:
            base_concept = book.concepts.get(base_name)
            if base_concept is not None:
                bm, bt = evaluate_concept_chain(
                    base_concept, bound_objects, book, max_layers, current_layer + 1
                )
                base_matches.append(bm)
                chain_trace.extend(bt)
        if operator == "OR":
            composition_match = any(base_matches)
        else:  # AND
            composition_match = all(base_matches) if base_matches else False

    # --- Combine ------------------------------------------------------------
    # A concept matches if its own rule matches AND (no parent/composition
    # requirements, or they also match).  If this concept has no rule of its
    # own but has parents/composition, it inherits their match.
    if concept.recognizer_spec or concept.human_rule:
        matched = own_match
        if parent_match is not None and concept.parent_concept:
            matched = matched and parent_match
        if composition_match is not None and concept.composition:
            matched = matched and composition_match
    else:
        # No own rule — inherit from parents/composition only.
        matched = parent_match or composition_match

    return matched, chain_trace


def log_unruled_concept(
    memory: Any,
    concept: Concept,
    domain: str,
    decision_trace_id: str | None = None,
    objects_involved: list[str] | None = None,
    reason: str = "concept has no executable rule",
) -> None:
    """Log a concept that has no executable rule as a discrepancy.

    The concept is NOT acted upon — it is only recorded so a human can review
    it later and either write a rule or retire it.

    Parameters
    ----------
    memory : Any
        The MemorySystem (for ``log_discrepancy``).
    concept : Concept
        The concept with no rule.
    domain : str
        Domain name.
    decision_trace_id : str | None
        The trace ID for provenance.
    objects_involved : list[str] | None
        Object IDs involved in the interaction that triggered this concept.
    reason : str
        Human-readable reason for logging.
    """
    if memory is None:
        return
    try:
        memory.log_discrepancy(
            domain=domain,
            kind="unknown_object",
            severity="info",
            episode_id=None,
            decision_trace_id=decision_trace_id,
            expected={
                "status": "has_rule",
                "concept": concept.name,
                "layer_index": concept.layer_index,
            },
            actual={
                "status": "no_rule",
                "concept": concept.name,
                "layer_index": concept.layer_index,
                "parent_concept": concept.parent_concept,
                "concept_chain": concept.concept_chain,
                "reason": reason,
            },
            context={
                "concept_name": concept.name,
                "concept_layer": concept.layer_index,
                "objects_involved": objects_involved or [],
                "has_human_rule": concept.human_rule is not None,
                "has_recognizer_spec": concept.recognizer_spec is not None,
                "has_composition": concept.composition is not None,
            },
        )
    except Exception:
        pass


def induce_from_interaction(
    objects: dict[str, Object],
    label: str,
    book: Any,
    steps: list[int] | None = None,
    max_layers: int = 3,
    memory: Any = None,
    domain: str = "engine",
    decision_trace_id: str | None = None,
    min_confidence: float = 0.5,
) -> dict[str, Any]:
    """Induce a concept from an interacting set of objects during runtime.

    This is the engine-triggered induction path: when ANYA sees two or more
    agents interacting in a novel way during projection, it generalises the
    pattern and stores it as a provisional concept.

    If the induced concept has no executable rule (no ``human_rule`` and no
    ``recognizer_spec``), it is logged as a discrepancy but NOT acted upon
    (not added as an active constraint).

    Parameters
    ----------
    objects : dict[str, Object]
        The interacting objects (N >= 2).
    label : str
        The concept label (e.g. "COLLISION").
    book : Any
        The ObjectBook.
    steps : list[int] | None
        Temporal steps observed.
    max_layers : int
        Maximum induction layer depth.
    memory : Any | None
        MemorySystem for logging.
    domain : str
        Domain name.
    decision_trace_id : str | None
        Trace ID for provenance.
    min_confidence : float
        Confidence threshold.

    Returns
    -------
    dict[str, Any]
        {"concept": Concept, "induced": bool, "logged_unruled": bool}
    """
    from core.generalize import generalise_from_multiple, extract_instance_descriptor

    inst = extract_instance_descriptor("inst_runtime", objects, steps, label)
    concept = generalise_from_multiple(
        positives=[inst],
        negatives=None,
        label=label,
        min_confidence=min_confidence,
    )

    # Cap the layer index.
    concept.layer_index = min(int(concept.layer_index), max_layers)
    concept.proposed_by = "induction"
    concept.layer = "deduced"

    # Check if the concept has any executable rule.
    has_rule = bool(concept.human_rule or concept.recognizer_spec)

    # Add to book as provisional (not active — human must review).
    if book is not None:
        book.add(concept)

    logged_unruled = False
    if not has_rule:
        # Log but do NOT act upon — concept stays provisional.
        log_unruled_concept(
            memory=memory,
            concept=concept,
            domain=domain,
            decision_trace_id=decision_trace_id,
            objects_involved=list(objects.keys()),
            reason="induced concept has no executable rule — not acted upon",
        )
        logged_unruled = True

    return {
        "concept": concept,
        "induced": True,
        "logged_unruled": logged_unruled,
        "has_rule": has_rule,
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
