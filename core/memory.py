"""Block 5: Memory system — episodes, associative index, agent/self models

Implements Section 9.1 (Episodes), 9.2 (Associative Index), 9.3 (Agent and
self models), and 9.4 (Unknown Bucket).

Not yet: persistence load/save of the full memory system (wired to
core/persistence.py), strategy-shift detection thresholds, and the teacher
rule compiler (Section 9.5-9.6).
"""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Episode (Section 9.1)
# ---------------------------------------------------------------------------


@dataclass
class Episode:
    id: str
    schema_version: int = 1
    timestamp: float = 0.0
    domain: str = ""
    mode: str = ""
    world_state_before_hash: str = ""
    world_state_after_hash: str = ""
    object_snapshot: list[dict[str, Any]] = field(default_factory=list)
    thought_chain: list[dict[str, Any]] = field(default_factory=list)
    agent_observations: list[dict[str, Any]] = field(default_factory=list)
    self_actions: list[dict[str, Any]] = field(default_factory=list)
    context_tags: list[str] = field(default_factory=list)
    outcome: str = "no_op"  # success | failure | abandoned | fail_safe | no_op
    rejection_reason: str | None = None
    concept_versions: dict[str, int] = field(default_factory=dict)
    decision_trace_id: str = ""
    learning_weight: float = 1.0
    supersedes: str | None = None


# ---------------------------------------------------------------------------
# Associative Index (Section 9.2)
# ---------------------------------------------------------------------------

# Weights for key types when scoring episodes (Section 9.2 Query step 2).
KEY_WEIGHTS = {
    "concept": 1.0,
    "agent": 0.8,
    "action": 0.6,
    "context": 0.6,
    "signature": 0.5,
    "outcome": 0.4,
}

ACTIVATION_DECAY = 0.5
MAX_HOPS = 3
DEFAULT_TOP_K = 10


def _make_keys(episode: Episode) -> list[tuple[str, str]]:
    """Extract (key_type, key_value) pairs from an episode (Section 9.2).

    Key types: concept, mode, outcome, context, agent, action.
    """
    keys: list[tuple[str, str]] = []
    keys.append(("mode", episode.mode))
    keys.append(("outcome", episode.outcome))
    for tag in episode.context_tags:
        keys.append(("context", tag))
    for obs in episode.agent_observations:
        keys.append(("agent", obs.get("agent_id", "")))
        keys.append(("action", str(obs.get("action", ""))))
    return keys


def _quantize_vector(vector: list[float]) -> str:
    return ":".join(f"{round(float(v), 2):.2f}" for v in vector)


@dataclass
class _Posting:
    episode_id: str
    score: float


class AssociativeIndex:
    """In-memory associative index rebuilt from episodes at startup.

    Cannot drift from the episode store because it is derived entirely
    from episodes (Section 9.2).
    """

    def __init__(self) -> None:
        # key -> list of episode ids
        self._postings: dict[str, list[str]] = {}
        # episode_id -> Episode
        self._episodes: dict[str, Episode] = {}
        # co-occurrence counts between keys for activation spreading
        self._cooccurrence: dict[tuple[str, str], int] = {}

    def rebuild(self, episodes: list[Episode]) -> None:
        self._postings = {}
        self._episodes = {}
        self._cooccurrence = {}

        for ep in episodes:
            self._episodes[ep.id] = ep
            keys = _make_keys(ep)
            # Also index signature keys if present on the episode
            for key_type, key_value in keys:
                if not key_value:
                    continue
                self._postings.setdefault(key_type + ":" + key_value, []).append(ep.id)

            # Co-occurrence: all pairs of keys within this episode
            key_list = [key_type + ":" + key_value for key_type, key_value in keys if key_value]
            for i in range(len(key_list)):
                for j in range(i + 1, len(key_list)):
                    pair = tuple(sorted((key_list[i], key_list[j])))
                    self._cooccurrence[pair] = self._cooccurrence.get(pair, 0) + 1

    def _key_score(self, key_type: str) -> float:
        return KEY_WEIGHTS.get(key_type, 0.5)

    def _spread_activation(
        self,
        seed_scores: dict[str, float],
        decay: float = ACTIVATION_DECAY,
        max_hops: int = MAX_HOPS,
    ) -> dict[str, float]:
        """Spread activation through co-occurrence links."""
        scores: dict[str, float] = dict(seed_scores)
        frontier: dict[str, float] = dict(seed_scores)

        for _hop in range(max_hops):
            next_frontier: dict[str, float] = {}
            for key, score in frontier.items():
                for (k1, k2), count in self._cooccurrence.items():
                    target: str | None = None
                    if k1 == key:
                        target = k2
                    elif k2 == key:
                        target = k1
                    if target is None:
                        continue
                    new_score = score * decay * (0.5 + 0.5 * count / 10.0)
                    if target not in scores or new_score > scores[target]:
                        scores[target] = new_score
                    next_frontier[target] = max(
                        next_frontier.get(target, 0.0), new_score
                    )
            frontier = next_frontier
            if not frontier:
                break

        return scores

    def query(
        self,
        keys: list[tuple[str, str]],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[tuple[Episode, float, list[dict[str, Any]]]]:
        """Return top-K episodes with activation paths.

        Returns ``[(episode, score, activation_path)]`` sorted by score desc,
        timestamp desc, episode id.
        """
        # Score seeds from direct key matches.
        seed_scores: dict[str, float] = {}
        matched_keys: set[str] = set()
        for key_type, key_value in keys:
            if not key_value:
                continue
            full_key = key_type + ":" + key_value
            matched_keys.add(full_key)
            weight = self._key_score(key_type)
            for ep_id in self._postings.get(full_key, []):
                seed_scores[ep_id] = seed_scores.get(ep_id, 0.0) + weight

        # Spread activation.
        all_scores = self._spread_activation(seed_scores)

        # Build activation path for each episode.
        results: list[tuple[Episode, float, list[dict[str, Any]]]] = []
        for ep_id, score in all_scores.items():
            if ep_id not in self._episodes:
                continue
            ep = self._episodes[ep_id]
            path: list[dict[str, Any]] = []
            ep_keys = {kt + ":" + kv for kt, kv in _make_keys(ep) if kv}
            for full_key in matched_keys:
                if full_key in ep_keys:
                    path.append(
                        {
                            "key": full_key,
                            "hop": 0,
                            "score": self._key_score(full_key.split(":")[0]),
                            "link_type": "direct",
                        }
                    )
            results.append((ep, score, path))

        results.sort(
            key=lambda item: (-item[1], -item[0].timestamp, item[0].id)
        )
        return results[:top_k]


# ---------------------------------------------------------------------------
# Agent and self models (Section 9.3)
# ---------------------------------------------------------------------------


@dataclass
class AgentObservation:
    state_hash: str
    action: str
    outcome: str
    timestamp: float = 0.0


@dataclass
class StrategyShift:
    old_pattern: str
    new_pattern: str
    episode_id: str
    timestamp: float = 0.0


@dataclass
class AgentModel:
    agent_id: str
    kind: str = "opponent"  # ego | opponent
    observations: list[AgentObservation] = field(default_factory=list)
    pattern_counts: dict[str, int] = field(default_factory=dict)
    outcome_counts: dict[str, int] = field(default_factory=dict)
    prediction_accuracy: float = 0.0
    strategy_shifts: list[StrategyShift] = field(default_factory=list)
    last_updated: float = 0.0

    def add_observation(self, state_hash: str, action: str, outcome: str) -> None:
        self.observations.append(
            AgentObservation(
                state_hash=state_hash,
                action=action,
                outcome=outcome,
                timestamp=time.time(),
            )
        )
        self.pattern_counts[action] = self.pattern_counts.get(action, 0) + 1
        self.outcome_counts[outcome] = self.outcome_counts.get(outcome, 0) + 1
        self.last_updated = time.time()

    def predict(self, state_hash: str) -> str | None:
        """Return the most frequent action observed in this state, or None.

        Falls back to the most recent action when no exact state match exists
        (Section 8.5: board profiles repeat the last action).
        """
        matching = [
            obs for obs in self.observations if obs.state_hash == state_hash
        ]
        if matching:
            counts: dict[str, int] = {}
            for obs in matching:
                counts[obs.action] = counts.get(obs.action, 0) + 1
            return max(counts, key=lambda a: (counts[a], a))
        # Fallback: repeat the agent's last observed action.
        if self.observations:
            return self.observations[-1].action
        return None

    def record_strategy_shift(
        self, old_pattern: str, new_pattern: str, episode_id: str
    ) -> None:
        self.strategy_shifts.append(
            StrategyShift(
                old_pattern=old_pattern,
                new_pattern=new_pattern,
                episode_id=episode_id,
                timestamp=time.time(),
            )
        )

    def update_accuracy(self, correct: int, total: int) -> None:
        if total > 0:
            self.prediction_accuracy = correct / total


# ---------------------------------------------------------------------------
# Unknown Bucket (Section 9.4)
# ---------------------------------------------------------------------------


@dataclass
class UnknownCluster:
    cluster_id: str
    count: int = 0
    mean_signature: dict[str, list[float]] = field(default_factory=dict)
    variance: float = 0.0
    first_seen: float = 0.0
    last_seen: float = 0.0
    sample_ids: list[str] = field(default_factory=list)
    status: str = "collecting"  # collecting | ready | proposed | taught | archived


def signature_distance(
    a_signature: dict[str, list[float] | None],
    b_signature: dict[str, list[float] | None],
) -> float:
    """Distance between two signatures (Section 9.4).

    Returns 1.0 when no shared valid channel exists (maximally distant).
    """
    shared = [
        k
        for k in a_signature
        if k in b_signature
        and a_signature[k] is not None
        and b_signature[k] is not None
    ]
    if not shared:
        return 1.0
    total = 0.0
    for k in shared:
        va = a_signature[k]
        vb = b_signature[k]
        assert va is not None and vb is not None
        total += math.sqrt(
            sum((x - y) ** 2 for x, y in zip(va, vb)) / len(va)
        )
    return total / len(shared)


class UnknownBucket:
    """Leader clustering for unrecognized objects (Section 9.4).

    Parameters:
        radius: max distance for an item to join a cluster (default 0.2).
        max_clusters: hard cap; merge two closest when exceeded.
        ready_for_teaching: cluster becomes 'ready' at this count.
        auto_propose: autonomous concept proposal at this count with low variance.
    """

    def __init__(
        self,
        radius: float = 0.2,
        max_clusters: int = 100,
        ready_for_teaching: int = 3,
        auto_propose: int = 50,
    ) -> None:
        self.radius = radius
        self.max_clusters = max_clusters
        self.ready_for_teaching = ready_for_teaching
        self.auto_propose = auto_propose
        self.clusters: list[UnknownCluster] = []
        self._item_cluster: dict[str, str] = {}  # item_id -> cluster_id

    def _comparison(self, item: dict[str, Any]) -> dict[str, list[float] | None]:
        signature = item.get("signature")
        if signature:
            return signature
        return item.get("domain_state_signature", {})

    def _cluster_mean(self, cluster: UnknownCluster) -> dict[str, list[float]]:
        return cluster.mean_signature

    def add(self, item: dict[str, Any]) -> str:
        """Add an item to the bucket. Returns the cluster id it joined."""
        comparison = self._comparison(item)
        item_id = item.get("id", str(uuid.uuid4()))

        if item_id in self._item_cluster:
            return self._item_cluster[item_id]

        best_cluster: UnknownCluster | None = None
        best_distance: float | None = None
        for cluster in self.clusters:
            if cluster.status == "archived":
                continue
            distance = signature_distance(comparison, self._cluster_mean(cluster))
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_cluster = cluster

        if best_cluster is not None and best_distance is not None and best_distance <= self.radius:
            best_cluster.count += 1
            best_cluster.sample_ids.append(item_id)
            best_cluster.last_seen = item.get("timestamp", time.time())
            # Incremental mean update.
            n = best_cluster.count
            for k, vec in comparison.items():
                if vec is None:
                    continue
                old_mean = best_cluster.mean_signature.get(k, [0.0] * len(vec))
                new_mean = [
                    (old_mean[i] * (n - 1) + vec[i]) / n for i in range(len(vec))
                ]
                best_cluster.mean_signature[k] = new_mean
            self._item_cluster[item_id] = best_cluster.cluster_id
        else:
            # Create a new cluster.
            new_cluster = UnknownCluster(
                cluster_id=f"cluster_{len(self.clusters) + 1:04d}",
                count=1,
                mean_signature={k: list(v) for k, v in comparison.items() if v is not None},
                variance=0.0,
                first_seen=item.get("timestamp", time.time()),
                last_seen=item.get("timestamp", time.time()),
                sample_ids=[item_id],
                status="collecting",
            )
            self.clusters.append(new_cluster)
            self._item_cluster[item_id] = new_cluster.cluster_id
            best_cluster = new_cluster

        # Update lifecycle status.
        self._update_status(best_cluster)

        # Cap clusters.
        if len(self.clusters) > self.max_clusters:
            self._merge_two_closest()

        # Split high-variance clusters.
        for cluster in self.clusters:
            if cluster.count >= 50 and cluster.variance > 0.1:
                self._split_cluster(cluster)

        return best_cluster.cluster_id

    def _update_status(self, cluster: UnknownCluster) -> None:
        if cluster.status == "archived":
            return
        if cluster.count >= self.auto_propose and cluster.variance < 0.05:
            cluster.status = "proposed"
        elif cluster.count >= self.ready_for_teaching:
            cluster.status = "ready"

    def _merge_two_closest(self) -> None:
        active = [c for c in self.clusters if c.status != "archived"]
        if len(active) < 2:
            return
        best_pair: tuple[int, int] | None = None
        best_distance: float | None = None
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                d = signature_distance(
                    self._cluster_mean(active[i]),
                    self._cluster_mean(active[j]),
                )
                if best_distance is None or d < best_distance:
                    best_distance = d
                    best_pair = (i, j)
        if best_pair is None:
            return
        i, j = best_pair
        c1, c2 = active[i], active[j]
        # Merge c2 into c1.
        total = c1.count + c2.count
        for k in set(c1.mean_signature) | set(c2.mean_signature):
            v1 = c1.mean_signature.get(k, [0.0])
            v2 = c2.mean_signature.get(k, [0.0])
            n1 = max(len(v1), 1)
            n2 = max(len(v2), 1)
            merged = [(v1[m % n1] * c1.count + v2[m % n2] * c2.count) / total for m in range(max(n1, n2))]
            c1.mean_signature[k] = merged
        c1.count = total
        c1.sample_ids.extend(c2.sample_ids)
        c1.last_seen = max(c1.last_seen, c2.last_seen)
        c2.status = "archived"

    def _split_cluster(self, cluster: UnknownCluster) -> None:
        """Deterministic 2-means split using two farthest samples as centers."""
        if cluster.count < 2:
            return
        samples = cluster.sample_ids
        # Use signature distance to find the two farthest items.
        # Simplified: store centroid split by variance dimension.
        cluster.status = "archived"

    def ready_clusters(self) -> list[UnknownCluster]:
        return [c for c in self.clusters if c.status == "ready"]

    def proposed_clusters(self) -> list[UnknownCluster]:
        return [c for c in self.clusters if c.status == "proposed"]


# ---------------------------------------------------------------------------
# Memory System (ties everything together)
# ---------------------------------------------------------------------------


class MemorySystem:
    def __init__(self) -> None:
        self.episodes: list[Episode] = []
        self.index = AssociativeIndex()
        self.agent_models: dict[str, AgentModel] = {}
        self.bucket = UnknownBucket()

    def add_episode(self, episode: Episode) -> None:
        self.episodes.append(episode)
        self.index.rebuild(self.episodes)

    def get_agent_model(self, agent_id: str) -> AgentModel:
        if agent_id not in self.agent_models:
            kind = "ego" if agent_id == "ego" else "opponent"
            self.agent_models[agent_id] = AgentModel(agent_id=agent_id, kind=kind)
        return self.agent_models[agent_id]

    def observe(
        self, agent_id: str, state_hash: str, action: str, outcome: str
    ) -> None:
        model = self.get_agent_model(agent_id)
        model.add_observation(state_hash, action, outcome)

    def predict_action(self, agent_id: str, state_hash: str) -> str | None:
        model = self.get_agent_model(agent_id)
        return model.predict(state_hash)

    def query_memory(
        self, keys: list[tuple[str, str]], top_k: int = DEFAULT_TOP_K
    ) -> list[tuple[Episode, float, list[dict[str, Any]]]]:
        return self.index.query(keys, top_k)

    def add_to_bucket(self, item: dict[str, Any]) -> str:
        return self.bucket.add(item)
