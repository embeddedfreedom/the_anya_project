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
"""Block 1: signature channels, extraction, distance metrics, and hashes

Implements Section 11:
- fixed-length channel vectors clipped to [0, 1]
- validity masks (missing data is None, never a zero placeholder)
- deterministic weighted-L2 distance and confidence
- pure-Python visual channel extraction from contours and trajectories
- canonical state_hash and action_hash (Section 11.6)

The visual extraction functions accept already-segmented contours and
trajectories. Image preprocessing (grayscale/blur/Canny) belongs to the
visual reader profile and is not part of this domain-neutral module.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, Sequence

from core.profile import DomainProfile, canonicalize_value

VISUAL_SHAPE_LENGTH = 41
VISUAL_MOVEMENT_LENGTH = 52
VISUAL_ACCELERATION_LENGTH = 20
VISUAL_CHANNELS = {
    "shape": VISUAL_SHAPE_LENGTH,
    "movement": VISUAL_MOVEMENT_LENGTH,
    "acceleration": VISUAL_ACCELERATION_LENGTH,
}

DEFAULT_DISTANCE_THRESHOLD = 0.3
DEFAULT_MIN_CONFIDENCE = 0.5
EPSILON = 1e-12

# Universal hardening bounds.
MAX_CHANNEL_LENGTH = 65536
MAX_SIGNATURE_CHANNELS = 256
MAX_VECTOR_ELEMENTS = 262144


# ---------------------------------------------------------------------------
# Channel validation and matching (Section 11.4 / 11.5)
# ---------------------------------------------------------------------------


def clip01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def normalize_channel(values: Iterable[float], length: int | None = None) -> list[float]:
    """Clip a vector to [0, 1] and optionally enforce its declared length."""
    result = [clip01(float(value)) for value in values]
    # Hardening: cap vector size.
    if len(result) > MAX_VECTOR_ELEMENTS:
        result = result[:MAX_VECTOR_ELEMENTS]
    if length is not None:
        if length > MAX_CHANNEL_LENGTH:
            raise ValueError(
                f"channel length {length} exceeds {MAX_CHANNEL_LENGTH}"
            )
        if len(result) != length:
            raise ValueError(
                f"channel length mismatch: expected {length}, got {len(result)}"
            )
    return result


def channel_is_valid(
    values: Sequence[float] | None, length: int | None = None
) -> bool:
    """Return True when a channel is present, finite, in [0, 1], and correctly sized."""
    if values is None:
        return False
    if length is not None and len(values) != length:
        return False
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(number) or number < 0.0 or number > 1.0:
            return False
    return True


def build_validity_mask(
    signature: dict[str, Sequence[float] | None],
    declared_channels: Sequence[str] | dict[str, Any],
) -> dict[str, bool]:
    """Compute per-channel validity for declared channels."""
    lengths: dict[str, int | None] = {}
    if isinstance(declared_channels, dict):
        for name, channel in declared_channels.items():
            lengths[name] = getattr(channel, "length", None)
    else:
        for name in declared_channels:
            lengths[name] = None
    return {
        name: channel_is_valid(signature.get(name), lengths[name])
        for name in lengths
    }


def channel_distance(
    a: Sequence[float] | None,
    b: Sequence[float] | None,
    weights: Sequence[float] | None = None,
    valid_components: Sequence[bool] | None = None,
) -> float | None:
    """Weighted L2 distance over valid components (Section 11.5).

    Returns None when the vectors are missing, mismatched, or no component is
    valid. Equal weights are used when ``weights`` is omitted.
    """
    if a is None or b is None:
        return None
    if len(a) != len(b):
        return None
    if len(a) == 0:
        return None
    n = len(a)
    # Hardening: cap distance computation length.
    if n > MAX_VECTOR_ELEMENTS:
        n = MAX_VECTOR_ELEMENTS
    if weights is not None and len(weights) != n:
        raise ValueError("weights length must match vectors")
    if valid_components is not None and len(valid_components) != n:
        raise ValueError("valid_components length must match vectors")

    numerator = 0.0
    denominator = 0.0
    for index in range(n):
        if valid_components is not None and not valid_components[index]:
            continue
        weight = 1.0 if weights is None else float(weights[index])
        if weight <= 0.0:
            continue
        diff = float(a[index]) - float(b[index])
        numerator += weight * diff * diff
        denominator += weight
    if denominator <= 0.0:
        return None
    return math.sqrt(numerator / denominator)


def channel_confidence(
    distance: float | None, threshold: float = DEFAULT_DISTANCE_THRESHOLD
) -> float:
    """Convert a channel distance into [0, 1] confidence."""
    if distance is None:
        return 0.0
    if threshold <= 0.0:
        return 1.0 if distance == 0.0 else 0.0
    return 1.0 - min(1.0, distance / threshold)


def channel_confidences(
    signature: dict[str, Sequence[float] | None],
    signature_valid: dict[str, bool],
    templates: dict[str, Sequence[float] | None],
    template_valid: dict[str, bool] | None = None,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    component_weights: dict[str, Sequence[float]] | None = None,
) -> dict[str, float]:
    """Per-channel confidence over channels valid on both sides."""
    template_valid = template_valid or {}
    component_weights = component_weights or {}
    result: dict[str, float] = {}
    for name in sorted(templates):
        if not signature_valid.get(name, False):
            continue
        template = templates.get(name)
        if template is None:
            continue
        if name in template_valid and not template_valid[name]:
            continue
        distance = channel_distance(
            signature.get(name),
            template,
            weights=component_weights.get(name),
        )
        if distance is None:
            continue
        result[name] = channel_confidence(distance, threshold)
    return result


def combined_confidence(
    signature: dict[str, Sequence[float] | None],
    signature_valid: dict[str, bool],
    templates: dict[str, Sequence[float] | None],
    template_valid: dict[str, bool] | None = None,
    signature_weights: dict[str, float] | None = None,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    component_weights: dict[str, Sequence[float]] | None = None,
) -> float:
    """Weighted average of per-channel confidence (Section 11.5).

    Returns 0.0 when no signature channel is valid.
    """
    confidences = channel_confidences(
        signature,
        signature_valid,
        templates,
        template_valid,
        threshold,
        component_weights,
    )
    if not confidences:
        return 0.0
    weights = signature_weights or {}
    weighted_sum = 0.0
    total_weight = 0.0
    for name, confidence in confidences.items():
        weight = float(weights.get(name, 1.0))
        if weight <= 0.0:
            continue
        weighted_sum += weight * confidence
        total_weight += weight
    if total_weight <= 0.0:
        return 0.0
    return weighted_sum / total_weight


# ---------------------------------------------------------------------------
# Geometry helpers for visual extraction
# ---------------------------------------------------------------------------


def _point(value: Sequence[float]) -> tuple[float, float]:
    return float(value[0]), float(value[1])


def _centroid(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    count = len(points)
    return (
        sum(p[0] for p in points) / count,
        sum(p[1] for p in points) / count,
    )


def _shoelace_area(points: Sequence[tuple[float, float]]) -> float:
    """Signed polygon area."""
    area = 0.0
    n = len(points)
    for index in range(n):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % n]
        area += x0 * y1 - x1 * y0
    return 0.5 * area


def _resample_polyline(
    points: Sequence[tuple[float, float]], count: int, closed: bool = False
) -> list[tuple[float, float]] | None:
    """Resample a polyline to ``count`` points equally spaced by arc length."""
    if len(points) < 2:
        return None
    path = list(points)
    if closed:
        path = path + [path[0]]

    cumulative = [0.0]
    for index in range(1, len(path)):
        x0, y0 = path[index - 1]
        x1, y1 = path[index]
        cumulative.append(cumulative[-1] + math.hypot(x1 - x0, y1 - y0))
    total = cumulative[-1]
    if total <= EPSILON:
        return None

    result: list[tuple[float, float]] = []
    if closed:
        step = total / count
        targets = [index * step for index in range(count)]
    else:
        step = total / (count - 1)
        targets = [index * step for index in range(count)]

    edge_index = 0
    for target in targets:
        while (
            edge_index < len(path) - 2
            and cumulative[edge_index + 1] < target
        ):
            edge_index += 1
        segment_start = cumulative[edge_index]
        segment_end = cumulative[edge_index + 1]
        segment_length = segment_end - segment_start
        if segment_length <= EPSILON:
            result.append(path[edge_index])
            continue
        ratio = (target - segment_start) / segment_length
        ratio = min(1.0, max(0.0, ratio))
        x0, y0 = path[edge_index]
        x1, y1 = path[edge_index + 1]
        result.append((x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0)))
    return result


def _convex_hull(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    unique = sorted(set((round(x, 12), round(y, 12)) for x, y in points))
    if len(unique) <= 1:
        return unique

    def cross(
        o: tuple[float, float],
        a: tuple[float, float],
        b: tuple[float, float],
    ) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


# ---------------------------------------------------------------------------
# Visual shape channel (Section 11.1, 41 values)
# ---------------------------------------------------------------------------


def _polygon_moments(
    points: Sequence[tuple[float, float]],
) -> dict[tuple[int, int], float] | None:
    """Raw polygon moments m_pq for p + q <= 3 using exact edge quadrature.

    Uses 3-point Gauss-Legendre quadrature, which is exact for the polynomial
    degree (<= 4) appearing in the edge integral. Works for either winding;
    the moments are normalized to positive area.
    """
    if len(points) < 3:
        return None
    signed_area = _shoelace_area(points)
    if abs(signed_area) <= EPSILON:
        return None
    orientation = 1.0 if signed_area > 0.0 else -1.0

    # 3-point Gauss-Legendre on [0, 1]
    nodes = (
        0.5 - 0.5 * math.sqrt(3.0 / 5.0),
        0.5,
        0.5 + 0.5 * math.sqrt(3.0 / 5.0),
    )
    weights = (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0)
    exponents = [
        (p, q) for p in range(4) for q in range(4) if p + q <= 3
    ]
    moments = {key: 0.0 for key in exponents}
    n = len(points)
    for index in range(n):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % n]
        dx = x1 - x0
        dy = y1 - y0
        for p, q in exponents:
            integral = 0.0
            for node, weight in zip(nodes, weights):
                x = x0 + node * dx
                y = y0 + node * dy
                integral += weight * (x ** (p + 1)) * (y**q)
            moments[(p, q)] += (
                orientation * dy / (p + 1) * integral
            )
    return moments


def _hu_moments(points: Sequence[tuple[float, float]]) -> list[float] | None:
    raw = _polygon_moments(points)
    if raw is None:
        return None
    m00 = raw[(0, 0)]
    if abs(m00) <= EPSILON:
        return None
    cx = raw[(1, 0)] / m00
    cy = raw[(0, 1)] / m00
    centered = [(x - cx, y - cy) for x, y in points]
    mu = _polygon_moments(centered)
    if mu is None:
        return None
    area = mu[(0, 0)]
    if abs(area) <= EPSILON:
        return None

    def eta(p: int, q: int) -> float:
        value = mu[(p, q)] / (area ** (1.0 + (p + q) / 2.0))
        return value

    n20, n02, n11 = eta(2, 0), eta(0, 2), eta(1, 1)
    n30, n12 = eta(3, 0), eta(1, 2)
    n21, n03 = eta(2, 1), eta(0, 3)

    h1 = n20 + n02
    h2 = (n20 - n02) ** 2 + 4.0 * n11 * n11
    h3 = (n30 - 3.0 * n12) ** 2 + (3.0 * n21 - n03) ** 2
    h4 = (n30 + n12) ** 2 + (n21 + n03) ** 2
    h5 = (n30 - 3.0 * n12) * (n30 + n12) * (
        (n30 + n12) ** 2 - 3.0 * (n21 + n03) ** 2
    ) + (3.0 * n21 - n03) * (n21 + n03) * (
        3.0 * (n30 + n12) ** 2 - (n21 + n03) ** 2
    )
    h6 = (n20 - n02) * ((n30 + n12) ** 2 - (n21 + n03) ** 2) + (
        4.0 * n11 * (n30 + n12) * (n21 + n03)
    )
    h7 = (3.0 * n21 - n03) * (n30 + n12) * (
        (n30 + n12) ** 2 - 3.0 * (n21 + n03) ** 2
    ) - (n30 - 3.0 * n12) * (n21 + n03) * (
        3.0 * (n30 + n12) ** 2 - (n21 + n03) ** 2
    )

    result: list[float] = []
    for value in (h1, h2, h3, h4, h5, h6, h7):
        transformed = math.copysign(1.0, value) * math.log10(
            1.0 + abs(value)
        )
        clipped = max(-10.0, min(10.0, transformed))
        result.append((clipped + 10.0) / 20.0)
    return result


def extract_shape_signature(
    contour: Sequence[Sequence[float]],
) -> list[float] | None:
    """Extract the 41-value shape channel from a closed 2D contour."""
    raw = [_point(point) for point in contour]
    if len(raw) < 3:
        return None
    resampled = _resample_polyline(raw, 128, closed=True)
    if resampled is None:
        return None
    count = len(resampled)

    # Normalize translation and scale.
    cx, cy = _centroid(resampled)
    centered = [(x - cx, y - cy) for x, y in resampled]
    rms = math.sqrt(
        sum(x * x + y * y for x, y in centered) / count
    )
    if rms <= EPSILON:
        return None
    normalized = [(x / rms, y / rms) for x, y in centered]

    # 1. Fourier descriptor magnitudes (16), normalized by |Z_1|.
    magnitudes: list[float] = []
    for harmonic in range(1, 17):
        real = 0.0
        imag = 0.0
        for index, (x, y) in enumerate(normalized):
            angle = -2.0 * math.pi * harmonic * index / count
            cos_a = math.cos(angle)
            sin_a = math.sin(angle)
            real += x * cos_a - y * sin_a
            imag += x * sin_a + y * cos_a
        magnitudes.append(math.hypot(real, imag))
    scale = max(magnitudes[0], EPSILON)
    fourier = [clip01(value / scale) for value in magnitudes]

    # 2. Hu moments (7).
    hu = _hu_moments(normalized)
    if hu is None:
        return None

    # 3. Curvature histogram (16 bins over [-pi, pi]).
    edge_angles: list[float] = []
    for index in range(count):
        x0, y0 = normalized[index]
        x1, y1 = normalized[(index + 1) % count]
        edge_angles.append(math.atan2(y1 - y0, x1 - x0))
    bins = [0.0] * 16
    for index in range(count):
        heading_in = edge_angles[(index - 1) % count]
        heading_out = edge_angles[index]
        delta = heading_out - heading_in
        while delta <= -math.pi:
            delta += 2.0 * math.pi
        while delta > math.pi:
            delta -= 2.0 * math.pi
        if abs(delta) < 1e-9:
            delta = 0.0
        scaled = (delta + math.pi) / (2.0 * math.pi) * 16.0
        nearest = round(scaled)
        if abs(scaled - nearest) < 1e-9:
            scaled = float(nearest)
        bin_index = int(math.floor(scaled))
        bin_index = max(0, min(15, bin_index))
        bins[bin_index] += 1.0
    curvature = [count_value / count for count_value in bins]

    # 4. Aspect ratio (PCA-aligned bounding box for rotation invariance) and
    #    fill ratio.
    sxx = sum(x * x for x, y in normalized) / count
    syy = sum(y * y for x, y in normalized) / count
    sxy = sum(x * y for x, y in normalized) / count
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    cos_t = math.cos(-theta)
    sin_t = math.sin(-theta)
    aligned = [
        (x * cos_t - y * sin_t, x * sin_t + y * cos_t)
        for x, y in normalized
    ]
    xs = [p[0] for p in aligned]
    ys = [p[1] for p in aligned]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    longest = max(width, height)
    if longest <= EPSILON:
        return None
    aspect = min(width, height) / longest

    contour_area = abs(_shoelace_area(raw))
    hull = _convex_hull(raw)
    hull_area = abs(_shoelace_area(hull)) if len(hull) >= 3 else 0.0
    fill = contour_area / hull_area if hull_area > EPSILON else 0.0

    vector = fourier + hu + curvature + [clip01(aspect), clip01(fill)]
    assert len(vector) == VISUAL_SHAPE_LENGTH
    return [clip01(value) for value in vector]


# ---------------------------------------------------------------------------
# Trajectory helpers for movement and acceleration channels
# ---------------------------------------------------------------------------

_SAVGOL5 = (-3.0 / 35.0, 12.0 / 35.0, 17.0 / 35.0, 12.0 / 35.0, -3.0 / 35.0)


def _parse_trajectory(
    trajectory: Sequence[Sequence[float]],
) -> list[tuple[float, float, float]] | None:
    if trajectory is None or len(trajectory) < 8:
        return None
    samples: list[tuple[float, float, float]] = []
    previous_t: float | None = None
    for entry in trajectory:
        if len(entry) != 3:
            return None
        t, x, y = float(entry[0]), float(entry[1]), float(entry[2])
        if not (math.isfinite(t) and math.isfinite(x) and math.isfinite(y)):
            return None
        if previous_t is not None and t <= previous_t:
            return None
        previous_t = t
        samples.append((t, x, y))
    return samples


def _smooth_trajectory(
    samples: Sequence[tuple[float, float, float]],
) -> list[tuple[float, float, float]]:
    n = len(samples)
    if n < 5:
        return list(samples)
    smoothed: list[tuple[float, float, float]] = []
    for index in range(n):
        indices = [index + offset for offset in range(-2, 3)]
        reflected = []
        for idx in indices:
            if idx < 0:
                idx = -idx
            if idx >= n:
                idx = 2 * (n - 1) - idx
            reflected.append(max(0, min(n - 1, idx)))
        x = sum(
            _SAVGOL5[k] * samples[reflected[k]][1] for k in range(5)
        )
        y = sum(
            _SAVGOL5[k] * samples[reflected[k]][2] for k in range(5)
        )
        smoothed.append((samples[index][0], x, y))
    return smoothed


def _polyline_length(points: Sequence[tuple[float, float]]) -> float:
    total = 0.0
    for index in range(1, len(points)):
        x0, y0 = points[index - 1]
        x1, y1 = points[index]
        total += math.hypot(x1 - x0, y1 - y0)
    return total


def _interpolate_at_time(
    samples: Sequence[tuple[float, float, float]], target: float
) -> tuple[float, float]:
    if target <= samples[0][0]:
        return samples[0][1], samples[0][2]
    if target >= samples[-1][0]:
        return samples[-1][1], samples[-1][2]
    for index in range(len(samples) - 1):
        t0, x0, y0 = samples[index]
        t1, x1, y1 = samples[index + 1]
        if t0 <= target <= t1:
            span = t1 - t0
            if span <= EPSILON:
                return x1, y1
            ratio = (target - t0) / span
            return x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0)
    return samples[-1][1], samples[-1][2]


def _normalize_profile(values: Sequence[float]) -> list[float]:
    longest = max(values) if values else 0.0
    if longest <= EPSILON:
        return [0.0 for _ in values]
    return [clip01(value / longest) for value in values]


# ---------------------------------------------------------------------------
# Visual movement channel (Section 11.2, 52 values)
# ---------------------------------------------------------------------------


def extract_movement_signature(
    trajectory: Sequence[Sequence[float]],
) -> list[float] | None:
    """Extract the 52-value movement channel from a trajectory of (t, x, y)."""
    parsed = _parse_trajectory(trajectory)
    if parsed is None:
        return None
    smoothed = _smooth_trajectory(parsed)
    points = [(x, y) for _t, x, y in smoothed]
    path_length = _polyline_length(points)
    if path_length <= EPSILON:
        # Stationary objects have a valid zero movement signature.
        return [0.0] * VISUAL_MOVEMENT_LENGTH

    resampled = _resample_polyline(points, 16, closed=False)
    if resampled is None:
        return [0.0] * VISUAL_MOVEMENT_LENGTH

    start_x, start_y = resampled[0]
    net_dx = resampled[-1][0] - start_x
    net_dy = resampled[-1][1] - start_y
    net_length = math.hypot(net_dx, net_dy)
    if net_length > EPSILON:
        heading = math.atan2(net_dy, net_dx)
    else:
        normalized_all = 0.0
        heading = 0.0
        for index in range(len(smoothed) - 1):
            dx = smoothed[index + 1][1] - smoothed[index][1]
            dy = smoothed[index + 1][2] - smoothed[index][2]
            if math.hypot(dx, dy) > EPSILON:
                heading = math.atan2(dy, dx)
                normalized_all = 1.0
                break
        if normalized_all == 0.0:
            heading = 0.0
    cos_h = math.cos(-heading)
    sin_h = math.sin(-heading)

    rotated: list[tuple[float, float]] = []
    for x, y in resampled:
        dx = x - start_x
        dy = y - start_y
        rx = (dx * cos_h - dy * sin_h) / path_length
        ry = (dx * sin_h + dy * cos_h) / path_length
        rotated.append((rx, ry))

    trajectory_values: list[float] = []
    for x, y in rotated:
        trajectory_values.extend((clip01(x), clip01(y)))

    # Velocity profile: 8 equal time segments, normalized by max speed.
    t_start = smoothed[0][0]
    t_end = smoothed[-1][0]
    total_time = t_end - t_start
    velocity_profile = [0.0] * 8
    if total_time > EPSILON:
        speeds: list[float] = []
        for index in range(8):
            a = t_start + total_time * index / 8.0
            b = t_start + total_time * (index + 1) / 8.0
            ax, ay = _interpolate_at_time(smoothed, a)
            bx, by = _interpolate_at_time(smoothed, b)
            speed = math.hypot(bx - ax, by - ay) / (b - a)
            speeds.append(speed)
        velocity_profile = _normalize_profile(speeds)

    # Curvature profile: 8 equal arc-length segments.
    edge_headings: list[float] = []
    segment_lengths: list[float] = []
    for index in range(len(rotated) - 1):
        x0, y0 = rotated[index]
        x1, y1 = rotated[index + 1]
        edge_headings.append(math.atan2(y1 - y0, x1 - x0))
        segment_lengths.append(math.hypot(x1 - x0, y1 - y0))
    curvature_sums = [0.0] * 8
    # Total arc length in the normalized trajectory is 1.0.
    segment_arc = sum(segment_lengths)
    if segment_arc <= EPSILON:
        segment_arc = 1.0
    cumulative = 0.0
    for index in range(len(edge_headings) - 1):
        cumulative += segment_lengths[index]
        delta = edge_headings[index + 1] - edge_headings[index]
        while delta <= -math.pi:
            delta += 2.0 * math.pi
        while delta > math.pi:
            delta -= 2.0 * math.pi
        position = cumulative / segment_arc
        bin_index = min(7, max(0, int(position * 8.0)))
        curvature_sums[bin_index] += abs(delta) / (segment_arc / 8.0)
    curvature_profile = _normalize_profile(curvature_sums)

    # Start and end direction cosines relative to the normalized frame (4).
    first_heading = edge_headings[0] if edge_headings else 0.0
    last_heading = edge_headings[-1] if edge_headings else 0.0
    endpoints = [
        clip01(math.cos(first_heading)),
        clip01(math.sin(first_heading)),
        clip01(math.cos(last_heading)),
        clip01(math.sin(last_heading)),
    ]

    vector = (
        trajectory_values
        + velocity_profile
        + curvature_profile
        + endpoints
    )
    assert len(vector) == VISUAL_MOVEMENT_LENGTH
    return [clip01(value) for value in vector]


# ---------------------------------------------------------------------------
# Visual acceleration channel (Section 11.3, 20 values)
# ---------------------------------------------------------------------------


def _binned_means(
    values: Sequence[float], times: Sequence[float], bins: int = 8
) -> list[float]:
    if not values:
        return [0.0] * bins
    t0 = min(times)
    t1 = max(times)
    if t1 - t0 <= EPSILON:
        result = [0.0] * bins
        result[0] = sum(values) / len(values)
        return _normalize_profile(result)
    sums = [0.0] * bins
    counts = [0] * bins
    for value, timestamp in zip(values, times):
        position = (timestamp - t0) / (t1 - t0)
        index = min(bins - 1, max(0, int(position * bins)))
        sums[index] += value
        counts[index] += 1
    means = [
        sums[index] / counts[index] if counts[index] else 0.0
        for index in range(bins)
    ]
    return _normalize_profile(means)


def extract_acceleration_signature(
    trajectory: Sequence[Sequence[float]],
) -> list[float] | None:
    """Extract the 20-value acceleration channel from a trajectory of (t, x, y)."""
    parsed = _parse_trajectory(trajectory)
    if parsed is None:
        return None
    smoothed = _smooth_trajectory(parsed)
    n = len(smoothed)

    velocity_samples: list[tuple[float, float, float]] = []
    for index in range(n - 1):
        t0, x0, y0 = smoothed[index]
        t1, x1, y1 = smoothed[index + 1]
        dt = t1 - t0
        if dt <= EPSILON:
            return None
        vx = (x1 - x0) / dt
        vy = (y1 - y0) / dt
        mid_t = 0.5 * (t0 + t1)
        velocity_samples.append((mid_t, vx, vy))

    accel_samples: list[tuple[float, float, float]] = []
    for index in range(len(velocity_samples) - 1):
        t0, vx0, vy0 = velocity_samples[index]
        t1, vx1, vy1 = velocity_samples[index + 1]
        dt = t1 - t0
        if dt <= EPSILON:
            return None
        ax = (vx1 - vx0) / dt
        ay = (vy1 - vy0) / dt
        accel_samples.append((t1, ax, ay))

    jerk_samples: list[tuple[float, float, float]] = []
    for index in range(len(accel_samples) - 1):
        t0, ax0, ay0 = accel_samples[index]
        t1, ax1, ay1 = accel_samples[index + 1]
        dt = t1 - t0
        if dt <= EPSILON:
            return None
        jx = (ax1 - ax0) / dt
        jy = (ay1 - ay0) / dt
        jerk_samples.append((t1, jx, jy))

    accel_profile = _binned_means(
        [math.hypot(ax, ay) for _t, ax, ay in accel_samples],
        [t for t, _ax, _ay in accel_samples],
    )
    jerk_profile = _binned_means(
        [math.hypot(jx, jy) for _t, jx, jy in jerk_samples],
        [t for t, _jx, _jy in jerk_samples],
    )

    # Acceleration associated with each velocity sample (central difference
    # in the interior, one-sided at the ends).
    eps_v = 1e-9
    eps_a = 1e-9
    counts = [0, 0, 0, 0]  # stationary, constant velocity, constant accel, decel
    for index, (t_i, vx, vy) in enumerate(velocity_samples):
        speed = math.hypot(vx, vy)
        if index == 0 and len(accel_samples) > 0:
            _t_a, ax_i, ay_i = accel_samples[0]
        elif index == len(velocity_samples) - 1 and len(accel_samples) > 0:
            _t_a, ax_i, ay_i = accel_samples[-1]
        elif 0 < index < len(velocity_samples) - 1:
            t0, vx0, vy0 = velocity_samples[index - 1]
            t1, vx1, vy1 = velocity_samples[index + 1]
            dt = t1 - t0
            ax_i = (vx1 - vx0) / dt if dt > EPSILON else 0.0
            ay_i = (vy1 - vy0) / dt if dt > EPSILON else 0.0
        else:
            ax_i, ay_i = 0.0, 0.0
        if speed < eps_v:
            counts[0] += 1
        elif ax_i * vx + ay_i * vy < 0.0:
            counts[3] += 1
        elif math.hypot(ax_i, ay_i) < eps_a:
            counts[1] += 1
        else:
            counts[2] += 1

    total = sum(counts)
    if total == 0:
        fractions = [0.0, 0.0, 0.0, 0.0]
    else:
        fractions = [count / total for count in counts]

    vector = accel_profile + jerk_profile + fractions
    assert len(vector) == VISUAL_ACCELERATION_LENGTH
    return [clip01(value) for value in vector]


def build_visual_signature(
    contour: Sequence[Sequence[float]] | None = None,
    trajectory: Sequence[Sequence[float]] | None = None,
) -> tuple[dict[str, list[float] | None], dict[str, bool]]:
    """Extract available visual channels together with their validity mask."""
    signature: dict[str, list[float] | None] = {
        "shape": None,
        "movement": None,
        "acceleration": None,
    }
    validity: dict[str, bool] = {
        "shape": False,
        "movement": False,
        "acceleration": False,
    }
    if contour is not None:
        shape = extract_shape_signature(contour)
        signature["shape"] = shape
        validity["shape"] = shape is not None
    if trajectory is not None:
        movement = extract_movement_signature(trajectory)
        signature["movement"] = movement
        validity["movement"] = movement is not None
        acceleration = extract_acceleration_signature(trajectory)
        signature["acceleration"] = acceleration
        validity["acceleration"] = acceleration is not None
    return signature, validity


# ---------------------------------------------------------------------------
# Partial contour recognition (placeholder — to be implemented)
#
# Intent: allow recognition of occluded / partially visible objects by
# applying a cosine transform (Fourier-style spectral signature) to the
# visible boundary arc instead of requiring a closed contour. This lets
# Block 1 produce a valid ``shape`` channel even when only part of an
# object's outline is seen.
#
# Status: not implemented. Do not call from production paths yet.
# ---------------------------------------------------------------------------


def extract_partial_contour_signature(
    visible_arc: Sequence[Sequence[float]],
) -> list[float] | None:
    """Shape-compatible signature for a partially visible contour.

    The open boundary arc is closed with its chord and passed through the
    same classical Fourier/Hu/curvature extractor as a full contour.  This
    keeps the output comparable with the 41-value closed-contour shape
    channel.  Returns None when the arc is too short or degenerate.
    """
    if visible_arc is None or len(visible_arc) < 3:
        return None
    points = [(float(p[0]), float(p[1])) for p in visible_arc]
    if points[0] != points[-1]:
        points.append(points[0])
    return extract_shape_signature(points)


# ---------------------------------------------------------------------------
# State and action hashes (Section 11.6)
# ---------------------------------------------------------------------------


def _hash_canonical(canonical: Any) -> str:
    encoded = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def state_hash(world: Any, profile: DomainProfile | None = None) -> str:
    """Deterministic world hash excluding derived/volatile object fields."""
    canonical_objects = []
    for obj in sorted(world.objects.values(), key=lambda item: item.id):
        if profile is not None:
            domain_state = profile.canonical_state(obj.domain_state)
        else:
            domain_state = canonicalize_value(obj.domain_state)
        canonical_objects.append(
            {
                "id": obj.id,
                "class": obj.class_name,
                "agent_id": obj.agent_id,
                "domain_state": domain_state,
                "state": obj.state,
            }
        )
    canonical: dict[str, Any] = {
        "domain": world.domain,
        "time_model": world.time_model,
        "step": world.step,
        "mode": world.mode,
        "objects": canonical_objects,
    }
    context = getattr(world, "context", None)
    if context:
        canonical["context"] = canonicalize_value(context)
    return _hash_canonical(canonical)


def action_hash(
    schema: Any,
    parameters: dict[str, Any] | None = None,
    agent_id: str | None = None,
) -> str:
    """Deterministic action hash over {schema, parameters, agent_id}."""
    schema_name = getattr(schema, "name", schema)
    canonical = {
        "schema": canonicalize_value(schema_name),
        "parameters": canonicalize_value(parameters or {}),
        "agent_id": canonicalize_value(agent_id),
    }
    return _hash_canonical(canonical)
