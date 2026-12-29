"""Closed EasyEDA paths in mils, shared by PCB and CAM exports."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _evaluate(control: np.ndarray, param: np.ndarray) -> np.ndarray:
    param = param[:, None]
    complement = 1 - param
    basis = np.hstack((complement**3, 3 * complement**2 * param,
                       3 * complement * param**2, param**3))
    return basis @ control


def _error_factor(control: np.ndarray) -> float:
    """Linear interpolation error is bounded by max |B''| / 8 times step squared."""
    return 0.75 * np.linalg.norm(np.diff(control, n=2, axis=0), axis=1).max()


def _fit_cubic_bezier_tokens(points: np.ndarray, corner_deg: float = 50.0,
                             error_tol: float = 0.35) -> list[Any]:
    """Fit chord-length Hermite cubics, retaining sharp corners and explicit closure."""
    vertices = np.asarray(points, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 2 or not np.isfinite(vertices).all():
        raise ValueError("Invalid ring coordinates")
    edges = np.roll(vertices, -1, axis=0) - vertices
    lengths = np.linalg.norm(edges, axis=1)
    keep = lengths > 0
    vertices, lengths = vertices[keep], lengths[keep]
    if len(vertices) < 3 or not 0 < error_tol <= 0.4:
        raise ValueError("Invalid ring or fitting tolerance")
    directions = edges[keep] / lengths[:, None]
    incoming = np.roll(directions, 1, axis=0)
    sharp = (incoming * directions).sum(axis=1) <= math.cos(math.radians(corner_deg))
    tangents = directions + incoming
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    breaks = np.flatnonzero(sharp).tolist() or [0]
    count = len(vertices)
    start = breaks[0]
    breaks.append(start + count)
    if len(breaks) == 2:
        breaks.insert(1, start + count // 2)
    ring = np.vstack((vertices, vertices[:start + 1]))
    distance = np.cumsum(np.r_[0., lengths, lengths[:start]])
    lower, upper = vertices.min(axis=0), vertices.max(axis=0)
    tokens = ring[start].tolist()
    mode = ""

    def emit(command: str, coords: np.ndarray) -> None:
        nonlocal mode
        if mode != command:
            tokens.append(command)
            mode = command
        tokens.extend(coords.ravel().tolist())

    pending = list(zip(breaks, breaks[1:]))[::-1]
    while pending:
        first, last = pending.pop()
        segment = ring[first:last + 1]
        if len(segment) < 4:
            emit("L", segment[1:])
            continue
        begin, end = segment[0], segment[-1]
        span = distance[last] - distance[first]
        param = (distance[first:last + 1] - distance[first]) / span
        chord = begin + param[:, None] * (end - begin)
        if np.linalg.norm(segment - chord, axis=1).max() <= error_tol:
            emit("L", end)
            continue
        left, right = first % count, last % count
        forward = directions[left] if sharp[left] else tangents[left]
        backward = incoming[right] if sharp[right] else tangents[right]
        handles = np.array([begin + forward * (span / 3), end - backward * (span / 3)])
        control = np.vstack((begin, np.clip(handles.round(5), lower, upper), end))
        deviations = np.linalg.norm(_evaluate(control, param) - segment, axis=1)
        bounds = np.maximum(deviations[:-1], deviations[1:]) + _error_factor(control) * np.diff(param)**2
        if bounds.max() <= error_tol:
            emit("C", control[1:])
        else:
            split = int(deviations.argmax())
            if split < len(segment) // 4 or split >= len(segment) * 3 // 4:
                split = len(segment) // 2
            pending.extend(((first + split, last), (first, first + split)))
    if len(tokens) == 7 and tokens[2] == "L":
        return [*vertices[0].tolist(), "L", *vertices[1:].ravel().tolist(), *vertices[0].tolist()]
    return tokens


def _points(path: list[Any], closed: bool) -> list[tuple[float, float]]:
    """Validate grouped L/C commands and flatten each cubic to within 0.04 mil."""
    if not isinstance(path, list) or len(path) < 5:
        raise ValueError("Invalid polygon path")
    result: list[tuple[float, float]] = []
    cursor = 0
    mode = "L"
    while cursor < len(path):
        if cursor == 2 or isinstance(path[cursor], str):
            mode = path[cursor]
            if mode not in ("L", "C") or not result:
                raise ValueError("Invalid path command")
            cursor += 1
        size = 6 if mode == "C" else 2
        values = path[cursor:cursor + size]
        if len(values) != size or not all(type(value) in (int, float) and math.isfinite(value) for value in values):
            raise ValueError("Invalid path coordinate")
        cursor += size
        if mode == "C":
            control = np.array([*result[-1], *values], dtype=float).reshape(4, 2)
            steps = max(2, math.ceil(math.sqrt(_error_factor(control) / 0.04)))
            if steps > 65536:
                raise ValueError("Excessive curve extent")
            samples = _evaluate(control, np.arange(1, steps) / steps)
            result.extend(map(tuple, samples.tolist()))
        result.append((values[-2], values[-1]))
    if closed and (len(result) < 4 or result[0] != result[-1]):
        raise ValueError("Expected closed ring")
    return result
