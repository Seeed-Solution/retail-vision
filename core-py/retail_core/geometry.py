"""Polygon helper.

Pure analytics logic: no inference SDK, no board library, no I/O.
Behaviour authority is the reCamera C++ implementation at
solutions/retail-vision/main/person_tracker.cpp
"""
from __future__ import annotations


def point_in_polygon(px, py, polygon):
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if (yi > py) != (yj > py):
            if px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi:
                inside = not inside
        j = i
    return inside
