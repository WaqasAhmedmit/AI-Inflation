"""
Numerical derivatives used during early Project 9619 validation.
"""

from __future__ import annotations

import numpy as np


def first_derivative(func, x, h=None):
    x = float(x)

    if h is None:
        h = 1e-5 * max(1.0, abs(x))

    return (
        func(x - 2*h)
        - 8.0 * func(x - h)
        + 8.0 * func(x + h)
        - func(x + 2*h)
    ) / (12.0 * h)


def second_derivative(func, x, h=None):
    x = float(x)

    if h is None:
        h = 1e-4 * max(1.0, abs(x))

    return (
        -func(x + 2*h)
        + 16.0 * func(x + h)
        - 30.0 * func(x)
        + 16.0 * func(x - h)
        - func(x - 2*h)
    ) / (12.0 * h**2)
