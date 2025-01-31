"""
A trajectory is a path sampled at a time-scaling. This module provides
convenience functions for commonly combined paths and time-scalings.

f(t) ≡ p(s(t))
f(t): [0, T] -> R^3
"""

from taskspace_control_examples.time_scaling import *
from hydra_control_sandbox.path import *


def lemniscate_traj(tf, scaling=Order.FIFTH):
    f, f_dot = lemniscate()
    s, s_dot = scaling(tf)
    return lambda t: f(s(t)), lambda t: f_dot(s(t), s_dot(t))


def rose_curve_traj(k, tf, scaling=Order.FIFTH):
    f, f_dot = rose_curve(k)
    s, s_dot = scaling(tf)
    return lambda t: f(s(t)), lambda t: f_dot(s(t), s_dot(t))
