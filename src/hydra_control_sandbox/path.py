import numpy as np
from taskspace_control_examples.path import array_function


def lemniscate():
    # https://www.desmos.com/calculator/xn41mxei7l
    # fmt: off
    @array_function
    def f(s):
        s2pi = s * 2 * np.pi
        a = np.cos(s2pi)
        b = np.sin(s2pi)
        fs = np.array([a * b / (1 + b**2), a / (1 + b**2), np.zeros_like(s)]).T
        return fs

    @array_function
    def f_dot(s, s_dot):
        s2pi = s * 2 * np.pi
        a = np.cos(s2pi)
        b = np.sin(s2pi)
        return -2 * np.pi * s_dot * np.array(
            [
                b * (b**2 + 2 * a**2 + 1) / (b**2 + 1) ** 2,
                (b**4 + (a**2 + 1) * b**2 - a**2) / (b**2 + 1) ** 2,
                np.zeros_like(s),
            ]
        ).T
    # fmt: on
    return f, f_dot


def rose_curve(k):
    # https://www.desmos.com/calculator/l9mzfcklzc
    # fmt: off
    @array_function
    def f(s):
        spi = s * np.pi
        return np.array(
            [
                np.cos(spi * k) * np.cos(spi),
                np.cos(spi * k) * np.sin(spi),
                np.zeros_like(s),
            ]
        ).T

    @array_function
    def f_dot(s, s_dot):
        spi = s * np.pi
        return -np.pi * s_dot * np.array(
            [
                k * np.cos(spi) * np.sin(spi * k) - np.sin(spi) * np.cos(spi * k),
                k * np.sin(spi) * np.sin(spi * k) - np.cos(spi) * np.cos(spi * k),
                np.zeros_like(s),
            ]
        ).T
    # fmt: on
    return f, f_dot
