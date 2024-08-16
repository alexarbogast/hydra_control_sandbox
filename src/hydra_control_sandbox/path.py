import numpy as np


def circle(scaling):
    def f(t):
        return scaling * np.array([np.cos(t), np.sin(t), 0])

    def f_dot(t):
        return scaling * np.array([-np.sin(t), np.cos(t), 0])

    return f, f_dot


def lemniscate(scaling):
    # https://www.desmos.com/calculator/o2pim8dzap
    def f(t):
        a = np.cos(t)
        b = np.sin(t)
        return scaling * np.array([a / (1 + b**2), a * b / (1 + b**2), 0])

    def f_dot(t):
        a = np.cos(t)
        b = np.sin(t)
        return scaling * np.array(
            [
                -(b * (b**2 + 2 * a**2 + 1)) / (b**2 + 1) ** 2,
                -(b**4 + (a**2 + 1) * b**2 - a**2) / (b**2 + 1) ** 2,
                0,
            ]
        )

    return f, f_dot


def rose_curve3(scaling):
    # https://www.desmos.com/calculator/5lqwecg4ro
    f = lambda t: scaling * np.array(
        [np.cos(3 * t) * np.cos(t), np.cos(3 * t) * np.sin(t), 0.0]
    )
    f_dot = lambda t: scaling * np.array(
        [
            -np.cos(3 * t) * np.sin(t) - 3 * np.sin(3 * t) * np.cos(t),
            np.cos(3 * t) * np.cos(t) - 3 * np.sin(3 * t) * (np.sin(t)),
            0.0,
        ]
    )
    return f, f_dot


def rose_curve5(scaling):
    # https://www.desmos.com/calculator/rzpp5lviau
    f = lambda t: scaling * np.array(
        [np.cos(5 * t) * np.cos(t), np.cos(5 * t) * np.sin(t), 0.0]
    )
    f_dot = lambda t: scaling * np.array(
        [
            -np.cos(5 * t) * np.sin(t) - 5 * np.sin(5 * t) * np.cos(t),
            np.cos(5 * t) * np.cos(t) - 5 * np.sin(5 * t) * (np.sin(t)),
            0.0,
        ]
    )
    return f, f_dot
