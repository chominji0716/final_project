"""Least squares fitting with the standard library only (lecture 4: matrix, LSM).

The normal equations (A^T A) x = A^T y are built by hand and solved with
Gaussian elimination with partial pivoting.
"""
import math


def solve_linear(a, b):
    """Solve the square system a @ x = b (lists of floats) by Gaussian elimination."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("singular matrix")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def least_squares(rows, y):
    """Return x minimising ||A x - y||^2 where A is given as a list of rows."""
    k = len(rows[0])
    ata = [[sum(r[i] * r[j] for r in rows) for j in range(k)] for i in range(k)]
    aty = [sum(r[i] * yi for r, yi in zip(rows, y)) for i in range(k)]
    return solve_linear(ata, aty)


def polyfit(xs, ys, degree):
    """Coefficients c0..cd of y = c0 + c1 x + ... + cd x^d."""
    rows = [[x ** p for p in range(degree + 1)] for x in xs]
    return least_squares(rows, ys)


def polyval(coef, x):
    return sum(c * x ** p for p, c in enumerate(coef))


def logit(p):
    return math.log(p / (1.0 - p))


def fit_logistic(xs, scores, clip=0.5):
    """Fit score = 100 / (1 + exp(-(a x + b))) by linear LSM on logit(score/100).

    Scores are clipped to [clip, 100-clip] so the logit stays finite.
    """
    t = [logit(min(max(s, clip), 100 - clip) / 100.0) for s in scores]
    b, a = polyfit(xs, t, 1)
    return a, b


def logistic(a, b, x):
    z = a * x + b
    if z < -60:
        return 0.0
    return 100.0 / (1.0 + math.exp(-z))
