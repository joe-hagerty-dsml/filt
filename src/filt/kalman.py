"""Linear Gaussian state-space filtering.

Validated against analytic steady-state solutions in ``tests/test_kalman.py``
rather than against another library's output.

The recursion is inherently sequential, so for small state dimensions NumPy
wins on call overhead. The backend matters once the state is large - the
per-step cost is dominated by the ``n x n`` solve and matmuls - or when many
filters are run as a batch. See :mod:`filt.backend`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from filt import backend as bk


@dataclass
class KalmanFilter:
    """Time-invariant linear Kalman filter.

    State:       ``x_t = F x_{t-1} + w``,  ``w ~ N(0, Q)``
    Observation: ``y_t = H x_t + v``,      ``v ~ N(0, R)``
    """

    F: np.ndarray
    H: np.ndarray
    Q: np.ndarray
    R: np.ndarray

    def __post_init__(self) -> None:
        self.F = np.atleast_2d(np.asarray(self.F, dtype=float))
        self.H = np.atleast_2d(np.asarray(self.H, dtype=float))
        self.Q = np.atleast_2d(np.asarray(self.Q, dtype=float))
        self.R = np.atleast_2d(np.asarray(self.R, dtype=float))
        n = self.F.shape[0]
        if self.F.shape != (n, n):
            raise ValueError("F must be square")
        if self.Q.shape != (n, n):
            raise ValueError("Q must match state dimension")
        if self.H.shape[1] != n:
            raise ValueError("H columns must match state dimension")
        m = self.H.shape[0]
        if self.R.shape != (m, m):
            raise ValueError(
                f"R must be ({m}, {m}) to match the {m} observation(s) H produces, "
                f"got {self.R.shape}"
            )

    def filter(self, y, x0=None, P0=None) -> dict[str, np.ndarray | float]:
        """Run the forward pass on the active backend.

        Returns filtered means, covariances, one-step innovations, and the
        Gaussian log-likelihood (useful as an objective for parameter fitting).
        Outputs come back as NumPy arrays regardless of backend, so callers
        never have to care where the work happened.
        """
        xp = bk.current()
        y_np = np.asarray(y, dtype=float)
        if y_np.ndim == 1:
            y_np = y_np[:, None]
        T, m = y_np.shape
        n = self.F.shape[0]

        F, H, Q, R = (xp.asarray(a) for a in (self.F, self.H, self.Q, self.R))
        yb = xp.asarray(y_np)
        x = xp.asarray(np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).ravel())
        P = xp.asarray(np.eye(n) * 1e6 if P0 is None else np.asarray(P0, dtype=float))
        eye = xp.eye(n)
        two_pi = float(np.log(2 * np.pi))

        xs = np.zeros((T, n))
        Ps = np.zeros((T, n, n))
        innov = np.zeros((T, m))
        loglik = 0.0

        for t in range(T):
            x = xp.matmul(F, x)
            P = xp.matmul(xp.matmul(F, P), F.T if hasattr(F, "T") else F) + Q
            resid = yb[t] - xp.matmul(H, x)
            S = xp.matmul(xp.matmul(H, P), H.T if hasattr(H, "T") else H) + R
            S_inv = xp.inv(S)
            K = xp.matmul(xp.matmul(P, H.T if hasattr(H, "T") else H), S_inv)
            x = x + xp.matmul(K, resid)
            P = xp.matmul(eye - xp.matmul(K, H), P)

            _, logdet = xp.slogdet(S)
            quad = xp.matmul(resid, xp.matmul(S_inv, resid))
            loglik += -0.5 * (m * two_pi + float(bk.to_numpy(logdet)) + float(bk.to_numpy(quad)))

            xs[t] = bk.to_numpy(x)
            Ps[t] = bk.to_numpy(P)
            innov[t] = bk.to_numpy(resid)

        return {"x": xs, "P": Ps, "innovations": innov, "loglik": float(loglik)}
