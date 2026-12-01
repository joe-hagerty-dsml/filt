"""Linear Gaussian state-space filtering.

Validated against analytic steady-state solutions in ``tests/test_kalman.py``
rather than against another library's output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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

    def filter(
        self, y: np.ndarray, x0: np.ndarray | None = None, P0: np.ndarray | None = None
    ) -> dict[str, np.ndarray | float]:
        """Run the forward pass.

        Returns filtered means, covariances, one-step innovations, and the
        Gaussian log-likelihood (useful as an objective for parameter fitting).
        """
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        T, m = y.shape
        n = self.F.shape[0]

        x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).ravel()
        P = np.eye(n) * 1e6 if P0 is None else np.asarray(P0, dtype=float)

        xs = np.zeros((T, n))
        Ps = np.zeros((T, n, n))
        innov = np.zeros((T, m))
        loglik = 0.0

        for t in range(T):
            # predict
            x = self.F @ x
            P = self.F @ P @ self.F.T + self.Q
            # update
            resid = y[t] - self.H @ x
            S = self.H @ P @ self.H.T + self.R
            K = P @ self.H.T @ np.linalg.inv(S)
            x = x + K @ resid
            P = (np.eye(n) - K @ self.H) @ P

            xs[t], Ps[t], innov[t] = x, P, resid
            sign, logdet = np.linalg.slogdet(S)
            loglik += -0.5 * (m * np.log(2 * np.pi) + logdet + resid @ np.linalg.inv(S) @ resid)

        return {"x": xs, "P": Ps, "innovations": innov, "loglik": float(loglik)}
