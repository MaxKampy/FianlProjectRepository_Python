"""Nonlinear solvers: damped Newton-Raphson and DC solve with source stepping."""
from __future__ import annotations

import numpy as np

from .circuit import Circuit
from .elements import Context, VoltageSource
from .errors import ConvergenceError, SingularCircuitError

DEFAULT_TOL = 1e-10
DEFAULT_MAX_ITER = 100


def _linear_solve(J: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    try:
        dx = np.linalg.solve(J, rhs)
    except np.linalg.LinAlgError:
        raise SingularCircuitError(
            "the circuit equations are singular - check for a loop of voltage sources, "
            "a node with no DC path to ground, or a short circuit across a voltage source"
        ) from None
    if not np.all(np.isfinite(dx)):
        raise SingularCircuitError("the circuit equations are singular or badly scaled")
    return dx


def newton_solve(
    circuit: Circuit,
    x0: np.ndarray,
    ctx: Context,
    tol: float = DEFAULT_TOL,
    max_iter: int = DEFAULT_MAX_ITER,
) -> tuple[np.ndarray, int]:
    """Solve ``F(x) = 0`` by Newton-Raphson with a backtracking line search.

    Convergence is declared when the infinity norm of the residual falls below
    ``tol``.  Returns the solution and the number of Newton iterations (Jacobian
    solves) used.  Raises :class:`ConvergenceError` if ``max_iter`` is exceeded.
    """
    x = np.array(x0, dtype=float)
    F, J = circuit.assemble(x, ctx)
    norm = float(np.linalg.norm(F, np.inf))
    iterations = 0
    while True:
        if np.isfinite(norm) and norm < tol:
            return x, iterations
        if iterations >= max_iter:
            raise ConvergenceError(
                f"Newton-Raphson did not converge within {max_iter} iterations "
                f"(residual {norm:.3e})"
            )
        dx = _linear_solve(J, -F)
        iterations += 1
        alpha = 1.0
        while True:
            x_new = x + alpha * dx
            F_new, J_new = circuit.assemble(x_new, ctx)
            norm_new = float(np.linalg.norm(F_new, np.inf))
            if (np.isfinite(norm_new) and norm_new < (1.0 - 1e-4 * alpha) * norm) or alpha < 1e-4:
                break
            alpha *= 0.5
        x, F, J, norm = x_new, F_new, J_new, norm_new


def initial_guess(circuit: Circuit, ctx: Context) -> np.ndarray:
    """Start Newton from the voltages forced by grounded voltage sources."""
    x = np.zeros(circuit.size)
    for element in circuit.elements.values():
        if isinstance(element, VoltageSource):
            p, n = element.idx
            value = ctx.source_value(element)
            if n < 0 and p >= 0:
                x[p] = value
            elif p < 0 and n >= 0:
                x[n] = -value
    return x


def _source_stepping(circuit: Circuit, ctx: Context, tol: float, max_iter: int) -> tuple[np.ndarray, int]:
    """Ramp every independent source from 0 to its full value, solving at each step."""
    x = np.zeros(circuit.size)
    scale, step, total = 0.0, 0.1, 0
    while scale < 1.0:
        trial = min(1.0, scale + step)
        stepped = Context(
            t=ctx.t, h=ctx.h, method=ctx.method, scale=trial,
            overrides=ctx.overrides, state=ctx.state, gmin=ctx.gmin,
        )
        try:
            x_new, used = newton_solve(circuit, x, stepped, tol, min(max_iter, 30))
        except ConvergenceError:
            step /= 2.0
            total += min(max_iter, 30)
            if step < 1e-4:
                raise ConvergenceError(
                    "DC solution not found: Newton-Raphson and source stepping both failed"
                ) from None
            continue
        x, scale, total = x_new, trial, total + used
        step = min(step * 1.5, 0.5)
    return x, total


def solve_dc(
    circuit: Circuit,
    overrides: dict[str, float] | None = None,
    t: float | None = None,
    x0: np.ndarray | None = None,
    tol: float = DEFAULT_TOL,
    max_iter: int = DEFAULT_MAX_ITER,
) -> tuple[np.ndarray, int]:
    """Find a DC operating point.

    Plain Newton-Raphson is tried first (from ``x0`` if given, otherwise from the
    voltages forced by grounded sources).  If that fails, source stepping is used.
    Returns ``(x, total_iterations)``.
    """
    circuit.finalize()
    ctx = Context(t=t, overrides=dict(overrides or {}))
    start = initial_guess(circuit, ctx) if x0 is None else x0
    try:
        return newton_solve(circuit, start, ctx, tol, max_iter)
    except ConvergenceError:
        x, used = _source_stepping(circuit, ctx, tol, max_iter)
        return x, used + max_iter
