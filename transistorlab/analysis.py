"""User-facing analyses: operating point, DC sweep, transient and small-signal gain."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .circuit import Circuit
from .elements import Context, VoltageSource
from .errors import ConvergenceError, NetlistError
from .solver import DEFAULT_MAX_ITER, DEFAULT_TOL, _linear_solve, newton_solve, solve_dc


@dataclass
class OperatingPoint:
    """DC operating point: node voltages, source currents and transistor details."""

    nodes: dict[str, float]
    currents: dict[str, float]
    devices: dict[str, dict]
    iterations: int


@dataclass
class SweepResult:
    """Result of sweeping one source: arrays indexed by sweep point."""

    source: str
    values: np.ndarray
    nodes: dict[str, np.ndarray]
    currents: dict[str, np.ndarray]
    iterations: int
    fixed: dict[str, float] = field(default_factory=dict)


@dataclass
class TransientResult:
    """Result of a transient analysis: arrays indexed by time point."""

    time: np.ndarray
    nodes: dict[str, np.ndarray]
    currents: dict[str, np.ndarray]
    method: str
    iterations: int


def operating_point(circuit: Circuit, tol: float = DEFAULT_TOL, max_iter: int = DEFAULT_MAX_ITER) -> OperatingPoint:
    """Solve the DC operating point (capacitors open, sources at their DC values)."""
    x, iterations = solve_dc(circuit, tol=tol, max_iter=max_iter)
    return OperatingPoint(
        nodes=circuit.node_voltages(x),
        currents=circuit.source_currents(x),
        devices=circuit.device_info(x),
        iterations=iterations,
    )


def sweep_values(start: float, stop: float, step: float) -> np.ndarray:
    """Inclusive, evenly spaced sweep values from ``start`` to ``stop``."""
    if step == 0 or not all(math.isfinite(v) for v in (start, stop, step)):
        raise NetlistError("sweep step must be a nonzero, finite number")
    if (stop - start) * step < 0:
        raise NetlistError("sweep step has the wrong sign to go from start to stop")
    count = int(math.floor((stop - start) / step + 1e-9)) + 1
    return start + step * np.arange(count)


def dc_sweep(
    circuit: Circuit,
    source: str,
    start: float,
    stop: float,
    step: float,
    fixed: dict[str, float] | None = None,
    tol: float = DEFAULT_TOL,
    max_iter: int = DEFAULT_MAX_ITER,
) -> SweepResult:
    """Sweep an independent source, using each solution to start the next point.

    ``fixed`` optionally holds other sources at the given values (used for the
    second variable of a nested sweep).
    """
    circuit.finalize()
    element = circuit.source(source)
    values = sweep_values(start, stop, step)
    overrides = {k.upper(): v for k, v in (fixed or {}).items()}
    for name in overrides:
        circuit.source(name)
    node_names = list(circuit.node_index)
    vsrc_names = [vs.name for vs in circuit.voltage_sources]
    xs = np.zeros((len(values), circuit.size))
    total, x_prev = 0, None
    for k, value in enumerate(values):
        overrides[element.name] = float(value)
        try:
            if x_prev is None:
                raise ConvergenceError("no previous point")
            x_prev, used = newton_solve(circuit, x_prev, Context(overrides=overrides), tol, max_iter)
        except ConvergenceError:
            x_prev, used = solve_dc(circuit, overrides=overrides, tol=tol, max_iter=max_iter)
        total += used
        xs[k] = x_prev
    return SweepResult(
        source=element.name,
        values=values,
        nodes={name: xs[:, circuit.node_index[name]] for name in node_names},
        currents={name: xs[:, circuit.elements[name].branch] for name in vsrc_names},
        iterations=total,
        fixed={k: v for k, v in overrides.items() if k != element.name},
    )


def transient(
    circuit: Circuit,
    tstep: float,
    tstop: float,
    method: str = "trap",
    tol: float = DEFAULT_TOL,
    max_iter: int = DEFAULT_MAX_ITER,
) -> TransientResult:
    """Fixed-step transient analysis.

    The simulation starts from the DC operating point at ``t = 0``.  ``method`` is
    ``'be'`` (Backward Euler, first order) or ``'trap'`` (trapezoidal, second order).
    """
    method = method.lower()
    if method not in ("be", "trap"):
        raise NetlistError(f"unknown integration method '{method}' (use 'be' or 'trap')")
    if not (tstep > 0 and tstop > 0 and math.isfinite(tstep) and math.isfinite(tstop)):
        raise NetlistError("transient time step and stop time must be positive and finite")
    if tstep > tstop:
        raise NetlistError("transient time step must not exceed the stop time")
    circuit.finalize()
    n_steps = int(round(tstop / tstep))
    x, total = solve_dc(circuit, t=0.0, tol=tol, max_iter=max_iter)
    ctx = Context(t=0.0, h=tstep, method=method, state=circuit.init_capacitor_state(x))
    xs = np.zeros((n_steps + 1, circuit.size))
    xs[0] = x
    for k in range(1, n_steps + 1):
        ctx.t = k * tstep
        try:
            x, used = newton_solve(circuit, x, ctx, tol, max_iter)
        except ConvergenceError as exc:
            raise ConvergenceError(f"transient analysis failed at t = {ctx.t:.6g} s: {exc}") from None
        circuit.update_capacitor_state(x, ctx)
        total += used
        xs[k] = x
    return TransientResult(
        time=tstep * np.arange(n_steps + 1),
        nodes={name: xs[:, i] for name, i in circuit.node_index.items()},
        currents={vs.name: xs[:, vs.branch] for vs in circuit.voltage_sources},
        method=method,
        iterations=total,
    )


def small_signal_gain(circuit: Circuit, source: str, output: str) -> float:
    """DC small-signal gain ``d v(output) / d (source)`` at the operating point.

    The Jacobian of the circuit equations at the operating point is the linearized
    (small-signal) model, so the gain is one linear solve with the source as input.
    """
    circuit.finalize()
    element = circuit.source(source)
    out = circuit.node(output)
    if out < 0:
        raise NetlistError("the output node of a small-signal analysis cannot be ground")
    x, _ = solve_dc(circuit)
    _, J = circuit.assemble(x, Context())
    rhs = np.zeros(circuit.size)
    if isinstance(element, VoltageSource):
        rhs[element.branch] = 1.0
    else:
        p, n = element.idx
        if p >= 0:
            rhs[p] -= 1.0
        if n >= 0:
            rhs[n] += 1.0
    return float(_linear_solve(J, rhs)[out])
