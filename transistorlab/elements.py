"""Circuit elements and their equation stamps.

The simulator uses Modified Nodal Analysis.  The unknown vector is

    x = [ node voltages (every node except ground) , voltage-source currents ]

and every element adds its contribution to the residual ``F(x)`` (Kirchhoff's current
law at each node, plus one constraint equation per voltage source) and to the
Jacobian ``J = dF/dx``.  Newton-Raphson then solves ``F(x) = 0``.

Sign conventions
----------------
* A node's KCL row sums the currents *leaving* the node through each element.
* A voltage source's branch current flows from its + terminal through the source to
  its - terminal (SPICE convention), so a supply that delivers power has a negative
  branch current.
* A current source drives current from its + node through the source to its - node.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .errors import NetlistError

VT = 0.025852          # thermal voltage kT/q at 300 K, in volts
_EXP_LIMIT = 40.0      # exponent beyond which exp() is continued linearly
JUNCTION_ON = 0.5      # junction voltage used to classify BJT operating regions

MODEL_DEFAULTS: dict[str, dict[str, float]] = {
    "D": {"IS": 1e-14, "N": 1.0},
    "NPN": {"IS": 1e-16, "BF": 100.0, "BR": 1.0},
    "PNP": {"IS": 1e-16, "BF": 100.0, "BR": 1.0},
    "NMOS": {"VTO": 0.0, "KP": 2e-5, "LAMBDA": 0.0},
    "PMOS": {"VTO": 0.0, "KP": 2e-5, "LAMBDA": 0.0},
}


def safe_exp(u: float) -> tuple[float, float]:
    """Return ``(exp(u), d exp(u)/du)``, continued linearly above ``u = 40``.

    The linear continuation keeps the function and its slope continuous while
    preventing floating-point overflow during wild Newton iterates.
    """
    if u <= _EXP_LIMIT:
        e = math.exp(u)
        return e, e
    e = math.exp(_EXP_LIMIT)
    return e * (1.0 + u - _EXP_LIMIT), e


@dataclass
class Model:
    """A ``.model`` card: a device type plus its parameters."""

    name: str
    kind: str
    params: dict[str, float]


def make_model(name: str, kind: str, given: dict[str, float]) -> Model:
    """Create a model, filling in defaults and rejecting unknown parameters."""
    kind = kind.upper()
    if kind not in MODEL_DEFAULTS:
        raise NetlistError(
            f"unknown model type '{kind}' (supported: {', '.join(sorted(MODEL_DEFAULTS))})"
        )
    params = dict(MODEL_DEFAULTS[kind])
    for key, value in given.items():
        if key not in params:
            raise NetlistError(
                f"unknown parameter '{key}' for {kind} model (allowed: {', '.join(params)})"
            )
        params[key] = value
    return Model(name.lower(), kind, params)


# ----------------------------------------------------------------------------
# Source waveforms
# ----------------------------------------------------------------------------
class DC:
    """Constant source."""

    def __init__(self, value: float):
        self.dc_value = value

    def value(self, t: float | None) -> float:
        return self.dc_value


class Pulse:
    """Trapezoidal pulse: ``PULSE(v1 v2 td tr tf pw per)``."""

    def __init__(self, v1, v2, td, tr, tf, pw, per=0.0):
        if tr <= 0 or tf <= 0:
            raise NetlistError("PULSE rise and fall times must be greater than zero")
        if pw < 0 or td < 0 or per < 0:
            raise NetlistError("PULSE delay, width and period must not be negative")
        self.v1, self.v2, self.td, self.tr, self.tf, self.pw, self.per = v1, v2, td, tr, tf, pw, per
        self.dc_value = v1

    def value(self, t: float | None) -> float:
        if t is None or t < self.td:
            return self.v1
        tt = t - self.td
        if self.per > 0:
            tt %= self.per
        if tt < self.tr:
            return self.v1 + (self.v2 - self.v1) * tt / self.tr
        if tt < self.tr + self.pw:
            return self.v2
        if tt < self.tr + self.pw + self.tf:
            return self.v2 + (self.v1 - self.v2) * (tt - self.tr - self.pw) / self.tf
        return self.v1


class Sine:
    """Sinusoid: ``SIN(offset amplitude frequency [delay])``."""

    def __init__(self, offset, amplitude, freq, td=0.0):
        if freq <= 0:
            raise NetlistError("SIN frequency must be greater than zero")
        self.offset, self.amplitude, self.freq, self.td = offset, amplitude, freq, td
        self.dc_value = offset

    def value(self, t: float | None) -> float:
        if t is None or t < self.td:
            return self.offset
        return self.offset + self.amplitude * math.sin(2 * math.pi * self.freq * (t - self.td))


# ----------------------------------------------------------------------------
# Evaluation context
# ----------------------------------------------------------------------------
@dataclass
class Context:
    """Everything an element needs to know besides the unknown vector ``x``."""

    t: float | None = None                  # time for source waveforms (None = DC value)
    h: float | None = None                  # time step (None = DC analysis)
    method: str = "trap"                    # 'be' or 'trap'
    scale: float = 1.0                      # source-stepping factor in [0, 1]
    overrides: dict[str, float] = field(default_factory=dict)  # swept source values
    state: dict[str, tuple[float, float]] = field(default_factory=dict)  # capacitor (v, i)
    gmin: float = 1e-12                     # conductance across each nonlinear junction/channel

    def source_value(self, element: "Element") -> float:
        override = self.overrides.get(element.name)
        base = override if override is not None else element.waveform.value(self.t)
        return base * self.scale


def _v(x, i: int) -> float:
    return float(x[i]) if i >= 0 else 0.0


def _add_f(F, i: int, value: float) -> None:
    if i >= 0:
        F[i] += value


def _add_j(J, i: int, j: int, value: float) -> None:
    if i >= 0 and j >= 0:
        J[i, j] += value


def _stamp_branch(F, J, a: int, b: int, current: float, di_dv: float) -> None:
    """Stamp a two-terminal branch current ``i(va - vb)`` flowing from a to b."""
    _add_f(F, a, current)
    _add_f(F, b, -current)
    _add_j(J, a, a, di_dv)
    _add_j(J, a, b, -di_dv)
    _add_j(J, b, a, -di_dv)
    _add_j(J, b, b, di_dv)


# ----------------------------------------------------------------------------
# Elements
# ----------------------------------------------------------------------------
class Element:
    """Base class.  ``nodes`` are node names; ``idx`` are filled in by the circuit."""

    letter = "?"

    def __init__(self, name: str, nodes: list[str]):
        self.name = name.upper()
        self.nodes = [n.lower() for n in nodes]
        self.idx: list[int] = []

    def stamp(self, x, ctx: Context, F, J) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def info(self, x) -> dict | None:
        """Operating-point details for nonlinear devices (None for others)."""
        return None


class Resistor(Element):
    letter = "R"

    def __init__(self, name, a, b, resistance: float):
        super().__init__(name, [a, b])
        if resistance == 0 or not math.isfinite(resistance):
            raise NetlistError(f"resistor {name.upper()} must have a nonzero, finite resistance")
        self.resistance = resistance

    def stamp(self, x, ctx, F, J):
        a, b = self.idx
        g = 1.0 / self.resistance
        _stamp_branch(F, J, a, b, g * (_v(x, a) - _v(x, b)), g)


class Capacitor(Element):
    """Open circuit in DC; Backward-Euler or trapezoidal companion model in transient."""

    letter = "C"

    def __init__(self, name, a, b, capacitance: float):
        super().__init__(name, [a, b])
        if capacitance <= 0:
            raise NetlistError(f"capacitor {name.upper()} must have a positive capacitance")
        self.capacitance = capacitance

    def stamp(self, x, ctx, F, J):
        if ctx.h is None:
            return
        a, b = self.idx
        v = _v(x, a) - _v(x, b)
        v_prev, i_prev = ctx.state[self.name]
        if ctx.method == "be":
            geq = self.capacitance / ctx.h
            current = geq * (v - v_prev)
        else:
            geq = 2.0 * self.capacitance / ctx.h
            current = geq * (v - v_prev) - i_prev
        _stamp_branch(F, J, a, b, current, geq)

    def next_state(self, x, ctx: Context) -> tuple[float, float]:
        """Capacitor (voltage, current) after an accepted time step."""
        a, b = self.idx
        v = _v(x, a) - _v(x, b)
        v_prev, i_prev = ctx.state[self.name]
        if ctx.method == "be":
            return v, self.capacitance / ctx.h * (v - v_prev)
        return v, 2.0 * self.capacitance / ctx.h * (v - v_prev) - i_prev


class VoltageSource(Element):
    letter = "V"

    def __init__(self, name, p, n, waveform):
        super().__init__(name, [p, n])
        if self.nodes[0] == self.nodes[1]:
            raise NetlistError(f"voltage source {self.name} has both terminals on node '{p}'")
        self.waveform = waveform
        self.branch = -1

    def stamp(self, x, ctx, F, J):
        p, n = self.idx
        k = self.branch
        ik = x[k]
        _add_f(F, p, ik)
        _add_f(F, n, -ik)
        F[k] += _v(x, p) - _v(x, n) - ctx.source_value(self)
        _add_j(J, p, k, 1.0)
        _add_j(J, n, k, -1.0)
        _add_j(J, k, p, 1.0)
        _add_j(J, k, n, -1.0)


class CurrentSource(Element):
    letter = "I"

    def __init__(self, name, p, n, waveform):
        super().__init__(name, [p, n])
        self.waveform = waveform

    def stamp(self, x, ctx, F, J):
        p, n = self.idx
        value = ctx.source_value(self)
        _add_f(F, p, value)
        _add_f(F, n, -value)


class Diode(Element):
    """Shockley diode ``i = IS (exp(v / (N VT)) - 1)`` from anode to cathode."""

    letter = "D"

    def __init__(self, name, anode, cathode, model: Model):
        super().__init__(name, [anode, cathode])
        if model.kind != "D":
            raise NetlistError(f"{self.name} needs a D model, but '{model.name}' is {model.kind}")
        self.model = model
        self.i_sat = model.params["IS"]
        self.n = model.params["N"]

    def _iv(self, v: float) -> tuple[float, float]:
        e, de = safe_exp(v / (self.n * VT))
        return self.i_sat * (e - 1.0), self.i_sat * de / (self.n * VT)

    def stamp(self, x, ctx, F, J):
        a, k = self.idx
        v = _v(x, a) - _v(x, k)
        current, g = self._iv(v)
        _stamp_branch(F, J, a, k, current + ctx.gmin * v, g + ctx.gmin)

    def info(self, x):
        a, k = self.idx
        v = _v(x, a) - _v(x, k)
        return {"type": "D", "v": v, "i": self._iv(v)[0]}


class BJT(Element):
    """Ebers-Moll (transport form) bipolar transistor, NPN or PNP.

    With ``vbe`` and ``vbc`` measured in the NPN sense::

        Ic = IS [ (e^(vbe/VT) - e^(vbc/VT)) - (e^(vbc/VT) - 1) / BR ]
        Ib = IS/BF (e^(vbe/VT) - 1) + IS/BR (e^(vbc/VT) - 1)
    """

    letter = "Q"

    def __init__(self, name, collector, base, emitter, model: Model):
        super().__init__(name, [collector, base, emitter])
        if model.kind not in ("NPN", "PNP"):
            raise NetlistError(f"{self.name} needs an NPN or PNP model, but '{model.name}' is {model.kind}")
        self.model = model
        self.p = 1.0 if model.kind == "NPN" else -1.0
        self.i_sat = model.params["IS"]
        self.bf = model.params["BF"]
        self.br = model.params["BR"]

    def _eval(self, vbe: float, vbc: float):
        ef, def_ = safe_exp(vbe / VT)
        er, der = safe_exp(vbc / VT)
        gf = self.i_sat * def_ / VT
        gr = self.i_sat * der / VT
        ic = self.i_sat * ((ef - er) - (er - 1.0) / self.br)
        ib = self.i_sat / self.bf * (ef - 1.0) + self.i_sat / self.br * (er - 1.0)
        ic_be, ic_bc = gf, -gr * (1.0 + 1.0 / self.br)
        ib_be, ib_bc = gf / self.bf, gr / self.br
        return ic, ib, ic_be, ic_bc, ib_be, ib_bc

    def _junctions(self, x):
        c, b, e = self.idx
        vb, vc, ve = _v(x, b), _v(x, c), _v(x, e)
        return self.p * (vb - ve), self.p * (vb - vc)

    def stamp(self, x, ctx, F, J):
        c, b, e = self.idx
        vbe, vbc = self._junctions(x)
        ic, ib, ic_be, ic_bc, ib_be, ib_bc = self._eval(vbe, vbc)
        i_c, i_b = self.p * ic, self.p * ib
        i_e = -(i_c + i_b)
        _add_f(F, c, i_c)
        _add_f(F, b, i_b)
        _add_f(F, e, i_e)
        d_ic = (-ic_bc, ic_be + ic_bc, -ic_be)   # derivatives wrt (vc, vb, ve)
        d_ib = (-ib_bc, ib_be + ib_bc, -ib_be)
        d_ie = tuple(-(a + b_) for a, b_ in zip(d_ic, d_ib))
        for row, deriv in ((c, d_ic), (b, d_ib), (e, d_ie)):
            for col, value in zip((c, b, e), deriv):
                _add_j(J, row, col, value)
        vb = _v(x, b)
        _stamp_branch(F, J, b, e, ctx.gmin * (vb - _v(x, e)), ctx.gmin)
        _stamp_branch(F, J, b, c, ctx.gmin * (vb - _v(x, c)), ctx.gmin)

    def info(self, x):
        vbe, vbc = self._junctions(x)
        ic, ib, *_ = self._eval(vbe, vbc)
        be_on, bc_on = vbe >= JUNCTION_ON, vbc >= JUNCTION_ON
        if be_on and bc_on:
            region = "saturation"
        elif be_on:
            region = "forward active"
        elif bc_on:
            region = "reverse active"
        else:
            region = "cutoff"
        return {
            "type": self.model.kind,
            "ic": self.p * ic,
            "ib": self.p * ib,
            "ie": -self.p * (ic + ib),
            "vbe": self.p * vbe,
            "vbc": self.p * vbc,
            "region": region,
        }


def mos_level1(vgs: float, vds: float, vth: float, beta: float, lam: float):
    """Level-1 (Shichman-Hodges) NMOS equations for ``vds >= 0``.

    Returns ``(id, gm, gds, region)`` where ``gm = d id / d vgs`` and
    ``gds = d id / d vds``.  The channel-length-modulation factor ``(1 + lam*vds)``
    multiplies both the triode and saturation expressions, which keeps the current
    and its first derivatives continuous across the region boundary.
    """
    vov = vgs - vth
    if vov <= 0.0:
        return 0.0, 0.0, 0.0, "cutoff"
    clm = 1.0 + lam * vds
    if vds < vov:
        core = vov * vds - 0.5 * vds * vds
        return (
            beta * core * clm,
            beta * vds * clm,
            beta * (vov - vds) * clm + beta * core * lam,
            "triode",
        )
    return (
        0.5 * beta * vov * vov * clm,
        beta * vov * clm,
        0.5 * beta * vov * vov * lam,
        "saturation",
    )


class MOSFET(Element):
    """Level-1 MOSFET with the bulk tied to the source (no body effect, no capacitances).

    ``VTO`` is used by magnitude, so PMOS models may give it as positive or negative.
    The device is symmetric: if ``vds`` is negative the drain and source swap roles.
    """

    letter = "M"

    def __init__(self, name, drain, gate, source, model: Model, w: float, l: float):
        super().__init__(name, [drain, gate, source])
        if model.kind not in ("NMOS", "PMOS"):
            raise NetlistError(f"{self.name} needs an NMOS or PMOS model, but '{model.name}' is {model.kind}")
        if w <= 0 or l <= 0:
            raise NetlistError(f"{self.name} must have positive W and L")
        self.model = model
        self.p = 1.0 if model.kind == "NMOS" else -1.0
        self.vth = abs(model.params["VTO"])
        self.beta = model.params["KP"] * w / l
        self.lam = model.params["LAMBDA"]

    def _eval(self, vg, vd, vs):
        """Return (current into drain, (dI/dvg, dI/dvd, dI/dvs), region)."""
        p = self.p
        g, d, s = p * vg, p * vd, p * vs
        if d >= s:
            i, gm, gds, region = mos_level1(g - s, d - s, self.vth, self.beta, self.lam)
            return p * i, (gm, gds, -(gm + gds)), region
        i, gm, gds, region = mos_level1(g - d, s - d, self.vth, self.beta, self.lam)
        return -p * i, (-gm, gm + gds, -gds), region

    def stamp(self, x, ctx, F, J):
        d, g, s = self.idx
        current, derivs, _ = self._eval(_v(x, g), _v(x, d), _v(x, s))
        _add_f(F, d, current)
        _add_f(F, s, -current)
        for col, value in zip((g, d, s), derivs):
            _add_j(J, d, col, value)
            _add_j(J, s, col, -value)
        _stamp_branch(F, J, d, s, ctx.gmin * (_v(x, d) - _v(x, s)), ctx.gmin)

    def info(self, x):
        d, g, s = self.idx
        vd, vg, vs = _v(x, d), _v(x, g), _v(x, s)
        current, _, region = self._eval(vg, vd, vs)
        return {"type": self.model.kind, "id": current, "vgs": vg - vs, "vds": vd - vs, "region": region}
