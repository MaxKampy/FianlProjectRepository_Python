"""Diode circuits: agreement with an independent scalar root-finder."""
import numpy as np
import pytest
from scipy.optimize import brentq

from transistorlab import dc_sweep, operating_point, parse_netlist

IS, N, VT = 1e-14, 1.0, 0.025852


def reference_vd(vs, r):
    """Solve (vs - v)/r = IS (exp(v/(N VT)) - 1) with a bracketing method."""
    f = lambda v: (vs - v) / r - IS * (np.exp(v / (N * VT)) - 1.0)
    return brentq(f, 0.0, max(vs, 1.0), xtol=1e-15, rtol=1e-15)


@pytest.mark.parametrize("vs", [0.3, 0.7, 1.0, 2.5, 5.0, 10.0, 12.0])
def test_forward_diode_matches_reference(vs):
    circuit = parse_netlist(f"V1 a 0 {vs}\nR1 a b 1k\nD1 b 0 d\n.model d D (IS=1e-14)")
    op = operating_point(circuit)
    assert op.nodes["b"] == pytest.approx(reference_vd(vs, 1e3), rel=1e-6, abs=1e-9)
    assert op.devices["D1"]["i"] == pytest.approx((vs - op.nodes["b"]) / 1e3, rel=1e-6, abs=1e-12)


def test_reverse_biased_diode_blocks():
    op = operating_point(parse_netlist("V1 a 0 -5\nR1 a b 1k\nD1 b 0 d\n.model d D"))
    assert abs(op.devices["D1"]["i"]) < 1e-12
    assert op.nodes["b"] == pytest.approx(-5.0, abs=1e-6)


def test_diode_sweep_0_to_10_volts():
    circuit = parse_netlist("V1 a 0 0\nR1 a b 1k\nD1 b 0 d\n.model d D (IS=1e-14)")
    sweep = dc_sweep(circuit, "V1", 0.0, 10.0, 0.25)
    assert len(sweep.values) == 41
    for vs, vb in zip(sweep.values, sweep.nodes["b"]):
        assert vb == pytest.approx(reference_vd(vs, 1e3) if vs > 0 else 0.0, rel=1e-6, abs=1e-9)
    # warm-started continuation keeps the average work per point small
    assert sweep.iterations / len(sweep.values) < 10


def test_diode_ideality_factor_changes_drop():
    low = operating_point(parse_netlist("V1 a 0 5\nR1 a b 1k\nD1 b 0 d\n.model d D (N=1)"))
    high = operating_point(parse_netlist("V1 a 0 5\nR1 a b 1k\nD1 b 0 d\n.model d D (N=2)"))
    assert high.nodes["b"] > low.nodes["b"] * 1.5
