"""Requirement 1: linear DC accuracy on resistive benchmark circuits (rel. error < 1e-9)."""
import numpy as np
import pytest

from transistorlab import operating_point, parse_netlist

REL = 1e-9


def solve(text):
    return operating_point(parse_netlist(text))


def test_voltage_divider():
    op = solve("V1 in 0 10\nR1 in out 1k\nR2 out 0 3k\n")
    assert op.nodes["out"] == pytest.approx(7.5, rel=REL)
    assert op.nodes["in"] == pytest.approx(10.0, rel=REL)
    # The supply delivers 2.5 mA, so its branch current (+ to - inside) is negative.
    assert op.currents["V1"] == pytest.approx(-10 / 4000, rel=REL)


def test_balanced_wheatstone_bridge():
    # R1/R2 = R3/R4 so both midpoints sit at the same voltage and the bridge resistor is idle.
    op = solve(
        "V1 top 0 12\nR1 top a 1k\nR2 a 0 2k\nR3 top b 3k\nR4 b 0 6k\nR5 a b 5k\n"
    )
    assert op.nodes["a"] == pytest.approx(8.0, rel=REL)
    assert op.nodes["b"] == pytest.approx(8.0, rel=REL)


def test_unbalanced_wheatstone_bridge():
    # Hand-written nodal equations for nodes a and b.
    r1, r2, r3, r4, r5, vs = 1e3, 2e3, 3e3, 5e3, 4e3, 10.0
    g = lambda r: 1.0 / r
    A = np.array(
        [
            [g(r1) + g(r2) + g(r5), -g(r5)],
            [-g(r5), g(r3) + g(r4) + g(r5)],
        ]
    )
    b = np.array([vs * g(r1), vs * g(r3)])
    va, vb = np.linalg.solve(A, b)
    op = solve(f"V1 top 0 {vs}\nR1 top a {r1}\nR2 a 0 {r2}\nR3 top b {r3}\nR4 b 0 {r4}\nR5 a b {r5}\n")
    assert op.nodes["a"] == pytest.approx(va, rel=REL)
    assert op.nodes["b"] == pytest.approx(vb, rel=REL)


def test_r2r_ladder_halves_each_stage():
    # Each stage of an R-2R ladder divides the voltage by exactly two.
    op = solve(
        "V1 n0 0 8\nR1 n0 n1 1k\nR2 n1 n2 1k\nR3 n2 n3 1k\n"
        "R4 n1 0 2k\nR5 n2 0 2k\nR6 n3 0 2k\nR7 n3 0 2k\n"
    )
    for k, node in enumerate(["n1", "n2", "n3"], start=1):
        assert op.nodes[node] == pytest.approx(8.0 / 2**k, rel=REL)


def test_current_source_into_resistor():
    op = solve("I1 0 a 1m\nR1 a 0 4.7k\n")
    assert op.nodes["a"] == pytest.approx(4.7, rel=REL)


def test_voltage_and_current_source_superposition():
    # Nodal equation: (12 - v)/1k + 3 mA = v/2k  ->  v = 10 V.
    op = solve("V1 in 0 12\nR1 in n1 1k\nR2 n1 0 2k\nI1 0 n1 3m\n")
    assert op.nodes["n1"] == pytest.approx(10.0, rel=REL)
    assert op.currents["V1"] == pytest.approx(-2e-3, rel=REL)


def test_ground_alias_and_case_insensitivity():
    op = solve("v1 IN GND 10\nr1 In Out 1K\nR2 OUT gnd 1k\n")
    assert op.nodes["out"] == pytest.approx(5.0, rel=REL)


def test_sources_not_referenced_to_ground():
    op = solve("V1 a b 5\nR1 a 0 1k\nR2 b 0 1k\n")
    assert op.nodes["a"] - op.nodes["b"] == pytest.approx(5.0, rel=REL)
    assert op.nodes["a"] == pytest.approx(2.5, rel=REL)
