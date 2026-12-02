"""Requirement 8: malformed input and solver failures give descriptive errors."""
import pytest

from transistorlab import (
    ConvergenceError,
    NetlistError,
    SingularCircuitError,
    dc_sweep,
    operating_point,
    parse_netlist,
    small_signal_gain,
    transient,
)
from transistorlab.analysis import sweep_values

MALFORMED = [
    ("X1 a b 1k", "unknown element type"),
    ("R1 a", "too few fields"),
    ("R1 a 0 1k\nR1 b 0 2k", "duplicate element name"),
    ("V1 a 0 5\nR1 a 0 1k\nC1 a b 1u\nR2 b c 1k", "floating"),
    ("V1 a 0 5\nD1 a 0 nomodel", "unknown model"),
    ("V1 a b 5\nR1 a b 1k", "no ground"),
    ("R1 a 0 abc", "invalid number"),
    ("V1 a 0 5\nM1 a a 0 dm\n.model dm D", "needs an NMOS or PMOS"),
    ("V1 a 0 5\nQ1 a a 0 dm\n.model dm D", "needs an NPN or PNP"),
    ("V1 a 0 5\nD1 a 0 qm\n.model qm NPN", "needs a D model"),
    (".model q NPN (FOO=1)", "unknown parameter"),
    (".foo", "unknown directive"),
    ("R1 a 0 0", "nonzero"),
    ("V1 a a 5", "both terminals"),
    ("", "no elements"),
    ("+ R1 a 0 1k", "continuation"),
    (".model x", ".model needs"),
    (".model x FOO", "unknown model type"),
    ("V1 a 0 PULSE(0 5 0 0 1n 1n)", "rise and fall"),
    ("V1 a 0 PULSE(0 5)", "PULSE needs"),
    ("V1 a 0 SIN(0 1)", "SIN needs"),
    ("V1 a 0", "too few fields"),
    ("V1 a 0 DC", "no value"),
    ("R1 a 0 1k\nC1 a 0 -1u", "positive capacitance"),
    ("V1 a 0 5\nM1 a a 0 m W=-1u L=1u\n.model m NMOS", "positive W and L"),
    ("V1 a 0 5\nM1 a a 0 m FOO=3\n.model m NMOS", "unknown parameter"),
    ("V1 a 0 5\nR1 a 0 1k\n.dc V1 0 1", ".dc needs"),
    ("V1 a 0 5\nR1 a 0 1k\n.tran 1u", ".tran needs"),
    ("V1 a 0 5\nR1 a 0 1k\n.tran 1u 1m foo", "method"),
    ("V1 a 0 5\nR1 a 0 1k\n.tf a", ".tf needs"),
    ("V1 a 0 SIN(0 1 0)", "frequency"),
]


@pytest.mark.parametrize("text, fragment", MALFORMED)
def test_malformed_netlist_raises_descriptive_error(text, fragment):
    with pytest.raises(NetlistError) as info:
        parse_netlist(text)
    assert fragment in str(info.value)


def test_errors_report_the_line_number():
    with pytest.raises(NetlistError, match="line 3"):
        parse_netlist("V1 a 0 5\nR1 a 0 1k\nR2 a 0 oops\n")


def test_at_least_five_distinct_malformed_cases():
    assert len({fragment for _, fragment in MALFORMED}) >= 5


def test_voltage_source_loop_is_reported_as_singular():
    circuit = parse_netlist("V1 a 0 5\nV2 a 0 3\nR1 a 0 1k")
    with pytest.raises(SingularCircuitError, match="singular"):
        operating_point(circuit)


def test_exhausted_iteration_budget_raises_convergence_error():
    circuit = parse_netlist("V1 a 0 12\nR1 a b 1k\nD1 b 0 d\n.model d D")
    with pytest.raises(ConvergenceError):
        operating_point(circuit, max_iter=1)


def test_transient_convergence_failure_names_the_time():
    circuit = parse_netlist(
        "V1 a 0 PULSE(0 12 0 1n 1n 1 0)\nR1 a b 1k\nD1 b 0 d\nC1 b 0 1p\n.model d D"
    )
    with pytest.raises(ConvergenceError, match="t ="):
        transient(circuit, 1e-9, 5e-9, "trap", max_iter=1)


def test_sweep_argument_validation():
    with pytest.raises(NetlistError):
        sweep_values(0, 1, 0)
    with pytest.raises(NetlistError):
        sweep_values(0, 1, -0.1)
    circuit = parse_netlist("V1 a 0 1\nR1 a 0 1k")
    with pytest.raises(NetlistError, match="independent"):
        dc_sweep(circuit, "R1", 0, 1, 0.1)
    with pytest.raises(NetlistError, match="independent"):
        dc_sweep(circuit, "NOPE", 0, 1, 0.1)


def test_downward_sweep_includes_both_endpoints():
    values = sweep_values(1.0, 0.0, -0.25)
    assert list(values) == [1.0, 0.75, 0.5, 0.25, 0.0]


def test_transient_argument_validation():
    circuit = parse_netlist("V1 a 0 1\nR1 a 0 1k\nC1 a 0 1u")
    with pytest.raises(NetlistError, match="method"):
        transient(circuit, 1e-6, 1e-3, "rk4")
    with pytest.raises(NetlistError, match="positive"):
        transient(circuit, -1e-6, 1e-3)
    with pytest.raises(NetlistError, match="exceed"):
        transient(circuit, 1e-3, 1e-6)


def test_small_signal_argument_validation():
    circuit = parse_netlist("V1 a 0 1\nR1 a b 1k\nR2 b 0 1k")
    with pytest.raises(NetlistError, match="ground"):
        small_signal_gain(circuit, "V1", "0")
    with pytest.raises(NetlistError, match="unknown node"):
        small_signal_gain(circuit, "V1", "nope")
    assert small_signal_gain(circuit, "V1", "b") == pytest.approx(0.5, rel=1e-9)


def test_small_signal_gain_from_a_current_source_is_a_transresistance():
    circuit = parse_netlist("I1 0 a 1m\nR1 a 0 2k")
    assert small_signal_gain(circuit, "I1", "a") == pytest.approx(2000.0, rel=1e-9)
