import pytest

from transistorlab import NetlistError, parse_file, parse_netlist
from transistorlab.elements import Pulse, Sine


def test_comments_continuations_and_case():
    circuit = parse_netlist(
        "* title comment\nV1 in 0 5 ; inline comment\nr1 IN out\n+ 1k\nR2 out 0 1k\n.END\nR3 x y 1k\n"
    )
    assert set(circuit.elements) == {"V1", "R1", "R2"}        # .END stops parsing
    assert circuit.elements["R1"].resistance == 1000.0


def test_model_parameters_and_defaults():
    circuit = parse_netlist("V1 a 0 1\nR1 a b 1k\nD1 b 0 dm\n.model dm D (IS=2e-14 N=1.5)\n")
    assert circuit.models["dm"].params == {"IS": 2e-14, "N": 1.5}


def test_models_may_be_declared_after_use():
    circuit = parse_netlist("V1 a 0 1\nR1 a b 1k\nD1 b 0 dm\n.model dm D\n")
    assert circuit.elements["D1"].model.name == "dm"


def test_mosfet_with_bulk_terminal_is_accepted():
    circuit = parse_netlist(
        "V1 d 0 1\nV2 g 0 2\nM1 d g 0 0 nm W=10u L=1u\n.model nm NMOS (VTO=0.5)\n"
    )
    assert circuit.elements["M1"].nodes == ["d", "g", "0"]


def test_waveform_sources():
    circuit = parse_netlist(
        "V1 a 0 PULSE(0 5 1n 1n 1n 5n 20n)\nV2 b 0 SIN(1 2 1k)\nV3 c 0 DC 3\n"
        "R1 a b 1k\nR2 b c 1k\nR3 c 0 1k\n"
    )
    pulse, sine = circuit.elements["V1"].waveform, circuit.elements["V2"].waveform
    assert isinstance(pulse, Pulse) and isinstance(sine, Sine)
    assert circuit.elements["V3"].waveform.value(None) == 3.0


def test_pulse_shape():
    p = Pulse(0, 5, td=1e-9, tr=1e-9, tf=2e-9, pw=4e-9, per=20e-9)
    assert p.value(None) == 0 and p.value(0.5e-9) == 0
    assert p.value(1.5e-9) == pytest.approx(2.5)
    assert p.value(4e-9) == 5
    assert p.value(7e-9) == pytest.approx(2.5)          # halfway down the fall
    assert p.value(10e-9) == 0
    assert p.value(21.5e-9) == pytest.approx(2.5)       # second period


def test_sine_shape():
    s = Sine(1.0, 2.0, 1e3, td=1e-3)
    assert s.value(None) == 1.0 and s.value(0.5e-3) == 1.0
    assert s.value(1e-3 + 0.25e-3) == pytest.approx(3.0)


def test_analysis_directives_are_recorded():
    circuit = parse_netlist(
        "V1 a 0 1\nV2 c 0 0\nR1 a b 1k\nR2 b 0 1k\nR3 c 0 1k\n.op\n.dc V1 0 5 0.5\n"
        ".dc V1 0 1 0.5 V2 0 1 1\n.tran 1u 1m be\n.tran 1u 1m\n.tf V(b) V1\n.tf b V1\n"
    )
    kinds = [a["type"] for a in circuit.analyses]
    assert kinds == ["op", "dc", "dc", "tran", "tran", "tf", "tf"]
    assert circuit.analyses[2]["source2"] == "V2"
    assert circuit.analyses[3]["method"] == "be" and circuit.analyses[4]["method"] == "trap"
    assert circuit.analyses[5]["output"] == "b" and circuit.analyses[6]["output"] == "b"


def test_parse_file_roundtrip_and_missing_file(tmp_path):
    path = tmp_path / "ok.cir"
    path.write_text("V1 a 0 1\nR1 a 0 1k\n")
    assert "R1" in parse_file(path).elements
    with pytest.raises(NetlistError, match="cannot read"):
        parse_file(tmp_path / "missing.cir")


def test_circuit_node_lookup():
    circuit = parse_netlist("V1 a 0 1\nR1 a 0 1k")
    assert circuit.node("0") == -1 and circuit.node("GND") == -1
    assert circuit.node("A") == 0
