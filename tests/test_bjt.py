"""Requirement 2: BJT (Ebers-Moll) accuracy and operating-region reporting."""
import numpy as np
import pytest

from transistorlab import dc_sweep, operating_point, parse_netlist, small_signal_gain

VT = 0.025852
IS, BF, BR = 1e-15, 150.0, 2.0
MODEL = f".model q NPN (IS={IS} BF={BF} BR={BR})"


def em_currents(vbe, vbc):
    """Independent evaluation of the Ebers-Moll equations."""
    ef, er = np.exp(vbe / VT), np.exp(vbc / VT)
    ic = IS * ((ef - er) - (er - 1.0) / BR)
    ib = IS / BF * (ef - 1.0) + IS / BR * (er - 1.0)
    return ic, ib


# (vbe, vce): forward active, saturation, cutoff, reverse active
BIAS_POINTS = [
    (0.55, 1.0), (0.60, 2.0), (0.62, 5.0), (0.65, 3.0), (0.68, 8.0), (0.70, 10.0),
    (0.72, 6.0), (0.70, 0.10), (0.65, 0.05), (0.60, 0.02), (0.20, 5.0), (0.30, 3.0),
    (0.0, -0.7), (0.10, -0.65),
]


@pytest.mark.parametrize("vbe, vce", BIAS_POINTS)
def test_collector_and_base_current_match_ebers_moll(vbe, vce):
    circuit = parse_netlist(f"VBE b 0 {vbe}\nVCE c 0 {vce}\nQ1 c b 0 q\n{MODEL}")
    op = operating_point(circuit)
    ic_ref, ib_ref = em_currents(vbe, vbe - vce)
    # The supplies are the only path for terminal currents: Ic = -I(VCE), Ib = -I(VBE).
    assert -op.currents["VCE"] == pytest.approx(ic_ref, rel=1e-6, abs=1e-10)
    assert -op.currents["VBE"] == pytest.approx(ib_ref, rel=1e-6, abs=1e-10)
    q = op.devices["Q1"]
    assert q["ic"] == pytest.approx(ic_ref, rel=1e-9, abs=1e-18)
    assert q["ib"] == pytest.approx(ib_ref, rel=1e-9, abs=1e-18)


@pytest.mark.parametrize(
    "vbe, vce, region",
    [
        (0.65, 5.0, "forward active"),
        (0.60, 2.0, "forward active"),
        (0.72, 0.05, "saturation"),
        (0.70, 0.10, "saturation"),
        (0.0, 5.0, "cutoff"),
        (0.30, 5.0, "cutoff"),
        (0.0, -0.7, "reverse active"),
    ],
)
def test_operating_region(vbe, vce, region):
    circuit = parse_netlist(f"VBE b 0 {vbe}\nVCE c 0 {vce}\nQ1 c b 0 q\n{MODEL}")
    assert operating_point(circuit).devices["Q1"]["region"] == region


def test_forward_active_current_gain_is_beta():
    circuit = parse_netlist(f"VBE b 0 0.65\nVCE c 0 5\nQ1 c b 0 q\n{MODEL}")
    q = operating_point(circuit).devices["Q1"]
    assert q["ic"] / q["ib"] == pytest.approx(BF, rel=1e-3)
    assert q["ie"] == pytest.approx(-(q["ic"] + q["ib"]), rel=1e-12)


def test_pnp_mirrors_npn():
    npn = parse_netlist(f"VBE b 0 0.65\nVCE c 0 5\nQ1 c b 0 q\n{MODEL}")
    pnp = parse_netlist(
        f"VEB e 0 0\nVB b 0 -0.65\nVC c 0 -5\nQ1 c b e q\n.model q PNP (IS={IS} BF={BF} BR={BR})"
    )
    a = operating_point(npn).devices["Q1"]
    b = operating_point(pnp).devices["Q1"]
    assert b["ic"] == pytest.approx(-a["ic"], rel=1e-9)
    assert b["ib"] == pytest.approx(-a["ib"], rel=1e-9)
    assert b["region"] == "forward active"


def test_common_emitter_bias_point_hand_check():
    # Fixed-bias CE stage: Ib = (Vcc - Vbe)/Rb, Ic = BF*Ib, Vc = Vcc - Ic*Rc.
    circuit = parse_netlist(
        "VCC vcc 0 12\nRB vcc b 1meg\nRC vcc c 4.7k\nQ1 c b 0 q\n.model q NPN (IS=1e-14 BF=100 BR=1)"
    )
    op = operating_point(circuit)
    vbe = op.nodes["b"]
    ib = (12 - vbe) / 1e6
    assert op.devices["Q1"]["ib"] == pytest.approx(ib, rel=1e-6)
    assert op.nodes["c"] == pytest.approx(12 - 100 * ib * 4.7e3, rel=1e-3)
    assert op.devices["Q1"]["region"] == "forward active"


def test_common_emitter_small_signal_gain():
    # Vc = Vcc - Rc*Ic(Vin)  =>  dVc/dVin = -Rc * gm,  gm = IS/VT * exp(vbe/VT).
    vin, rc = 0.62, 4.7e3
    circuit = parse_netlist(f"VCC vcc 0 12\nVIN b 0 {vin}\nRC vcc c {rc}\nQ1 c b 0 q\n{MODEL}")
    gm = IS / VT * np.exp(vin / VT)
    assert small_signal_gain(circuit, "VIN", "c") == pytest.approx(-rc * gm, rel=1e-6)


def test_gain_agrees_with_finite_difference_of_dc_sweep():
    circuit = parse_netlist(f"VCC vcc 0 12\nVIN b 0 0.6\nRC vcc c 2k\nQ1 c b 0 q\n{MODEL}")
    gain = small_signal_gain(circuit, "VIN", "c")
    h = 1e-5
    sweep = dc_sweep(circuit, "VIN", 0.6 - h, 0.6 + h, h)
    numeric = (sweep.nodes["c"][2] - sweep.nodes["c"][0]) / (2 * h)
    assert gain == pytest.approx(numeric, rel=1e-4)
