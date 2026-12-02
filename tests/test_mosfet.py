"""Requirement 3: MOSFET Level-1 accuracy and operating-region reporting."""
import pytest
from scipy.optimize import brentq

from transistorlab import dc_sweep, operating_point, parse_netlist

VTO, KP, LAM, W, L = 0.7, 110e-6, 0.04, 20e-6, 2e-6
BETA = KP * W / L
NMODEL = f".model n NMOS (VTO={VTO} KP={KP} LAMBDA={LAM})"
PMODEL = f".model p PMOS (VTO=-{VTO} KP={KP} LAMBDA={LAM})"


def level1(vgs, vds):
    """Independent implementation of the square-law equations (vds >= 0 or reverse)."""
    if vds < 0:
        return -level1(vgs - vds, -vds)
    vov = vgs - VTO
    if vov <= 0:
        return 0.0
    if vds < vov:
        return BETA * (vov * vds - 0.5 * vds**2) * (1 + LAM * vds)
    return 0.5 * BETA * vov**2 * (1 + LAM * vds)


# (vgs, vds): cutoff, triode and saturation points
POINTS = [
    (0.0, 1.0), (0.5, 3.0), (0.7, 2.0),
    (1.0, 0.05), (1.5, 0.2), (2.0, 0.5), (3.0, 1.0), (3.3, 2.0),
    (1.0, 0.3), (1.0, 1.5), (1.5, 3.3), (2.0, 5.0), (3.0, 3.3), (2.5, 4.0),
]


@pytest.mark.parametrize("vgs, vds", POINTS)
def test_nmos_drain_current_matches_square_law(vgs, vds):
    circuit = parse_netlist(f"VG g 0 {vgs}\nVD d 0 {vds}\nM1 d g 0 n W={W} L={L}\n{NMODEL}")
    op = operating_point(circuit)
    expected = level1(vgs, vds)
    assert -op.currents["VD"] == pytest.approx(expected, rel=1e-6, abs=1e-10)
    assert op.devices["M1"]["id"] == pytest.approx(expected, rel=1e-9, abs=1e-18)
    assert op.currents["VG"] == pytest.approx(0.0, abs=1e-15)       # insulated gate


@pytest.mark.parametrize(
    "vgs, vds, region",
    [
        (0.0, 1.0, "cutoff"), (0.5, 3.0, "cutoff"), (0.7, 2.0, "cutoff"),
        (1.5, 0.2, "triode"), (3.0, 1.0, "triode"), (2.0, 0.5, "triode"),
        (1.0, 1.5, "saturation"), (2.0, 5.0, "saturation"), (1.5, 0.8, "saturation"),
    ],
)
def test_nmos_region_reporting(vgs, vds, region):
    circuit = parse_netlist(f"VG g 0 {vgs}\nVD d 0 {vds}\nM1 d g 0 n W={W} L={L}\n{NMODEL}")
    assert operating_point(circuit).devices["M1"]["region"] == region


@pytest.mark.parametrize("vsg, vsd", [(1.5, 0.2), (2.5, 2.5), (3.3, 0.1), (1.0, 3.0), (0.5, 1.0)])
def test_pmos_mirrors_nmos(vsg, vsd):
    vdd = 3.3
    circuit = parse_netlist(
        f"VS s 0 {vdd}\nVG g 0 {vdd - vsg}\nVD d 0 {vdd - vsd}\nM1 d g s p W={W} L={L}\n{PMODEL}"
    )
    info = operating_point(circuit).devices["M1"]
    assert info["id"] == pytest.approx(-level1(vsg, vsd), rel=1e-9, abs=1e-18)


def test_reverse_conduction_swaps_drain_and_source():
    circuit = parse_netlist(f"VG g 0 2\nVD d 0 -1\nM1 d g 0 n W={W} L={L}\n{NMODEL}")
    op = operating_point(circuit)
    assert op.devices["M1"]["id"] == pytest.approx(level1(2.0, -1.0), rel=1e-9)
    assert op.devices["M1"]["id"] < 0


def test_resistor_loaded_common_source():
    # Saturated NMOS with a drain resistor: solve Vd = Vdd - Rd*Id(Vgs, Vd) independently.
    vdd, vgs, rd = 5.0, 1.5, 10e3
    expected_vd = brentq(lambda v: vdd - rd * level1(vgs, v) - v, 0.0, vdd, xtol=1e-14)
    circuit = parse_netlist(f"VDD vdd 0 {vdd}\nVG g 0 {vgs}\nRD vdd d {rd}\nM1 d g 0 n W={W} L={L}\n{NMODEL}")
    op = operating_point(circuit)
    assert op.nodes["d"] == pytest.approx(expected_vd, rel=1e-6)
    assert op.devices["M1"]["region"] == "saturation"


def test_output_characteristic_family_is_monotone():
    circuit = parse_netlist(f"VG g 0 1.5\nVD d 0 0\nM1 d g 0 n W={W} L={L}\n{NMODEL}")
    low = -dc_sweep(circuit, "VD", 0, 5, 0.1, fixed={"VG": 1.5}).currents["VD"]
    high = -dc_sweep(circuit, "VD", 0, 5, 0.1, fixed={"VG": 2.5}).currents["VD"]
    assert (high >= low - 1e-12).all()
    assert (low[1:] >= low[:-1] - 1e-12).all()
