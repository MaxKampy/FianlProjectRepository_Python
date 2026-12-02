"""Requirement 4: every benchmark operating point converges in <= 50 iterations, residual < 1e-9."""
import numpy as np
import pytest

from transistorlab import parse_netlist
from transistorlab.elements import Context
from transistorlab.solver import solve_dc

NM = ".model nm NMOS (VTO=0.7 KP=100u LAMBDA=0.02)"
PM = ".model pm PMOS (VTO=-0.7 KP=40u LAMBDA=0.02)"
NPN = ".model q NPN (IS=1e-15 BF=100 BR=1)"
PNP = ".model qp PNP (IS=1e-15 BF=60 BR=1)"

SUITE = {
    "diode_resistor_12V": "V1 a 0 12\nR1 a b 1k\nD1 b 0 d\n.model d D",
    "diode_chain": "V1 a 0 5\nR1 a b 1k\nD1 b c d\nD2 c e d\nD3 e 0 d\n.model d D",
    "bjt_fixed_bias": f"VCC vcc 0 12\nRB vcc b 1meg\nRC vcc c 4.7k\nQ1 c b 0 q\n{NPN}",
    "bjt_voltage_divider_bias": (
        f"VCC vcc 0 12\nR1 vcc b 47k\nR2 b 0 10k\nRC vcc c 2.2k\nRE e 0 1k\nQ1 c b e q\n{NPN}"
    ),
    "bjt_saturated_switch": f"VCC vcc 0 5\nVIN in 0 5\nRB in b 10k\nRC vcc c 1k\nQ1 c b 0 q\n{NPN}",
    "pnp_common_emitter": f"VCC vcc 0 9\nRB b 0 220k\nRC c 0 1k\nQ1 c b vcc qp\n{PNP}",
    "bjt_current_mirror": (
        f"VCC vcc 0 10\nRREF vcc ref 9.3k\nQ1 ref ref 0 q\nQ2 out ref 0 q\nRL vcc out 4.7k\n{NPN}"
    ),
    "nmos_common_source": f"VDD vdd 0 5\nVG g 0 2\nRD vdd d 10k\nM1 d g 0 nm W=20u L=2u\n{NM}",
    "nmos_diode_connected": f"VDD vdd 0 5\nRD vdd d 20k\nM1 d d 0 nm W=20u L=2u\n{NM}",
    "nmos_source_follower": f"VDD vdd 0 5\nVG g 0 3\nM1 vdd g s nm W=20u L=2u\nRS s 0 5k\n{NM}",
    "cmos_inverter_low_in": f"VDD vdd 0 3.3\nVIN in 0 0\nMP out in vdd pm W=20u L=1u\nMN out in 0 nm W=10u L=1u\n{NM}\n{PM}",
    "cmos_inverter_high_in": f"VDD vdd 0 3.3\nVIN in 0 3.3\nMP out in vdd pm W=20u L=1u\nMN out in 0 nm W=10u L=1u\n{NM}\n{PM}",
    "cmos_inverter_midpoint": f"VDD vdd 0 3.3\nVIN in 0 1.6\nMP out in vdd pm W=20u L=1u\nMN out in 0 nm W=10u L=1u\n{NM}\n{PM}",
    "cmos_nand_gate": (
        f"VDD vdd 0 3.3\nVA a 0 3.3\nVB b 0 3.3\nMP1 y a vdd pm W=20u L=1u\nMP2 y b vdd pm W=20u L=1u\n"
        f"MN1 y a x nm W=20u L=1u\nMN2 x b 0 nm W=20u L=1u\n{NM}\n{PM}"
    ),
    "nmos_current_mirror": (
        f"VDD vdd 0 5\nIREF 0 ref 100u\nM1 ref ref 0 nm W=20u L=2u\nM2 out ref 0 nm W=20u L=2u\nRL vdd out 20k\n{NM}"
    ),
}


@pytest.mark.parametrize("name", SUITE)
def test_operating_point_converges_quickly(name):
    circuit = parse_netlist(SUITE[name])
    x, iterations = solve_dc(circuit)
    F, _ = circuit.assemble(x, Context())
    assert np.linalg.norm(F, np.inf) < 1e-9
    assert iterations <= 50, f"{name} needed {iterations} iterations"


def test_suite_has_at_least_eight_circuits():
    assert len(SUITE) >= 8
