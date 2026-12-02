"""Requirements 6 and 7: transient accuracy and order of convergence."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from transistorlab import parse_netlist, transient

R, C, V = 1e3, 1e-6, 5.0
TAU = R * C


def rc_circuit(rise):
    return parse_netlist(
        f"V1 in 0 PULSE(0 {V} 0 {rise} {rise} 1 0)\nR1 in out {R}\nC1 out 0 {C}\n"
    )


def rc_exact(t, rise):
    """Exact response to a linear ramp of duration ``rise`` that then holds at V."""
    t = np.asarray(t)
    ramp = (V / rise) * (t - TAU * (1.0 - np.exp(-t / TAU)))
    v_end = (V / rise) * (rise - TAU * (1.0 - np.exp(-rise / TAU)))
    hold = V + (v_end - V) * np.exp(-(t - rise) / TAU)
    return np.where(t <= rise, ramp, hold)


def max_error(method, h, rise):
    result = transient(rc_circuit(rise), h, 5 * TAU, method)
    return np.max(np.abs(result.nodes["out"] - rc_exact(result.time, rise)))


def test_trapezoidal_rc_step_response_within_one_percent():
    rise, h = TAU / 10, TAU / 50
    assert max_error("trap", h, rise) / V < 0.01


def test_rc_response_settles_to_the_source_voltage():
    result = transient(rc_circuit(TAU / 10), TAU / 50, 10 * TAU, "trap")
    assert result.nodes["out"][-1] == pytest.approx(V, rel=1e-3)
    assert result.nodes["out"][0] == pytest.approx(0.0, abs=1e-12)


def observed_order(method):
    rise = TAU
    hs = [TAU / 10, TAU / 20, TAU / 40, TAU / 80]
    errors = [max_error(method, h, rise) for h in hs]
    return [float(np.log2(errors[k] / errors[k + 1])) for k in range(len(hs) - 1)]


def test_backward_euler_is_first_order():
    assert observed_order("be")[-1] == pytest.approx(1.0, abs=0.2)


def test_trapezoidal_is_second_order():
    assert observed_order("trap")[-1] == pytest.approx(2.0, abs=0.2)


def test_halving_step_reduces_error_by_expected_factors():
    be = [max_error("be", h, TAU) for h in (TAU / 40, TAU / 80)]
    trap = [max_error("trap", h, TAU) for h in (TAU / 40, TAU / 80)]
    assert be[0] / be[1] == pytest.approx(2.0, rel=0.15)
    assert trap[0] / trap[1] == pytest.approx(4.0, rel=0.15)


def test_trapezoidal_more_accurate_than_backward_euler():
    h = TAU / 20
    assert max_error("trap", h, TAU) < max_error("be", h, TAU) / 5


def test_source_current_obeys_kirchhoff_at_every_time_point():
    # The source current must equal the resistor current (vin - vout)/R at all times.
    result = transient(rc_circuit(TAU), TAU / 80, 3 * TAU, "trap")
    resistor_current = (result.nodes["in"] - result.nodes["out"]) / R
    assert np.allclose(-result.currents["V1"], resistor_current, rtol=1e-9, atol=1e-15)


# -- CMOS inverter driving a load capacitor ---------------------------------
VDD, VTN, VTP = 3.3, 0.7, 0.7
KPN, KPP, LAM = 100e-6, 40e-6, 0.02
WN, WP, L, CL = 10e-6, 20e-6, 1e-6, 1e-12
TD, TR = 1e-9, 0.2e-9


def inverter_circuit():
    return parse_netlist(
        f"VDD vdd 0 {VDD}\nVIN in 0 PULSE(0 {VDD} {TD} {TR} {TR} 50n 0)\n"
        f"MP out in vdd pm W={WP} L={L}\nMN out in 0 nm W={WN} L={L}\nCL out 0 {CL}\n"
        f".model nm NMOS (VTO={VTN} KP={KPN} LAMBDA={LAM})\n"
        f".model pm PMOS (VTO=-{VTP} KP={KPP} LAMBDA={LAM})\n"
    )


def square_law(vgs, vds, vth, beta):
    vov = vgs - vth
    if vov <= 0 or vds <= 0:
        return 0.0
    if vds < vov:
        return beta * (vov * vds - 0.5 * vds**2) * (1 + LAM * vds)
    return 0.5 * beta * vov**2 * (1 + LAM * vds)


def vin_of_t(t):
    return float(np.clip((t - TD) / TR, 0.0, 1.0) * VDD)


def reference_delay():
    """Independent solution of C dVout/dt = Ip - In using SciPy's implicit Radau solver."""
    bn, bp = KPN * WN / L, KPP * WP / L

    def rhs(t, y):
        vin, vout = vin_of_t(t), y[0]
        i_n = square_law(vin, vout, VTN, bn)
        i_p = square_law(VDD - vin, VDD - vout, VTP, bp)
        return [(i_p - i_n) / CL]

    sol = solve_ivp(rhs, (0.0, 8e-9), [VDD], method="Radau", rtol=1e-10, atol=1e-12,
                    dense_output=True, max_step=5e-12)
    t50 = brentq(lambda t: sol.sol(t)[0] - VDD / 2, TD, 8e-9, xtol=1e-16)
    return t50 - (TD + TR / 2)


def simulated_delay(method="trap", h=2e-12):
    result = transient(inverter_circuit(), h, 8e-9, method)
    out, t = result.nodes["out"], result.time
    k = np.where((out[:-1] - VDD / 2) * (out[1:] - VDD / 2) < 0)[0][0]
    t50 = t[k] + (t[k + 1] - t[k]) * (out[k] - VDD / 2) / (out[k] - out[k + 1])
    return t50 - (TD + TR / 2)


def test_inverter_propagation_delay_matches_independent_ode_solution():
    reference = reference_delay()
    simulated = simulated_delay()
    assert 0.1e-9 < reference < 3e-9           # a sensible, nonzero delay
    assert abs(simulated - reference) / reference < 0.02


def test_inverter_output_swings_rail_to_rail():
    result = transient(inverter_circuit(), 5e-12, 8e-9, "trap")
    assert result.nodes["out"][0] == pytest.approx(VDD, abs=1e-6)
    assert result.nodes["out"][-1] < 0.01
