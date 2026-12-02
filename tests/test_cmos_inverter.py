"""Requirement 5: CMOS inverter voltage transfer curve."""
import numpy as np
import pytest

from transistorlab import dc_sweep, parse_netlist

VDD, VTN, VTP = 3.3, 0.7, 0.7
KPN, KPP = 100e-6, 40e-6
WN, WP, L = 10e-6, 20e-6, 1e-6


def inverter(lam=0.0):
    return parse_netlist(
        f"VDD vdd 0 {VDD}\nVIN in 0 0\n"
        f"MP out in vdd pm W={WP} L={L}\nMN out in 0 nm W={WN} L={L}\n"
        f".model nm NMOS (VTO={VTN} KP={KPN} LAMBDA={lam})\n"
        f".model pm PMOS (VTO=-{VTP} KP={KPP} LAMBDA={lam})\n"
    )


def analytic_switching_threshold():
    """Square-law result with both devices saturated (lambda = 0)."""
    r = np.sqrt((KPP * WP / L) / (KPN * WN / L))
    return (VTN + r * (VDD - VTP)) / (1.0 + r)


def switching_threshold(sweep):
    diff = sweep.nodes["out"] - sweep.values
    k = np.where(diff[:-1] * diff[1:] < 0)[0][0]
    return sweep.values[k] + (sweep.values[k + 1] - sweep.values[k]) * diff[k] / (diff[k] - diff[k + 1])


@pytest.mark.parametrize("lam", [0.0, 0.02])
def test_logic_levels(lam):
    sweep = dc_sweep(inverter(lam), "VIN", 0.0, VDD, 0.01)
    assert sweep.nodes["out"][0] > 0.95 * VDD
    assert sweep.nodes["out"][-1] < 0.05 * VDD


def test_switching_threshold_matches_square_law_within_two_percent():
    sweep = dc_sweep(inverter(0.0), "VIN", 0.0, VDD, 0.005)
    vm, vm_ref = switching_threshold(sweep), analytic_switching_threshold()
    assert abs(vm - vm_ref) / vm_ref < 0.02


def test_transfer_curve_is_monotonically_decreasing():
    sweep = dc_sweep(inverter(0.02), "VIN", 0.0, VDD, 0.01)
    assert (np.diff(sweep.nodes["out"]) <= 1e-9).all()


def test_transfer_curve_is_steepest_near_threshold():
    sweep = dc_sweep(inverter(0.02), "VIN", 0.0, VDD, 0.01)
    gain = np.diff(sweep.nodes["out"]) / np.diff(sweep.values)
    steepest = sweep.values[np.argmin(gain)]
    assert abs(steepest - analytic_switching_threshold()) < 0.15
    assert gain.min() < -10            # an inverter has large small-signal gain at VM
