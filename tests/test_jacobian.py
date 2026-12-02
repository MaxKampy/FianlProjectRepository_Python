"""The analytic Jacobian of every nonlinear device must match finite differences of F."""
import numpy as np
import pytest

from transistorlab import parse_netlist
from transistorlab.elements import Context

NETLISTS = {
    "diode": "V1 a 0 1\nD1 a b d\nR1 b 0 1k\n.model d D (IS=1e-14 N=1.2)",
    "npn": "V1 c 0 5\nV2 b 0 0.6\nQ1 c b e q\nR1 e 0 100\n.model q NPN (IS=1e-15 BF=120 BR=3)",
    "pnp": "V1 e 0 5\nV2 b 0 4.4\nQ1 c b e q\nR1 c 0 1k\n.model q PNP (IS=1e-15 BF=80 BR=2)",
    "nmos": "V1 d 0 3\nV2 g 0 2\nM1 d g s n W=10u L=1u\nR1 s 0 100\n.model n NMOS (VTO=0.7 KP=100u LAMBDA=0.05)",
    "pmos": "V1 s 0 3\nV2 g 0 1\nM1 d g s p W=10u L=1u\nR1 d 0 1k\n.model p PMOS (VTO=-0.7 KP=50u LAMBDA=0.05)",
}


def finite_difference_jacobian(circuit, x, ctx, step=1e-6):
    J_fd = np.zeros((circuit.size, circuit.size))
    for j in range(circuit.size):
        e = np.zeros(circuit.size)
        e[j] = step
        J_fd[:, j] = (circuit.assemble(x + e, ctx)[0] - circuit.assemble(x - e, ctx)[0]) / (2 * step)
    return J_fd


@pytest.mark.parametrize("name", NETLISTS)
def test_jacobian_matches_finite_differences(name):
    circuit = parse_netlist(NETLISTS[name])
    rng = np.random.default_rng(1)
    ctx = Context()
    for _ in range(40):
        if name in ("npn", "pnp"):
            x = rng.uniform(0.0, 0.75, circuit.size)       # keep exponentials moderate
        else:
            x = rng.uniform(-0.2, 1.0, circuit.size) * rng.choice([0.7, 3.0, 6.0])
        _, J = circuit.assemble(x, ctx)
        scale = np.abs(J).max() + 1e-12
        assert np.abs(J - finite_difference_jacobian(circuit, x, ctx)).max() <= 1e-5 * scale


def test_mosfet_reverse_mode_jacobian():
    # drain below source forces the swapped (reverse) evaluation path
    circuit = parse_netlist(
        "V1 d 0 -1\nV2 g 0 2\nM1 d g 0 n W=10u L=1u\n.model n NMOS (VTO=0.7 KP=100u LAMBDA=0.05)"
    )
    ctx = Context()
    x = np.array([-1.0, 2.0, 0.0, 0.0])
    _, J = circuit.assemble(x, ctx)
    assert np.abs(J - finite_difference_jacobian(circuit, x, ctx)).max() <= 1e-5 * np.abs(J).max()
