"""TransistorLab: a small DC and transient simulator for transistor circuits."""
from .analysis import (
    OperatingPoint,
    SweepResult,
    TransientResult,
    dc_sweep,
    operating_point,
    small_signal_gain,
    transient,
)
from .circuit import Circuit
from .errors import (
    ConvergenceError,
    NetlistError,
    SimulationError,
    SingularCircuitError,
    TransistorLabError,
)
from .parser import parse_file, parse_netlist

__version__ = "0.1.0"

__all__ = [
    "Circuit",
    "ConvergenceError",
    "NetlistError",
    "OperatingPoint",
    "SimulationError",
    "SingularCircuitError",
    "SweepResult",
    "TransientResult",
    "TransistorLabError",
    "dc_sweep",
    "operating_point",
    "parse_file",
    "parse_netlist",
    "small_signal_gain",
    "transient",
]
