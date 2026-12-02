"""Exception types raised by TransistorLab."""


class TransistorLabError(Exception):
    """Base class for all TransistorLab errors."""


class NetlistError(TransistorLabError, ValueError):
    """The netlist is malformed or describes an invalid circuit."""


class SimulationError(TransistorLabError, RuntimeError):
    """The simulation could not be completed."""


class ConvergenceError(SimulationError):
    """Newton-Raphson failed to converge."""


class SingularCircuitError(SimulationError):
    """The circuit equations are singular (e.g. a loop of voltage sources)."""
