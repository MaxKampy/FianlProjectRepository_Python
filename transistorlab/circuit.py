"""The :class:`Circuit` container: element bookkeeping, validation and MNA assembly."""
from __future__ import annotations

import numpy as np

from .elements import (
    BJT,
    MOSFET,
    Capacitor,
    Context,
    CurrentSource,
    Diode,
    Element,
    Model,
    Resistor,
    VoltageSource,
)
from .errors import NetlistError

GROUND_NAMES = ("0", "gnd")


class Circuit:
    """A collection of elements, models and requested analyses."""

    def __init__(self, title: str = ""):
        self.title = title
        self.elements: dict[str, Element] = {}
        self.models: dict[str, Model] = {}
        self.analyses: list[dict] = []
        self.node_index: dict[str, int] = {}
        self.n_nodes = 0
        self.size = 0
        self._finalized = False

    # -- construction -------------------------------------------------------
    def add(self, element: Element) -> Element:
        if element.name in self.elements:
            raise NetlistError(f"duplicate element name '{element.name}'")
        self.elements[element.name] = element
        self._finalized = False
        return element

    def add_model(self, model: Model) -> None:
        self.models[model.name] = model

    def finalize(self) -> "Circuit":
        """Number the nodes and voltage-source branches and validate the circuit."""
        if self._finalized:
            return self
        if not self.elements:
            raise NetlistError("the circuit has no elements")
        self.node_index = {}
        uses_ground = False
        for element in self.elements.values():
            for node in element.nodes:
                if node in GROUND_NAMES:
                    uses_ground = True
                elif node not in self.node_index:
                    self.node_index[node] = len(self.node_index)
        if not uses_ground:
            raise NetlistError("no ground node: connect at least one element to node 0 (or 'gnd')")
        self.n_nodes = len(self.node_index)
        branch = self.n_nodes
        for element in self.elements.values():
            element.idx = [self.node_index.get(n, -1) for n in element.nodes]
            if isinstance(element, VoltageSource):
                element.branch = branch
                branch += 1
        self.size = branch
        self._check_connectivity()
        self._finalized = True
        return self

    def _check_connectivity(self) -> None:
        """Every node needs a DC path to ground (through R, V, diodes, BJTs, channels)."""
        parent: dict[str, str] = {}

        def find(a: str) -> str:
            parent.setdefault(a, a)
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a: str, b: str) -> None:
            parent[find(a)] = find(b)

        for element in self.elements.values():
            n = ["0" if node in GROUND_NAMES else node for node in element.nodes]
            if isinstance(element, (Resistor, VoltageSource, Diode)):
                union(n[0], n[1])
            elif isinstance(element, BJT):
                union(n[0], n[1])
                union(n[1], n[2])
            elif isinstance(element, MOSFET):
                union(n[0], n[2])            # drain-source channel; the gate is insulated
            elif isinstance(element, (Capacitor, CurrentSource)):
                for node in n:
                    find(node)               # known to exist but not DC-connected
        ground = find("0")
        for node in self.node_index:
            if find(node) != ground:
                raise NetlistError(
                    f"node '{node}' is floating: it has no DC path to ground "
                    "(capacitors, current sources and MOSFET gates do not provide one)"
                )

    # -- queries ------------------------------------------------------------
    @property
    def voltage_sources(self) -> list[VoltageSource]:
        return [e for e in self.elements.values() if isinstance(e, VoltageSource)]

    def source(self, name: str) -> Element:
        """Look up an independent source by name (case-insensitive)."""
        element = self.elements.get(name.upper())
        if not isinstance(element, (VoltageSource, CurrentSource)):
            raise NetlistError(f"'{name}' is not an independent voltage or current source")
        return element

    def node(self, name: str) -> int:
        """Index of a node in the unknown vector (-1 for ground)."""
        name = name.lower()
        if name in GROUND_NAMES:
            return -1
        try:
            return self.node_index[name]
        except KeyError:
            raise NetlistError(f"unknown node '{name}'") from None

    # -- equation assembly ---------------------------------------------------
    def assemble(self, x: np.ndarray, ctx: Context) -> tuple[np.ndarray, np.ndarray]:
        """Return the residual ``F(x)`` and Jacobian ``J(x)``."""
        F = np.zeros(self.size)
        J = np.zeros((self.size, self.size))
        for element in self.elements.values():
            element.stamp(x, ctx, F, J)
        return F, J

    # -- results helpers -----------------------------------------------------
    def node_voltages(self, x: np.ndarray) -> dict[str, float]:
        return {name: float(x[i]) for name, i in self.node_index.items()}

    def source_currents(self, x: np.ndarray) -> dict[str, float]:
        return {vs.name: float(x[vs.branch]) for vs in self.voltage_sources}

    def device_info(self, x: np.ndarray) -> dict[str, dict]:
        info = {}
        for name, element in self.elements.items():
            data = element.info(x)
            if data is not None:
                info[name] = data
        return info

    def init_capacitor_state(self, x: np.ndarray) -> dict[str, tuple[float, float]]:
        """Capacitor (voltage, current) at the DC operating point: current is zero."""
        state = {}
        for name, element in self.elements.items():
            if isinstance(element, Capacitor):
                a, b = element.idx
                va = x[a] if a >= 0 else 0.0
                vb = x[b] if b >= 0 else 0.0
                state[name] = (float(va - vb), 0.0)
        return state

    def update_capacitor_state(self, x: np.ndarray, ctx: Context) -> None:
        new = {
            name: element.next_state(x, ctx)
            for name, element in self.elements.items()
            if isinstance(element, Capacitor)
        }
        ctx.state.update(new)
