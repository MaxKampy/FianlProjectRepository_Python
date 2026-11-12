"""Netlist parser.

Supported syntax (case-insensitive)::

    * comment line                    ; inline comment
    R1 a b 1k                         resistor
    C1 a b 10p                        capacitor
    V1 a b 5                          DC voltage source (also: V1 a b DC 5)
    V1 a b PULSE(v1 v2 td tr tf pw [per])
    V1 a b SIN(offset amplitude freq [td])
    I1 a b 1m                         current source (+ node a, - node b)
    D1 anode cathode dmodel
    Q1 collector base emitter bjtmodel
    M1 drain gate source [bulk] mosmodel W=10u L=1u
    .model name TYPE (PARAM=value ...)    TYPE: D, NPN, PNP, NMOS, PMOS
    .op
    .dc SRC start stop step [SRC2 start2 stop2 step2]
    .tran tstep tstop [be|trap]
    .tf out SRC
    .end

A line starting with ``+`` continues the previous line.  Node ``0`` (or ``gnd``) is ground.
"""
from __future__ import annotations

import re
from pathlib import Path

from .circuit import Circuit
from .elements import (
    BJT,
    DC,
    MOSFET,
    Capacitor,
    CurrentSource,
    Diode,
    Model,
    Pulse,
    Resistor,
    Sine,
    VoltageSource,
    make_model,
)
from .errors import NetlistError
from .units import parse_value


def _logical_lines(text: str) -> list[tuple[int, str]]:
    lines: list[tuple[int, str]] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split(";")[0].strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+"):
            if not lines:
                raise NetlistError(f"line {number}: continuation line with nothing to continue")
            first, previous = lines[-1]
            lines[-1] = (first, previous + " " + line[1:].strip())
        else:
            lines.append((number, line))
    return lines


def _tokens(line: str) -> list[str]:
    line = re.sub(r"[(),]", " ", line)
    line = re.sub(r"\s*=\s*", "=", line)
    return line.split()


def _split_params(tokens: list[str]) -> tuple[list[str], dict[str, float]]:
    """Separate positional tokens from ``KEY=value`` tokens."""
    positional, params = [], {}
    for token in tokens:
        if "=" in token:
            key, _, value = token.partition("=")
            if not key or not value:
                raise NetlistError(f"malformed parameter '{token}'")
            params[key.upper()] = parse_value(value)
        else:
            positional.append(token)
    return positional, params


def _expect(tokens: list[str], count: int, usage: str) -> None:
    if len(tokens) < count:
        raise NetlistError(f"too few fields for {tokens[0]}; expected: {usage}")


def _waveform(name: str, rest: list[str]):
    if not rest:
        raise NetlistError(f"source {name} has no value")
    head = rest[0].upper()
    if head == "DC":
        rest = rest[1:]
        if not rest:
            raise NetlistError(f"source {name} has no value after DC")
        return DC(parse_value(rest[0]))
    if head == "PULSE":
        values = [parse_value(t) for t in rest[1:]]
        if len(values) < 6:
            raise NetlistError(f"{name}: PULSE needs v1 v2 td tr tf pw [per]")
        return Pulse(*values[:7])
    if head == "SIN":
        values = [parse_value(t) for t in rest[1:]]
        if len(values) < 3:
            raise NetlistError(f"{name}: SIN needs offset amplitude freq [td]")
        return Sine(*values[:4])
    return DC(parse_value(rest[0]))


def _lookup_model(models: dict[str, Model], name: str, element: str) -> Model:
    try:
        return models[name.lower()]
    except KeyError:
        raise NetlistError(f"{element} refers to unknown model '{name}'") from None


def _parse_element(tokens: list[str], circuit: Circuit, models: dict[str, Model]) -> None:
    name = tokens[0]
    letter = name[0].upper()
    if letter in "RC":
        _expect(tokens, 4, f"{name} node1 node2 value")
        cls = Resistor if letter == "R" else Capacitor
        circuit.add(cls(name, tokens[1], tokens[2], parse_value(tokens[3])))
    elif letter in "VI":
        _expect(tokens, 4, f"{name} node+ node- value")
        cls = VoltageSource if letter == "V" else CurrentSource
        circuit.add(cls(name, tokens[1], tokens[2], _waveform(name, tokens[3:])))
    elif letter == "D":
        _expect(tokens, 4, f"{name} anode cathode model")
        circuit.add(Diode(name, tokens[1], tokens[2], _lookup_model(models, tokens[3], name)))
    elif letter == "Q":
        _expect(tokens, 5, f"{name} collector base emitter model")
        circuit.add(BJT(name, tokens[1], tokens[2], tokens[3], _lookup_model(models, tokens[4], name)))
    elif letter == "M":
        positional, params = _split_params(tokens)
        _expect(positional, 5, f"{name} drain gate source model [W=.. L=..]")
        model_pos = 4
        if len(positional) > 5 and positional[4].lower() not in models:
            model_pos = 5                     # a bulk terminal was given; it is ignored
        model = _lookup_model(models, positional[model_pos], name)
        extra = set(params) - {"W", "L"}
        if extra:
            raise NetlistError(f"{name}: unknown parameter(s) {', '.join(sorted(extra))} (allowed: W, L)")
        circuit.add(
            MOSFET(name, positional[1], positional[2], positional[3], model,
                   params.get("W", 1e-4), params.get("L", 1e-4))
        )
    else:
        raise NetlistError(f"unknown element type '{name}' (supported first letters: R C V I D Q M)")


def _parse_directive(tokens: list[str], circuit: Circuit) -> None:
    head = tokens[0].lower()
    if head == ".op":
        circuit.analyses.append({"type": "op"})
    elif head == ".dc":
        if len(tokens) not in (5, 9):
            raise NetlistError(".dc needs: source start stop step [source2 start2 stop2 step2]")
        entry = {
            "type": "dc",
            "source": tokens[1],
            "start": parse_value(tokens[2]),
            "stop": parse_value(tokens[3]),
            "step": parse_value(tokens[4]),
        }
        if len(tokens) == 9:
            entry["source2"] = tokens[5]
            entry["start2"] = parse_value(tokens[6])
            entry["stop2"] = parse_value(tokens[7])
            entry["step2"] = parse_value(tokens[8])
        circuit.analyses.append(entry)
    elif head == ".tran":
        if len(tokens) not in (3, 4):
            raise NetlistError(".tran needs: tstep tstop [be|trap]")
        method = tokens[3].lower() if len(tokens) == 4 else "trap"
        if method not in ("be", "trap"):
            raise NetlistError(f".tran method must be 'be' or 'trap', not '{tokens[3]}'")
        circuit.analyses.append(
            {"type": "tran", "tstep": parse_value(tokens[1]), "tstop": parse_value(tokens[2]), "method": method}
        )
    elif head == ".tf":
        args = tokens[1:]
        if args and args[0].lower() == "v":       # allow the SPICE form  .tf V(out) Vin
            args = args[1:]
        if len(args) != 2:
            raise NetlistError(".tf needs: output_node source   (e.g. .tf out Vin)")
        circuit.analyses.append({"type": "tf", "output": args[0], "source": args[1]})
    else:
        raise NetlistError(f"unknown directive '{tokens[0]}'")


def parse_netlist(text: str) -> Circuit:
    """Parse netlist text into a validated :class:`Circuit`."""
    circuit = Circuit()
    models: dict[str, Model] = {}
    body: list[tuple[int, list[str]]] = []
    for number, line in _logical_lines(text):
        tokens = _tokens(line)
        if not tokens:
            continue
        if tokens[0].lower() == ".end":
            break
        if tokens[0].lower() == ".model":
            try:
                if len(tokens) < 3:
                    raise NetlistError(".model needs: name type [parameters]")
                positional, params = _split_params(tokens[3:])
                if positional:
                    raise NetlistError(f"unexpected '{positional[0]}' in .model (use PARAM=value)")
                model = make_model(tokens[1], tokens[2], params)
            except NetlistError as exc:
                raise NetlistError(f"line {number}: {exc}") from None
            models[model.name] = model
            circuit.add_model(model)
        else:
            body.append((number, tokens))
    for number, tokens in body:
        try:
            if tokens[0].startswith("."):
                _parse_directive(tokens, circuit)
            else:
                _parse_element(tokens, circuit, models)
        except NetlistError as exc:
            raise NetlistError(f"line {number}: {exc}") from None
    circuit.finalize()
    return circuit


def parse_file(path: str | Path) -> Circuit:
    """Parse a netlist file."""
    try:
        text = Path(path).read_text()
    except OSError as exc:
        raise NetlistError(f"cannot read netlist '{path}': {exc.strerror}") from None
    return parse_netlist(text)
