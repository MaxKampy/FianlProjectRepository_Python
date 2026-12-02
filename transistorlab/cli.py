"""Command-line interface: ``transistorlab circuit.cir [--csv] [--plot] [--outdir DIR]``."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from .analysis import (
    OperatingPoint,
    SweepResult,
    TransientResult,
    dc_sweep,
    operating_point,
    small_signal_gain,
    sweep_values,
    transient,
)
from .circuit import Circuit
from .errors import TransistorLabError
from .parser import parse_file


def format_operating_point(op: OperatingPoint) -> str:
    lines = [f"DC operating point ({op.iterations} Newton iterations)", "", "Node voltages (V):"]
    lines += [f"  {name:<12s} {value: .6e}" for name, value in op.nodes.items()]
    if op.currents:
        lines += ["", "Voltage-source currents (A, flowing + to - through the source):"]
        lines += [f"  {name:<12s} {value: .6e}" for name, value in op.currents.items()]
    if op.devices:
        lines += ["", "Nonlinear devices:"]
        for name, info in op.devices.items():
            details = ", ".join(
                f"{k}={v:.6e}" if isinstance(v, float) else f"{k}={v}"
                for k, v in info.items()
                if k != "type"
            )
            lines.append(f"  {name:<12s} [{info['type']}] {details}")
    return "\n".join(lines)


def write_csv(path: Path, header: list[str], columns: list[np.ndarray]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in zip(*columns):
            writer.writerow([f"{value:.9e}" for value in row])


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_sweep_outputs(results: list[SweepResult], base: Path, csv_on: bool, plot_on: bool) -> list[Path]:
    written: list[Path] = []
    first = results[0]
    family = len(results) > 1
    if csv_on:
        path = base.with_name(base.name + "_dc.csv")
        if family:
            header = [first.source] + [
                f"-I({first.source})@{k}={v:g}" for r in results for k, v in r.fixed.items()
            ]
            columns = [first.values] + [-r.currents[first.source] for r in results]
        else:
            header = [first.source] + [f"V({n})" for n in first.nodes] + [f"I({n})" for n in first.currents]
            columns = [first.values] + list(first.nodes.values()) + list(first.currents.values())
        write_csv(path, header, columns)
        written.append(path)
    if plot_on:
        plt = _pyplot()
        fig, ax = plt.subplots()
        if family:
            for r in results:
                label = ", ".join(f"{k}={v:g} V" for k, v in r.fixed.items())
                ax.plot(r.values, -r.currents[first.source], label=label)
            ax.set_ylabel(f"current supplied by {first.source} (A)")
        else:
            for name, values in first.nodes.items():
                ax.plot(first.values, values, label=f"V({name})")
            ax.set_ylabel("node voltage (V)")
        ax.legend()
        ax.set_xlabel(f"{first.source} (V)")
        ax.set_title("DC sweep")
        ax.grid(True)
        path = base.with_name(base.name + "_dc.png")
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def save_transient_outputs(result: TransientResult, base: Path, csv_on: bool, plot_on: bool) -> list[Path]:
    written: list[Path] = []
    if csv_on:
        path = base.with_name(base.name + "_tran.csv")
        header = ["time"] + [f"V({n})" for n in result.nodes] + [f"I({n})" for n in result.currents]
        columns = [result.time] + list(result.nodes.values()) + list(result.currents.values())
        write_csv(path, header, columns)
        written.append(path)
    if plot_on:
        plt = _pyplot()
        fig, ax = plt.subplots()
        for name, values in result.nodes.items():
            ax.plot(result.time, values, label=f"V({name})")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("node voltage (V)")
        ax.set_title(f"Transient analysis ({result.method})")
        ax.legend()
        ax.grid(True)
        path = base.with_name(base.name + "_tran.png")
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def run_analyses(
    circuit: Circuit,
    base: Path,
    csv_on: bool = False,
    plot_on: bool = False,
    method: str | None = None,
    out=None,
) -> None:
    """Run every analysis requested in the netlist, printing results to ``out`` (default: stdout)."""
    out = out if out is not None else sys.stdout
    analyses = circuit.analyses or [{"type": "op"}]
    for spec in analyses:
        kind = spec["type"]
        if kind == "op":
            print(format_operating_point(operating_point(circuit)), file=out)
        elif kind == "tf":
            gain = small_signal_gain(circuit, spec["source"], spec["output"])
            print(f"Small-signal gain V({spec['output']})/{spec['source'].upper()} = {gain:.6g}", file=out)
        elif kind == "dc":
            results = [dc_sweep(circuit, spec["source"], spec["start"], spec["stop"], spec["step"])]
            if "source2" in spec:
                results = [
                    dc_sweep(circuit, spec["source"], spec["start"], spec["stop"], spec["step"],
                             fixed={spec["source2"]: value})
                    for value in sweep_values(spec["start2"], spec["stop2"], spec["step2"])
                ]
            total = sum(r.iterations for r in results)
            print(f"DC sweep of {results[0].source}: {len(results[0].values)} points x {len(results)} "
                  f"curve(s), {total} Newton iterations", file=out)
            for path in save_sweep_outputs(results, base, csv_on, plot_on):
                print(f"  wrote {path}", file=out)
        elif kind == "tran":
            result = transient(circuit, spec["tstep"], spec["tstop"], method or spec["method"])
            print(f"Transient analysis ({result.method}): {len(result.time)} time points, "
                  f"{result.iterations} Newton iterations", file=out)
            for path in save_transient_outputs(result, base, csv_on, plot_on):
                print(f"  wrote {path}", file=out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transistorlab",
        description="Simulate a transistor circuit described in a SPICE-style netlist.",
    )
    parser.add_argument("netlist", help="path to the netlist file (.cir)")
    parser.add_argument("--csv", action="store_true", help="save .dc/.tran results as CSV files")
    parser.add_argument("--plot", action="store_true", help="save .dc/.tran results as PNG plots")
    parser.add_argument("--outdir", default=".", help="directory for output files (default: current)")
    parser.add_argument("--method", choices=["be", "trap"], help="override the transient integration method")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        circuit = parse_file(args.netlist)
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        if (args.csv or args.plot) and not any(a["type"] in ("dc", "tran") for a in circuit.analyses):
            print("note: --csv/--plot only apply to .dc and .tran analyses", file=sys.stderr)
        run_analyses(circuit, outdir / Path(args.netlist).stem, args.csv, args.plot, args.method)
    except TransistorLabError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
