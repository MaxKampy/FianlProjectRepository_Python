# TransistorLab

[![tests](https://github.com/<USER>/<REPO>/actions/workflows/tests.yml/badge.svg)](https://github.com/<USER>/<REPO>/actions/workflows/tests.yml)

A small SPICE-style simulator for **diode, BJT and MOSFET circuits**, written in Python with NumPy.
It reads a text netlist and computes DC operating points, DC sweeps, small-signal gain and
transient (time-domain) responses. Built for ECEN 4293 (Python with Numerical Methods), Oklahoma State University.

## Install and run

```bash
pip install -e ".[dev]"
transistorlab examples/bjt_common_emitter.cir
transistorlab examples/cmos_inverter_vtc.cir --csv --plot --outdir results
pytest --cov=transistorlab
```

Options: `--csv` and `--plot` save `.dc`/`.tran` results as CSV/PNG, `--outdir DIR` chooses where,
`--method be|trap` overrides the transient integrator.

## Netlist format

```
* comment                                  ; inline comment      (+ continues a line)
R1 a b 1k          C1 a b 10p              resistor, capacitor
V1 a b 5           V1 a b PULSE(v1 v2 td tr tf pw [per])    V1 a b SIN(offset amp freq [td])
I1 a b 1m                                  current source (flows a -> b through the source)
D1 anode cathode model
Q1 collector base emitter model
M1 drain gate source [bulk] model W=10u L=1u
.model name TYPE (PARAM=value ...)         TYPE: D, NPN, PNP, NMOS, PMOS
.op   .dc SRC start stop step [SRC2 start2 stop2 step2]   .tran tstep tstop [be|trap]   .tf out SRC
```

Node `0` (or `gnd`) is ground. Suffixes: `f p n u m k meg g t`. Pulse rise/fall times must be greater than zero.

| Device | Model | Parameters (defaults) |
|---|---|---|
| Diode | Shockley | `IS`=1e-14, `N`=1 |
| BJT | Ebers-Moll (transport form) | `IS`=1e-16, `BF`=100, `BR`=1 |
| MOSFET | Level 1 (Shichman-Hodges), bulk tied to source | `VTO`=0, `KP`=2e-5, `LAMBDA`=0 |

## Numerical methods

* **Modified Nodal Analysis:** unknowns are node voltages plus voltage-source currents; each element stamps the residual `F(x)` and Jacobian `J(x)`.
* **Newton-Raphson** on `F(x) = 0` with analytic Jacobians, a backtracking line search, a safe exponential (linear continuation above exp(40)), and **source stepping** as a fallback. `gmin` = 1e-12 S is placed across each nonlinear junction/channel.
* **Continuation** in DC sweeps (each point starts from the previous solution).
* **Backward Euler** (1st order) and **trapezoidal** (2nd order) companion models for capacitors.
* **Small-signal gain** from one linear solve with the Jacobian at the operating point.
* Dense LU (`numpy.linalg.solve`) at every Newton step.

## Requirements and how they are verified

| # | Requirement | Result (see `tests/`) |
|---|---|---|
| 1 | Linear DC accuracy, relative error < 1e-9 on at least 3 resistive circuits | 7 circuits, all < 1e-9 (`test_linear_dc.py`) |
| 2 | BJT matches Ebers-Moll within 1e-6 at 10 or more bias points; regions correct | 14 bias points, 7 region cases, PNP (`test_bjt.py`) |
| 3 | MOSFET matches Level 1 within 1e-6 at 10 or more bias points; regions correct | 14 NMOS points, 5 PMOS points, reverse conduction (`test_mosfet.py`) |
| 4 | At least 8 benchmark operating points converge in at most 50 iterations, residual < 1e-9 | 15 circuits, worst case 24 iterations (`test_convergence_suite.py`) |
| 5 | CMOS inverter: levels beyond 95% / below 5% of VDD; threshold within 2% of square law | threshold 1.5975 V vs 1.5971 V analytic, 0.03% (`test_cmos_inverter.py`) |
| 6 | RC trapezoidal error < 1% at tau/50; inverter delay within 2% of `scipy.integrate.solve_ivp` | RC error 0.003% of V; delay differs by 7e-6 relative (`test_transient.py`) |
| 7 | Convergence order about 1 (Backward Euler) and 2 (trapezoidal) | measured 0.99 and 2.00 (`test_transient.py`) |
| 8 | At least 5 malformed netlists and 1 non-convergent case raise descriptive errors | 31 malformed netlists, plus a voltage-source loop, an exhausted iteration budget and a failing transient (`test_errors.py`) |
| 9 | Automated pytest with at least 85% coverage; CI on every commit to `main` | 204 tests, 99% coverage; `.github/workflows/tests.yml` |

Two implementation notes: pulse sources need a nonzero rise time (as in SPICE), because an ideal step
makes the trapezoidal rule lose second-order accuracy; and the "RC step response" test therefore uses a
finite ramp, with a closed-form solution for comparison.

## Limitations

No inductors, AC (frequency) analysis, body effect, Early effect, device capacitances, or adaptive time stepping.
Matrices are dense, so this is meant for small circuits (tens of nodes).

## Layout

```
transistorlab/   elements.py (devices + stamps), circuit.py (MNA assembly, validation),
                 solver.py (Newton, source stepping), analysis.py, parser.py, cli.py
tests/           pytest suite        examples/   example netlists        docs/   sample plots
```

## Collaboration

Completed individually. If anyone helps with a portion, list who and what here.

## License

MIT (see `LICENSE`). Replace `<YOUR NAME>` and the `<USER>/<REPO>` badge placeholders before publishing.
