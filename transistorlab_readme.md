# TransistorLab

TransistorLab is a lightweight, command-line Python simulator for analog and digital transistor circuits. It parses SPICE-style netlists, formulates circuit equations using Modified Nodal Analysis (MNA), solves nonlinear operating points via damped Newton-Raphson with source stepping, traces DC transfer and family curves, and computes time-domain transient responses.

---

## Features

* **Supported Circuit Elements:**
  * Resistors (`R`) and Capacitors (`C`)
  * Independent Voltage (`V`) and Current (`I`) sources with `DC`, `PULSE`, and `SIN` waveforms
  * Diodes (`D`) using the Shockley equation
  * Bipolar Junction Transistors (`Q` — `NPN` and `PNP`) using the Ebers-Moll transport model
  * MOSFETs (`M` — `NMOS` and `PMOS`) using the Shichman-Hodges (Level 1) square-law model
* **Analysis Modes:**
  * `.op` — DC Operating Point (node voltages, voltage-source currents, and transistor operating regions)
  * `.dc` — Single-source and nested two-source DC sweeps (e.g., transfer curves and output characteristic families)
  * `.tran` — Fixed-step transient simulation using Backward Euler (`be`) or Trapezoidal (`trap`) integration
  * `.tf` — DC small-signal voltage gain computed from the linearized Jacobian at the operating point
* **Data Export & Visualization:**
  * Formatted terminal tables
  * CSV export (`--csv`) for post-processing
  * Automated Matplotlib plots (`--plot`) saved as PNG files
* **Netlist Validation & Error Reporting:**
  * Detects malformed syntax, unknown models/elements, duplicate names, floating nodes, and singular circuit matrices with descriptive error messages.

---

## Installation

### Prerequisites
* Python 3.10 or higher
* `numpy`
* `matplotlib`

### Setup
Clone the repository and install the package in editable mode:

```bash
git clone https://github.com/yourusername/transistorlab.git
cd transistorlab
pip install -e .
```

If you are running directly from the source directory without installing a package entrypoint, you can invoke the CLI as a Python module:

```bash
python -m transistorlab.cli circuit.cir
```

---

## Command-Line Usage

```bash
transistorlab <netlist.cir> [--csv] [--plot] [--outdir DIR] [--method {be,trap}]
```

### Options
| Flag | Description |
| :--- | :--- |
| `netlist` | Path to the input SPICE-style netlist file (`.cir`). |
| `--csv` | Export `.dc` and `.tran` simulation results to `.csv` files. |
| `--plot` | Save `.dc` and `.tran` simulation plots as `.png` images. |
| `--outdir DIR` | Directory where output files will be written (defaults to current directory). |
| `--method {be,trap}` | Override the transient integration method (`be` = Backward Euler, `trap` = Trapezoidal). |

---

## Netlist Syntax Reference

Netlists are case-insensitive. Lines starting with `*` are full-line comments, `;` begins an inline comment, and `+` at the start of a line continues the previous line. Node `0` (or `gnd`) is ground. Engineering suffixes (`f`, `p`, `n`, `u`, `m`, `k`, `meg`, `g`, `t`) are supported.

### Elements
```spice
R<name> <n1> <n2> <resistance>
C<name> <n1> <n2> <capacitance>
V<name> <n+> <n-> <DC_val | DC val | PULSE(v1 v2 td tr tf pw [per]) | SIN(off amp freq [td])>
I<name> <n+> <n-> <DC_val | DC val | PULSE(...) | SIN(...)>
D<name> <anode> <cathode> <model_name>
Q<name> <collector> <base> <emitter> <model_name>
M<name> <drain> <gate> <source> [bulk] <model_name> [W=<width>] [L=<length>]
```

### Device Models
```spice
.model <name> D (IS=1e-14 N=1.0)
.model <name> NPN (IS=1e-16 BF=100 BR=1.0)
.model <name> PNP (IS=1e-16 BF=100 BR=1.0)
.model <name> NMOS (VTO=0.7 KP=1e-4 LAMBDA=0.0)
.model <name> PMOS (VTO=-0.7 KP=5e-5 LAMBDA=0.0)
```

### Analysis Directives
```spice
.op
.dc <src1> <start1> <stop1> <step1> [<src2> <start2> <stop2> <step2>]
.tran <tstep> <tstop> [be|trap]
.tf V(<out_node>) <input_source>
.end
```

---

## Example Netlists

### 1. CMOS Inverter Voltage Transfer Curve (`cmos_inverter.cir`)
```spice
* CMOS Inverter DC Transfer Characteristic
VDD vdd 0 3.3
Vin in 0 0

M1 out in vdd vdd pmos_mod W=20u L=1u
M2 out in 0 0 nmos_mod W=10u L=1u

.model nmos_mod NMOS (VTO=0.6 KP=100u)
.model pmos_mod PMOS (VTO=-0.6 KP=50u)

.dc Vin 0 3.3 0.05
.end
```
Run and plot the transfer curve:
```bash
transistorlab cmos_inverter.cir --csv --plot
```

### 2. BJT Common-Emitter Amplifier (`bjt_amp.cir`)
```spice
* Common-Emitter Amplifier Operating Point and Small-Signal Gain
VCC vcc 0 12
Vin in 0 0

R1 vcc base 47k
R2 base 0 10k
RC vcc coll 3.3k
RE emit 0 1k
Cin in base 10u

Q1 coll base emit q_npn
.model q_npn NPN (IS=1e-16 BF=150)

.op
.tf V(coll) Vin
.end
```

### 3. RC Low-Pass Step Response (`rc_step.cir`)
```spice
* RC Circuit Transient Step Response
Vin in 0 PULSE(0 5 0 1n 1n 5m 10m)
R1 in out 1k
C1 out 0 1u

.tran 20u 5m trap
.end
```

---

## Running Tests

To run the automated `pytest` test suite and check code coverage:

```bash
pytest -v
```

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.