from pathlib import Path

import pytest

from transistorlab.cli import main

EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*.cir"))


def test_operating_point_output(tmp_path, capsys):
    net = tmp_path / "div.cir"
    net.write_text("V1 in 0 10\nR1 in out 1k\nR2 out 0 3k\n.op\n")
    assert main([str(net)]) == 0
    out = capsys.readouterr().out
    assert "out" in out and "7.500000e+00" in out


def test_default_analysis_is_operating_point(tmp_path, capsys):
    net = tmp_path / "div.cir"
    net.write_text("V1 in 0 10\nR1 in 0 1k\n")
    assert main([str(net)]) == 0
    assert "DC operating point" in capsys.readouterr().out


def test_transistor_details_and_gain_are_printed(tmp_path, capsys):
    net = tmp_path / "ce.cir"
    net.write_text(
        "VCC vcc 0 12\nVIN b 0 1.7\nRC vcc c 2.2k\nRE e 0 1k\nQ1 c b e q\n"
        ".model q NPN (IS=1e-15 BF=100)\n.op\n.tf c VIN\n"
    )
    assert main([str(net)]) == 0
    out = capsys.readouterr().out
    assert "forward active" in out and "Small-signal gain V(c)/VIN" in out


def test_csv_and_png_files_are_written(tmp_path, capsys):
    net = tmp_path / "rc.cir"
    net.write_text("V1 in 0 PULSE(0 5 0 1u 1u 1 0)\nR1 in out 1k\nC1 out 0 1u\n.tran 50u 2m\n")
    outdir = tmp_path / "results"
    assert main([str(net), "--csv", "--plot", "--outdir", str(outdir)]) == 0
    csv_file, png_file = outdir / "rc_tran.csv", outdir / "rc_tran.png"
    assert csv_file.exists() and png_file.exists() and png_file.stat().st_size > 1000
    assert csv_file.read_text().splitlines()[0].startswith("time,V(in),V(out)")


def test_method_flag_overrides_netlist(tmp_path, capsys):
    net = tmp_path / "rc.cir"
    net.write_text("V1 in 0 PULSE(0 5 0 1u 1u 1 0)\nR1 in out 1k\nC1 out 0 1u\n.tran 50u 1m trap\n")
    assert main([str(net), "--method", "be"]) == 0
    assert "(be)" in capsys.readouterr().out


def test_sweep_family_outputs(tmp_path, capsys):
    net = tmp_path / "fam.cir"
    net.write_text(
        "VG g 0 1\nVD d 0 0\nM1 d g 0 n W=20u L=2u\n.model n NMOS (VTO=0.7 KP=100u)\n"
        ".dc VD 0 3 0.5 VG 1 2 0.5\n"
    )
    assert main([str(net), "--csv", "--plot", "--outdir", str(tmp_path)]) == 0
    lines = (tmp_path / "fam_dc.csv").read_text().splitlines()
    assert len(lines) == 1 + 7 and lines[0].count(",") == 3          # sweep + 3 gate voltages
    assert (tmp_path / "fam_dc.png").exists()


def test_single_sweep_csv_columns(tmp_path, capsys):
    net = tmp_path / "d.cir"
    net.write_text("V1 a 0 0\nR1 a b 1k\nD1 b 0 d\n.model d D\n.dc V1 0 2 0.5\n")
    assert main([str(net), "--csv", "--outdir", str(tmp_path)]) == 0
    header = (tmp_path / "d_dc.csv").read_text().splitlines()[0]
    assert header == "V1,V(a),V(b),I(V1)"


def test_note_when_nothing_to_write(tmp_path, capsys):
    net = tmp_path / "div.cir"
    net.write_text("V1 in 0 10\nR1 in 0 1k\n.op\n")
    assert main([str(net), "--csv"]) == 0
    assert "only apply" in capsys.readouterr().err


def test_error_message_goes_to_stderr_with_nonzero_exit(tmp_path, capsys):
    net = tmp_path / "bad.cir"
    net.write_text("V1 in 0 10\nR1 in out banana\n")
    assert main([str(net)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:") and "line 2" in err


def test_missing_file_returns_error_code(tmp_path, capsys):
    assert main([str(tmp_path / "nope.cir")]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_there_are_example_netlists():
    assert len(EXAMPLES) >= 6


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_every_example_runs(path, tmp_path, capsys):
    assert main([str(path), "--csv", "--plot", "--outdir", str(tmp_path)]) == 0
