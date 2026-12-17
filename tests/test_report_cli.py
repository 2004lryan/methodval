"""Reports and command line, run on the example files shipped in examples/."""

import re
import subprocess
import sys
from pathlib import Path

import docx
import pytest

from methodval import Report, fit_linearity, recovery, save_residual_plot
from methodval.cli import main

EXAMPLES = Path(__file__).parent.parent / "examples"
FORBIDDEN_SPACES = (chr(0x00A0), chr(0x2003), chr(0x3000))


def _cli_args(tmp_path, *extra):
    return [
        "--linearity", str(EXAMPLES / "linearity.csv"),
        "--low-curve", str(EXAMPLES / "low_curve.csv"),
        "--blank", str(EXAMPLES / "blank.csv"),
        "--sn", str(EXAMPLES / "sn.csv"),
        "--accuracy", str(EXAMPLES / "accuracy.csv"),
        "--precision", str(EXAMPLES / "precision.csv"), "--factors", "analyst,day",
        "--range", "80", "120", "--date", "2026-01-01",
        "--html", str(tmp_path / "r.html"), "--docx", str(tmp_path / "r.docx"),
        "--plot", str(tmp_path / "residuals.svg"), *extra,
    ]


def test_cli_full_report(tmp_path, capsys):
    assert main(_cli_args(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "Slope:" in out and "Intermediate precision RSD_IP (%)" in out

    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>")
    assert "<script" not in page.lower()
    assert "prefers-color-scheme" not in page
    assert 'content="light"' in page
    assert re.search(r'<img src="data:image/png;base64,[A-Za-z0-9+/=]{1000,}"', page)
    assert "http://" not in page and "https://" not in page  # nothing fetched from outside
    for clause in ("3.2.2.1", "3.2.3.2", "3.2.3.3", "3.2.3.5", "3.3.1.4", "3.3.2.2", "3.3.2.4",
                   "2.3"):
        assert clause in page
    assert not any(ch in page for ch in FORBIDDEN_SPACES)

    d = docx.Document(str(tmp_path / "r.docx"))
    props = d.core_properties
    assert props.author == "" and props.last_modified_by == ""
    assert props.created.date().isoformat() == "2026-01-01"
    assert props.modified.date().isoformat() == "2026-01-01"
    assert len(d.tables) >= 6
    assert len(d.inline_shapes) == 1
    text = "\n".join(p.text for p in d.paragraphs)
    assert "not a validated or GxP-qualified" in text
    assert "asks for" not in page
    general = [line for line in page.split("<tr>") if "General statistics" in line]
    assert any("confidence interval" in line and "3.3.2.4" in line for line in general)
    assert any("extrapolated from S/N" in line for line in general)

    svg = (tmp_path / "residuals.svg").read_text(encoding="utf-8")
    assert svg.lstrip().startswith("<?xml") and "<svg" in svg


def test_cli_svg_embedding(tmp_path):
    assert main(_cli_args(tmp_path, "--plot-format", "svg")) == 0
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "data:image/svg+xml;base64," in page


def test_cli_repeatability_only(tmp_path, capsys):
    assert main(["--precision", str(EXAMPLES / "precision.csv")]) == 0
    out = capsys.readouterr().out
    assert "Repeatability RSD_r (%) (level 100)" in out


def test_cli_errors(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("conc,area\n1,2\n2,4\n3,6\n")
    assert main(["--linearity", str(bad)]) == 2
    assert "missing column" in capsys.readouterr().err
    assert main([]) == 2


def test_module_entry_point():
    r = subprocess.run([sys.executable, "-m", "methodval", "--version"],
                       capture_output=True, text=True, check=True)
    assert r.stdout.startswith("methodval 0.1.0")


def test_api_report_and_plot(tmp_path):
    lin = fit_linearity([1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
                        [1.0, 1.1, 2.1, 2.0, 2.9, 3.1, 4.2, 4.0, 5.1, 4.9], weighting="1/x")
    acc = recovery([10, 10, 10], [9.9, 10.1, 10.2])
    rep = Report(title="Test").add_linearity(lin).add_accuracy(acc)
    html = rep.to_html(tmp_path / "a.html")
    assert "weighted least squares, w = 1/x" in html
    save_residual_plot(lin, tmp_path / "p.png")
    assert (tmp_path / "p.png").read_bytes()[:4] == b"\x89PNG"
    with pytest.raises(ValueError):
        save_residual_plot(lin, tmp_path / "p.pdf")


def test_cli_text_levels_and_one_factor(tmp_path, capsys):
    f = tmp_path / "p.csv"
    f.write_text("level,day,value\n" + "".join(
        f"{lv},{d},{v}\n" for lv, base in (("low", 50.0), ("high", 150.0))
        for d, shift in ((1, 0.0), (2, 0.4), (3, -0.3))
        for v in (base + shift, base + shift + 0.2)))
    assert main(["--precision", str(f), "--factors", "day", "--html", str(tmp_path / "x.html")]) == 0
    out = capsys.readouterr().out
    assert "(level low)" in out and "(level high)" in out
