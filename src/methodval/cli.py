"""Command line: read CSV files, compute the statistics, write the report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import __version__, limits
from ._common import fmt
from .accuracy import recovery
from .linearity import WEIGHTS, fit_linearity
from .plots import save_residual_plot
from .precision import intermediate_precision, repeatability
from .report import Report

EPILOG = """\
CSV columns (header names are case-insensitive):
  --linearity    concentration, response            one row per determination
  --low-curve    concentration, response[, curve]   calibration near the DL/QL; with a
                                                    'curve' column (two or more independent
                                                    lines) sigma is the SD of the intercepts,
                                                    otherwise the residual SD of one line
  --blank        response                           blank responses (slope from --low-curve,
                                                    else from --linearity)
  --sn           concentration, signal, noise       signal-to-noise measurements
  --accuracy     nominal, measured[, level]         known and found amounts
  --precision    value[, level][, factor columns]   name the factor columns with --factors,
                                                    outermost first, e.g. --factors analyst,day
"""


def _read(path: str, required: list[str], optional: list[str] = ()) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}; "
                         f"found {', '.join(df.columns)}")
    keep = list(required) + [c for c in optional if c in df.columns]
    df = df[keep].dropna(how="all")
    if df[required].isna().any().any():
        raise ValueError(f"{path}: empty cells in required columns")
    return df


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="methodval",
        description="Analytical method validation statistics after ICH Q2(R2), written to an "
                    "HTML and/or Word report.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"methodval {__version__}")
    g = p.add_argument_group("inputs")
    g.add_argument("--linearity", metavar="CSV")
    g.add_argument("--weighting", choices=WEIGHTS, default="1",
                   help="regression weights for --linearity (default 1 = unweighted)")
    g.add_argument("--low-curve", metavar="CSV")
    g.add_argument("--blank", metavar="CSV")
    g.add_argument("--sn", metavar="CSV")
    g.add_argument("--accuracy", metavar="CSV")
    g.add_argument("--precision", metavar="CSV")
    g.add_argument("--factors", default="",
                   help="comma-separated precision factor columns, outermost first")
    o = p.add_argument_group("options")
    o.add_argument("--alpha", type=float, default=0.05,
                   help="confidence intervals are 100(1 - alpha)%% (default 0.05)")
    o.add_argument("--range", nargs=2, type=float, metavar=("LOW", "HIGH"),
                   help="intended reportable range, in the units of the study levels")
    o.add_argument("--title", default=None)
    o.add_argument("--subtitle", default="")
    o.add_argument("--date", default=None, help="date printed on the report (default today)")
    out = p.add_argument_group("outputs")
    out.add_argument("--html", metavar="FILE", help="write a self-contained HTML report")
    out.add_argument("--docx", metavar="FILE", help="write a Word report")
    out.add_argument("--plot", metavar="FILE", help="write the residual plot (.png or .svg)")
    out.add_argument("--plot-format", choices=("png", "svg"), default="png",
                     help="image format embedded in the HTML report")
    return p


def run(args: argparse.Namespace) -> Report:
    rep = Report(subtitle=args.subtitle, date=args.date, plot_format=args.plot_format,
                 intended_range=tuple(args.range) if args.range else None)
    if args.title:
        rep.title = args.title
    alpha = args.alpha
    lin = None
    if args.linearity:
        d = _read(args.linearity, ["concentration", "response"])
        lin = fit_linearity(d["concentration"], d["response"], args.weighting, alpha)
        rep.add_linearity(lin)
        if args.plot:
            save_residual_plot(lin, args.plot)
    elif args.plot:
        raise ValueError("--plot needs --linearity")

    dls = []
    low = None
    if args.low_curve:
        d = _read(args.low_curve, ["concentration", "response"], ["curve"])
        if "curve" in d.columns and d["curve"].nunique() > 1:
            res = limits.from_intercepts(d["concentration"], d["response"], d["curve"])
            dls.append(res)
            low_slope = res.slope
        else:
            low = fit_linearity(d["concentration"], d["response"])
            dls.append(limits.from_residual_sd(low))
            low_slope = low.slope
    if args.blank:
        d = _read(args.blank, ["response"])
        if args.low_curve:
            slope = low_slope
        elif lin is not None:
            slope = lin.slope
        else:
            raise ValueError("--blank needs a slope: give --low-curve or --linearity")
        dls.insert(0, limits.from_blank(d["response"], slope))
    if args.sn:
        d = _read(args.sn, ["concentration", "signal", "noise"])
        dls.append(limits.from_signal_to_noise(d["concentration"], d["signal"], d["noise"]))
    if dls:
        rep.add_limits(*dls)

    if args.accuracy:
        d = _read(args.accuracy, ["nominal", "measured"], ["level"])
        rep.add_accuracy(recovery(d["nominal"], d["measured"],
                                  d["level"] if "level" in d.columns else None, alpha))

    if args.precision:
        factors = [f.strip().lower() for f in args.factors.split(",") if f.strip()]
        d = _read(args.precision, ["value"] + factors, ["level"])
        groups = d.groupby("level", sort=True) if "level" in d.columns else [(None, d)]
        for level, g in groups:
            label = f"level {fmt(level)}" if level is not None else ""
            if factors:
                res = intermediate_precision(g["value"], g[factors], alpha=alpha)
            else:
                res = repeatability(g["value"], alpha)
            rep.add_precision(res, label, level)
    if not rep.sections:
        raise ValueError("no input given; see methodval --help")
    return rep


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        rep = run(args)
        if args.html:
            rep.to_html(args.html)
        if args.docx:
            rep.to_docx(args.docx)
    except (ValueError, OSError, KeyError) as exc:
        print(f"methodval: error: {exc}", file=sys.stderr)
        return 2
    sys.stdout.write(rep.to_text())
    for label, path in (("HTML report", args.html), ("Word report", args.docx),
                        ("Residual plot", args.plot)):
        if path:
            print(f"{label}: {Path(path)}")
    return 0
