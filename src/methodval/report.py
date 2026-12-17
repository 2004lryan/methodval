"""Validation report: self-contained HTML and Word (.docx)."""

from __future__ import annotations

import base64
import datetime as _dt
import html
import io
import numbers
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import __version__, clauses
from ._common import Quantity, fmt
from .accuracy import AccuracyResult
from .limits import DetectionLimits
from .linearity import LinearityResult
from .plots import figure_bytes, residual_figure
from .precision import IntermediatePrecisionResult, RepeatabilityResult

DISCLAIMER = (
    "This report contains computations only. It does not state acceptance criteria and does "
    "not decide whether the analytical procedure is fit for its intended purpose: the criteria "
    "belong in the validation protocol written before the study (ICH Q2(R2) 2.1), and the "
    "decision belongs to the people responsible for the validation. methodval is not a "
    "validated or GxP-qualified computerised system."
)


@dataclass
class Section:
    title: str
    intro: str = ""
    quantities: list[Quantity] = field(default_factory=list)
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    figure: LinearityResult | None = None


@dataclass
class Report:
    """Collect results, then write them with :meth:`to_html` or :meth:`to_docx`."""

    title: str = "Analytical procedure validation: statistical summary"
    subtitle: str = ""
    date: str | None = None
    intended_range: tuple[float, float] | None = None
    plot_format: str = "png"
    sections: list[Section] = field(default_factory=list)
    _ranges: list[tuple[str, float, float]] = field(default_factory=list, repr=False)

    # -- adding results ---------------------------------------------------
    def add_linearity(self, result: LinearityResult) -> Report:
        bc = result.back_calculated().rename(columns={
            "concentration": "Concentration", "n": "n",
            "mean_back_calculated": "Mean back-calculated",
            "relative_error_pct": "Relative error (%)"})
        self.sections.append(Section(
            "Response (linearity)",
            "Least-squares calibration line of response on concentration. The residual plot "
            "and the lack-of-fit test are the analysis of the deviation of the data points "
            "from the regression line, which ICH Q2(R2) 3.2.2.1 describes as helpful for "
            "evaluating linearity; r and R^2 alone do not show linearity.",
            result.quantities(),
            [("Back-calculated concentration by level (general practice, not prescribed by "
              "ICH Q2(R2))", bc)],
            result,
        ))
        lo, hi = result.calibration_range
        self._ranges.append(("Response (calibration levels)", lo, hi))
        return self

    def add_limits(self, *results: DetectionLimits) -> Report:
        rows: list[Quantity] = []
        tables = []
        for r in results:
            rows += r.quantities()
            if r.table is not None:
                t = r.table.copy()
                if r.approach == "signal-to-noise":
                    t = t.rename(columns={"concentration": "Concentration", "mean_sn": "Mean S/N",
                                          "dl_estimate": "c x 3 / (S/N) (secondary)",
                                          "ql_estimate": "c x 10 / (S/N) (secondary)"})
                    tables.append(("Signal-to-noise by concentration", t))
                else:
                    tables.append(("Independent calibration lines", t.rename(columns={
                        "curve": "Line", "slope": "Slope", "intercept": "Intercept"})))
        self.sections.append(Section(
            "Detection and quantitation limits",
            "Each limit is reported with the approach used to obtain it (ICH Q2(R2) 3.2.3.5). "
            "Approaches can give different values from the same procedure.",
            rows, tables))
        return self

    def add_accuracy(self, result: AccuracyResult) -> Report:
        conf = f"{100 * (1 - result.alpha):g}%"
        t = result.table.rename(columns={
            "level": "Level", "mean_nominal": "Nominal", "mean_measured": "Mean measured",
            "mean_recovery_pct": "Mean recovery (%)", "sd_recovery_pct": "SD (%)",
            "recovery_ci_low": f"{conf} CI low (%)", "recovery_ci_high": f"{conf} CI high (%)",
            "mean_bias": "Mean bias", "bias_ci_low": "Bias CI low",
            "bias_ci_high": "Bias CI high", "bias_pct": "Relative bias (%)"})
        self.sections.append(Section(
            "Accuracy",
            "Recovery R = 100 x measured / nominal for each determination; bias = measured - "
            "nominal. ICH Q2(R2) 3.3.1.4 recommends reporting the mean recovery or the "
            "difference from the true value with a 100(1 - alpha)% confidence interval; the "
            "interval used here is the t interval of the mean, mean +/- t(1 - alpha/2, n - 1) "
            "SD / sqrt(n).",
            result.quantities(), [("Recovery and bias by level", t)]))
        nom = result.table["mean_nominal"]
        self._ranges.append(("Accuracy (nominal levels)", float(nom.min()), float(nom.max())))
        return self

    def add_precision(self, result: RepeatabilityResult | IntermediatePrecisionResult,
                      label: str = "", level: float | None = None) -> Report:
        title = "Precision" + (f": {label}" if label else "")
        if isinstance(result, IntermediatePrecisionResult):
            anova = result.anova.copy()
            intro = (
                "Nested random-effects analysis of variance. Repeatability is the "
                "within-group SD; intermediate precision adds the between-group variance "
                "components (ICH Q2(R2) 3.3.2.2). Negative variance-component estimates are "
                "set to zero and flagged.")
            tables = [("Analysis of variance (k_j: coefficient of the variance component of "
                       "factor j in the expected mean square)", anova)]
        else:
            intro = "Repeatability from replicate determinations (ICH Q2(R2) 3.3.2.1)."
            tables = []
        self.sections.append(Section(title, intro, result.quantities(label), tables))
        if isinstance(level, numbers.Real) and not isinstance(level, bool):
            self._ranges.append(("Precision (levels)", float(level), float(level)))
        return self

    # -- range ------------------------------------------------------------
    def _range_section(self) -> Section | None:
        if not self._ranges:
            return None
        merged: dict[str, list[float]] = {}
        for name, lo, hi in self._ranges:
            cur = merged.setdefault(name, [lo, hi])
            cur[0], cur[1] = min(cur[0], lo), max(cur[1], hi)
        rows = [{"Study": k, "Lowest level": v[0], "Highest level": v[1]}
                for k, v in merged.items()]
        q = []
        if self.intended_range is not None:
            lo, hi = self.intended_range
            q.append(Quantity("Intended reportable range", f"{lo:g} to {hi:g}",
                              "from the specification (user input)", clauses.q2("2.3")))
            for r in rows:
                r["Spans intended range"] = "yes" if (r["Lowest level"] <= lo
                                                      and r["Highest level"] >= hi) else "no"
        return Section(
            "Range",
            "The range is the interval between the lowest and highest results with a suitable "
            "level of response, accuracy and precision (ICH Q2(R2) 3.2.1); the reportable range "
            "is usually derived from the specification (ICH Q2(R2) 2.3, Table 2). The table "
            "lists the levels each study covered. Whether the results at those levels are "
            "suitable is judged against the protocol's criteria. Levels are compared with the "
            "intended range as given, so they must be in the same units.",
            q, [("Levels covered by each study", pd.DataFrame(rows))])

    def _all_sections(self) -> list[Section]:
        secs = list(self.sections)
        rs = self._range_section()
        if rs is not None:
            secs.append(rs)
        return secs

    # -- output -------------------------------------------------------------
    def to_text(self) -> str:
        lines = [self.title]
        if self.subtitle:
            lines.append(self.subtitle)
        for s in self._all_sections():
            lines += ["", s.title]
            for q in s.quantities:
                lines.append(f"  {q.name}: {q.formatted()}")
            if s.title == "Range":
                for row in s.tables[0][1].itertuples(index=False):
                    extra = f" (spans intended range: {row[3]})" if len(row) > 3 else ""
                    lines.append(f"  {row[0]}: {fmt(row[1])} to {fmt(row[2])}{extra}")
        return "\n".join(lines) + "\n"

    def to_html(self, path: str | Path | None = None) -> str:
        doc = _html(self)
        if path is not None:
            Path(path).write_text(doc, encoding="utf-8")
        return doc

    def to_docx(self, path: str | Path) -> Path:
        _docx(self, Path(path))
        return Path(path)

    def _date(self) -> str:
        return self.date or _dt.date.today().isoformat()


# ---------------------------------------------------------------- HTML ----

_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #ffffff; color: #1d1d1f;
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue",
  Arial, sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 28px 18px 60px; }
h1 { font-size: 1.6em; line-height: 1.25; margin: 0 0 4px; }
h2 { font-size: 1.2em; margin: 34px 0 8px; padding-bottom: 4px;
  border-bottom: 1px solid #d9dde3; }
h3 { font-size: 0.98em; margin: 18px 0 6px; color: #3a3a3c; }
p { margin: 6px 0 10px; }
.meta { color: #5a5a5f; font-size: 0.92em; }
.disclaimer { background: #f4f6f8; border-left: 3px solid #1f5f99; padding: 10px 14px;
  font-size: 0.92em; margin: 16px 0; }
.scroll { overflow-x: auto; -webkit-overflow-scrolling: touch; margin: 6px 0 12px; }
table { border-collapse: collapse; width: 100%; font-size: 0.88em; }
th, td { border: 1px solid #d9dde3; padding: 5px 8px; text-align: left; vertical-align: top; }
th { background: #eef1f5; font-weight: 600; }
td.num { font-variant-numeric: tabular-nums; white-space: nowrap; }
td.formula { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.92em; color: #2c3e50; }
.note { display: block; color: #5a5a5f; font-size: 0.92em; margin-top: 3px; }
figure { margin: 10px 0 14px; }
figure img { max-width: 100%; height: auto; display: block; }
figcaption { color: #5a5a5f; font-size: 0.88em; }
footer { margin-top: 40px; color: #6b6b70; font-size: 0.85em; }
""".strip()


def _e(text) -> str:
    return html.escape(str(text))


def _quantity_table(qs: list[Quantity]) -> str:
    out = ['<div class="scroll"><table><thead><tr><th>Quantity</th><th>Value</th>'
           '<th>Formula</th><th>Source</th></tr></thead><tbody>']
    for q in qs:
        note = f'<span class="note">{_e(q.note)}</span>' if q.note else ""
        out.append(f"<tr><td>{_e(q.name)}</td><td class=\"num\">{_e(q.formatted())}</td>"
                   f"<td class=\"formula\">{_e(q.formula)}</td><td>{_e(q.source)}{note}</td></tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def _frame_table(df: pd.DataFrame) -> str:
    out = ['<div class="scroll"><table><thead><tr>']
    out += [f"<th>{_e(c)}</th>" for c in df.columns]
    out.append("</tr></thead><tbody>")
    for _, row in df.iterrows():
        out.append("<tr>")
        for v in row.values:
            cls = ' class="num"' if not isinstance(v, str) else ""
            out.append(f"<td{cls}>{_e(fmt(v))}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def _figure_html(result: LinearityResult, plot_format: str) -> str:
    fig = residual_figure(result)
    if plot_format == "svg":
        data = figure_bytes(fig, "svg")
        uri = "data:image/svg+xml;base64," + base64.b64encode(data).decode("ascii")
    else:
        data = figure_bytes(fig, "png")
        uri = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    alt = "Calibration data with the fitted line, and residuals against concentration"
    cap = ("Left: determinations and the least-squares line. Right: residuals against "
           "concentration; a non-random pattern (for example a curve) indicates misfit.")
    return (f'<figure><img src="{uri}" alt="{_e(alt)}" width="900" height="360">'
            f"<figcaption>{_e(cap)}</figcaption></figure>")


def _html(rep: Report) -> str:
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        '<meta name="color-scheme" content="light">',
        f"<title>{_e(rep.title)}</title><style>{_CSS}</style></head><body><main>",
        f"<h1>{_e(rep.title)}</h1>",
    ]
    if rep.subtitle:
        parts.append(f'<p class="meta">{_e(rep.subtitle)}</p>')
    parts.append(f'<p class="meta">{_e(rep._date())} &middot; methodval {_e(__version__)} '
                 f"&middot; statistics referenced to {_e(clauses.GUIDELINE)}</p>")
    parts.append(f'<p class="disclaimer">{_e(DISCLAIMER)}</p>')
    for i, s in enumerate(rep._all_sections(), 1):
        parts.append(f"<h2>{i}. {_e(s.title)}</h2>")
        if s.intro:
            parts.append(f"<p>{_e(s.intro)}</p>")
        if s.quantities:
            parts.append(_quantity_table(s.quantities))
        if s.figure is not None:
            parts.append(_figure_html(s.figure, rep.plot_format))
        for caption, df in s.tables:
            parts.append(f"<h3>{_e(caption)}</h3>")
            parts.append(_frame_table(df))
    parts.append(f"<footer>Written by methodval {_e(__version__)}. Section numbers refer to "
                 f"{_e(clauses.GUIDELINE)}. Rows marked \"General statistics\" are standard "
                 "statistical methods that the guideline does not prescribe.</footer>")
    parts.append("</main></body></html>")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------- Word ----

def _docx(rep: Report, path: Path) -> None:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Inches, Pt

    doc = Document()
    props = doc.core_properties
    props.author = ""
    props.last_modified_by = ""
    props.comments = ""
    props.title = rep.title
    try:
        day = _dt.date.fromisoformat(rep._date())
    except ValueError:  # a free-text date on the report; stamp the file with today
        day = _dt.date.today()
    stamp = _dt.datetime.combine(day, _dt.time(0, 0))
    props.created = stamp
    props.modified = stamp
    props.last_printed = stamp
    props.revision = 1
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(0.7))
    doc.styles["Normal"].font.size = Pt(10)

    doc.add_heading(rep.title, level=0)
    if rep.subtitle:
        doc.add_paragraph(rep.subtitle)
    doc.add_paragraph(f"{rep._date()} - methodval {__version__} - statistics referenced to "
                      f"{clauses.GUIDELINE}")
    doc.add_paragraph(DISCLAIMER)

    def add_table(header: list[str], rows: list[list[str]]):
        t = doc.add_table(rows=1, cols=len(header))
        t.style = "Table Grid"
        for cell, h in zip(t.rows[0].cells, header):
            cell.text = h
            for r in cell.paragraphs[0].runs:
                r.font.bold = True
                r.font.size = Pt(8.5)
        for row in rows:
            cells = t.add_row().cells
            for cell, v in zip(cells, row):
                cell.text = v
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(8.5)
        doc.add_paragraph()

    for i, s in enumerate(rep._all_sections(), 1):
        doc.add_heading(f"{i}. {s.title}", level=1)
        if s.intro:
            doc.add_paragraph(s.intro)
        if s.quantities:
            add_table(["Quantity", "Value", "Formula", "Source"],
                      [[q.name, q.formatted(), q.formula,
                        q.source + (f"\n{q.note}" if q.note else "")] for q in s.quantities])
        if s.figure is not None:
            png = figure_bytes(residual_figure(s.figure), "png")
            doc.add_picture(io.BytesIO(png), width=Inches(8.5))
            doc.add_paragraph("Left: determinations and the least-squares line. Right: "
                              "residuals against concentration.")
        for caption, df in s.tables:
            doc.add_heading(caption, level=2)
            add_table([str(c) for c in df.columns],
                      [[fmt(v) for v in row] for row in df.itertuples(index=False)])
    doc.add_paragraph(f"Section numbers refer to {clauses.GUIDELINE}. Rows marked \"General "
                      "statistics\" are standard statistical methods that the guideline does "
                      "not prescribe.")
    doc.save(str(path))
