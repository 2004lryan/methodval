# methodval

Statistics for validating a quantitative analytical procedure, following the ICH Q2(R2)
guideline *Validation of Analytical Procedures* (adopted by ICH on 1 November 2023; in the EU
its legal effective date is 14 June 2024). It is meant for analysts in pharmaceutical, food and
environmental testing laboratories, and for anyone who has to turn validation data into the
numbers a validation report needs:

- **response (linearity)**: least-squares line, unweighted or weighted (1/x, 1/x^2), slope and
  intercept with confidence intervals, r and R^2, residual standard deviation, lack-of-fit F
  test when levels are replicated, back-calculated concentrations, residual plot
- **detection and quantitation limits** by the standard deviation of the blank, the calibration
  curve (residual SD, or SD of intercepts of independent lines) and signal-to-noise
- **accuracy**: recovery and bias per level and overall, with t confidence intervals
- **precision**: repeatability, and intermediate precision from a one-way or nested
  (for example day within analyst) random-effects ANOVA with variance components
- **reports**: one self-contained HTML file (plots embedded, no JavaScript) and a Word file;
  every number is shown with its formula and the guideline section it comes from

It computes; it does not decide. Acceptance criteria and the judgement that a procedure is fit
for its purpose stay with your protocol and your reviewers (see [Limitations](#limitations)).

## Install

```sh
pip install methodval
```

Python 3.10 or newer. Dependencies: numpy, scipy, pandas, matplotlib, python-docx. Everything
runs locally.

## Example (Python)

This script is complete; copy it into a file and run it. The data are illustrative values for an
HPLC assay, not from a real study.

```python
import methodval as mv
from methodval import limits

# Calibration: 5 levels x 3 injections (ug/mL, peak area)
conc = [40, 40, 40, 60, 60, 60, 80, 80, 80, 100, 100, 100, 120, 120, 120]
area = [501.0, 501.5, 501.3, 752.4, 749.1, 753.3, 1000.6, 1000.9, 1004.3,
        1247.3, 1247.1, 1254.1, 1500.5, 1515.2, 1507.8]
lin = mv.fit_linearity(conc, area)                 # weighting="1/x" or "1/x2" also available
print(f"slope {lin.slope:.4f}, 95% CI {lin.slope_ci[0]:.4f} to {lin.slope_ci[1]:.4f}")
print(f"intercept {lin.intercept:.3f}, R^2 {lin.r_squared:.5f}, s(y/x) {lin.residual_sd:.3f}")
lof = lin.lack_of_fit
print(f"lack of fit F({lof.df_lack_of_fit}, {lof.df_pure_error}) = {lof.f:.3f}, p = {lof.p_value:.3f}")

# DL and QL from 10 blank responses and the calibration slope
blank = [0.09, -0.02, 0.08, -0.09, 0.18, -0.04, 0.14, 0.29, -0.41, 0.01]
dl = limits.from_blank(blank, lin.slope)
print(f"DL {dl.dl:.4f}, QL {dl.ql:.4f} ug/mL ({dl.approach})")

# Accuracy: 3 levels x 3 preparations
acc = mv.recovery(nominal=[80] * 3 + [100] * 3 + [120] * 3,
                  measured=[79.63, 78.92, 80.09, 99.90, 99.70, 99.15, 119.07, 119.62, 118.91])
print(acc.table[["level", "mean_recovery_pct", "recovery_ci_low", "recovery_ci_high"]].round(2))

# Intermediate precision: 2 analysts x 3 days x 2 preparations, nested ANOVA
value = [99.25, 99.80, 99.80, 100.16, 100.13, 100.00, 98.35, 98.14, 98.82, 99.33, 99.36, 99.71]
analyst = ["A"] * 6 + ["B"] * 6
day = [1, 1, 2, 2, 3, 3] * 2
ip = mv.intermediate_precision(value, [analyst, day], names=["analyst", "day"])
for c in ip.components:
    print(f"  {c.name}: variance {c.variance:.4f}" + ("  (negative estimate set to 0)" if c.truncated else ""))
print(f"RSD_r {ip.rsd_r:.3f}%, RSD_IP {ip.rsd_ip:.3f}%")

report = mv.Report(title="Assay of X by HPLC", intended_range=(80, 120))
report.add_linearity(lin).add_limits(dl).add_accuracy(acc).add_precision(ip, "100%", level=100)
report.to_html("report.html")
report.to_docx("report.docx")
```

Output:

```
slope 12.5552, 95% CI 12.4701 to 12.6402
intercept -1.987, R^2 0.99987, s(y/x) 4.313
lack of fit F(3, 10) = 1.764, p = 0.217
DL 0.0498, QL 0.1510 ug/mL (SD of the blank)
   level  mean_recovery_pct  recovery_ci_low  recovery_ci_high
0   80.0              99.43            97.60            101.26
1  100.0              99.58            98.62            100.55
2  120.0              99.33            98.56            100.10
  between analyst: variance 0.3242
  between day (within analyst): variance 0.2194
  repeatability (within groups): variance 0.0730
RSD_r 0.272%, RSD_IP 0.790%
```

`report.html` and `report.docx` hold the same numbers with formulas, guideline sections, the
ANOVA table, per-level tables and the calibration/residual plot.

## Command line

```sh
methodval --linearity linearity.csv --blank blank.csv --accuracy accuracy.csv \
          --precision precision.csv --factors analyst,day --range 80 120 \
          --html report.html --docx report.docx --plot residuals.svg
```

It prints a plain-text summary and writes the files you ask for. The files in
[`examples/`](https://github.com/2004lryan/methodval/tree/main/examples) of this repository are a complete input set; from a checkout,
`methodval --linearity examples/linearity.csv --low-curve examples/low_curve.csv --blank
examples/blank.csv --sn examples/sn.csv --accuracy examples/accuracy.csv --precision
examples/precision.csv --factors analyst,day --html report.html` uses all of them.

CSV columns (header names are case-insensitive, one row per determination):

| Option | Columns | Meaning |
|---|---|---|
| `--linearity` | `concentration`, `response` | Calibration data. Repeated concentrations are replicates and enable the lack-of-fit test. `--weighting 1/x` or `1/x2` for a weighted fit. |
| `--low-curve` | `concentration`, `response`, optional `curve` | Calibration near the DL/QL. With a `curve` column naming two or more independent lines, sigma is the SD of their intercepts; otherwise the residual SD of one line. |
| `--blank` | `response` | Blank responses; the slope comes from `--low-curve`, else `--linearity`. |
| `--sn` | `concentration`, `signal`, `noise` | Signal and noise at known low concentrations; S/N = signal / noise. Apply your own noise convention first. |
| `--accuracy` | `nominal`, `measured`, optional `level` | Known and found amounts. |
| `--precision` | `value`, optional `level`, factor columns | Name the factor columns with `--factors`, outermost first (`--factors day`, or `--factors analyst,day` for days nested in analysts). Without `--factors`, repeatability only. With a `level` column each level is analysed separately. |

Other options: `--alpha` (default 0.05, so 95% intervals), `--range LOW HIGH` (intended
reportable range, same units as the levels), `--title`, `--subtitle`, `--date`,
`--plot-format svg` (embed SVG instead of PNG in the HTML). Exit status 0 on success, 2 on bad
input.

## What is computed, and where it comes from

Section numbers refer to ICH Q2(R2), checked against the text of the adopted guideline. The
guideline names what to report; several standard statistical tools used to report it (the
lack-of-fit test, the t and chi-square interval methods, ANOVA variance components, the
extrapolation of a signal-to-noise ratio) are not prescribed by it, and the reports label those rows "General statistics".

| Quantity | Formula | Source |
|---|---|---|
| Slope b, intercept a | weighted least squares, w = 1, 1/x or 1/x^2 (rescaled to mean 1) | 3.2.2.1 (regression line by least squares; plot, r or R^2, intercept and slope to be provided; minimum five concentrations) |
| r, R^2 | R^2 = 1 - sum w e^2 / sum w (y - yw)^2, r = sign(b) sqrt(R^2) | 3.2.2.1 |
| CIs of slope and intercept | b +/- t(1 - alpha/2, n - 2) SE(b) | general statistics |
| Residual SD s(y/x) | sqrt(sum w e^2 / (n - 2)) | general statistics; sigma for 3.2.3.3 |
| Lack-of-fit F | [SS_LOF / (k - 2)] / [SS_PE / (n - k)] | general statistics; an analysis of the deviations from the line, which 3.2.2.1 describes as helpful for evaluating linearity |
| Residual plot | e (or sqrt(w) e) against concentration | 3.2.2.1 (residuals plot) |
| DL, QL (blank, calibration curve) | DL = 3.3 sigma / S, QL = 10 sigma / S; sigma = SD of blanks, residual SD, or SD of intercepts of independent lines | 3.2.3.3 |
| DL, QL (signal-to-noise) | lowest tested level whose mean S/N reaches 3:1 (DL) or 10:1 (QL) | 3.2.3.2 |
| DL, QL extrapolated from S/N (secondary) | c x 3 / (S/N), c x 10 / (S/N) at the level whose S/N is closest to the ratio | general statistics; supports 3.2.3.2 |
| Recovery, bias | R = 100 x measured / nominal, mean per level and overall | 3.3.1.4 (mean percent recovery or difference from the true value) |
| CIs of recovery and bias | t interval of the mean | 3.3.1.4 recommends a 100(1 - alpha)% confidence interval; the method is general statistics |
| Repeatability s_r, RSD_r | SD of replicates, or sqrt(MS_within) | 3.3.2.1, 3.3.2.4 |
| Intermediate precision s_IP, RSD_IP | sqrt(s_r^2 + between-group variance components) | 3.3.2.2, 3.3.2.4 |
| CIs of s_r and s_IP | chi-square interval; Satterthwaite degrees of freedom for s_IP | 3.3.2.4 recommends reporting an interval; the method is general statistics |
| Range | lowest and highest level of each study, against the intended reportable range | 2.3, 3.2.1 |

Conventions worth knowing:

- **Variance components** come from the ANOVA (method of moments) equations with expected mean
  square coefficients that hold for unbalanced data. A negative estimate is set to zero, the
  usual truncation; the result marks it (`Component.truncated`), keeps the raw estimate
  (`Component.variance_estimate`), and the report explains it. The truncated value is used when
  the next component out is solved.
- **Precision is per level.** The CLI analyses each `level` separately; do not pool levels.
- **Weighted fits** rescale weights to a mean of 1, so s(y/x) is on the response scale of an
  average point. The calibration-curve DL/QL refuses a weighted fit, because a weighted residual
  SD is not a response SD.
- **SD of intercepts** (3.2.3.3) means the SD across independent calibration lines.
  `limits.from_intercept_se` offers the standard error of a single line's intercept as a
  substitute, and labels it as such.
- **RSD intervals** divide the SD interval by the mean and ignore the uncertainty of the mean.

## Testing

```sh
pip install -e ".[test]"
pytest
```

Every statistic is checked against an independent computation with numpy, scipy.stats or
statsmodels (OLS/WLS fits, nested-model F tests, ANOVA tables, REML mixed models, t and
chi-square intervals). Published reference values are used where they could be obtained:

- NIST Statistical Reference Datasets, linear regression dataset *Norris*: certified slope,
  intercept, standard errors, residual SD and R^2.
- NIST/SEMATECH e-Handbook of Statistical Methods, section 4.6.1 (load cell calibration):
  published straight-line fit, residual SD and lack-of-fit F = 214.7464 on (18, 20) degrees of
  freedom.
- NIST Statistical Reference Datasets, ANOVA dataset *SiRstv*: certified sums of squares, mean
  squares, F and residual SD of a one-way design.
- NIST/SEMATECH e-Handbook, section 3.2.3.3.1 (two-way nested example, operators within
  machines): published nested ANOVA table (sums of squares, mean squares, F ratios). The
  handbook gives no variance components; in this example the operator component is negative,
  which exercises the truncation to zero.

The detection-limit and recovery tests, and the nested variance components, Satterthwaite
degrees of freedom and intervals, use independent computation only.

## Limitations

- methodval is not a validated or GxP-qualified computerised system. If you use its numbers in
  a regulated setting, qualify it under your own procedures. You remain responsible for your
  validation protocol, acceptance criteria and conclusions.
- It does not judge acceptability: it applies no acceptance criteria. Those belong in the
  protocol written before the study (ICH Q2(R2) 2.1).
- Out of scope for 0.1: specificity, robustness, method comparison and transfer (equivalence
  tests, Deming or Passing-Bablok regression), non-linear (for example four-parameter logistic)
  and multivariate calibration, combined accuracy-and-precision criteria (3.3.3), and
  bioanalytical (ICH M10) run acceptance.
- Nested designs only: crossed factors (for example every analyst on every day) are not
  modelled; such data can be analysed with one combined grouping factor, which estimates the
  between-group component without separating its sources.
- The signal-to-noise approach takes signal and noise as given; it does not measure noise from
  a chromatogram.

## License

MIT
