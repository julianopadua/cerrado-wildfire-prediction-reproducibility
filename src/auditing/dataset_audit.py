# src/auditing/dataset_audit.py
"""Generic source-dataset audit.

Loads one or more CSV files, computes per-file and aggregated quality metrics,
and writes a single Markdown report. Designed to be reused on every raw source
in the project (BDQueimadas yearly CSVs, CNUC metadata, future GEE exports).

Checks performed per file:
- Encoding and separator that successfully parsed the file.
- Shape (rows, columns).
- Whole-row duplicate count.
- Optional key-based duplicate count (--key-cols col1 col2 ...).
- Per-column dtype inferred by pandas, plus an attempted datetime parse for
  object columns whose name contains a date-ish keyword.
- Per-column null count, empty-string / whitespace-only count for object
  columns, sentinel-null count (NA, NULL, -999, -9999), unique count, and a
  small sample of non-null values.
- Numeric and datetime range when applicable.

Cross-file checks:
- Schema (column name set) consistency.
- Per-column dtype consistency across files.
- Aggregate row count and date-range coverage when a primary datetime column
  is provided (--datetime-col).

Run:
    python -m src.auditing.dataset_audit \\
        --label bdqueimadas \\
        --glob 'data/raw/bdqueimadas/csv/*.csv' \\
        --output reports/audits/bdqueimadas.md \\
        --key-cols id_bdq \\
        --datetime-col data_pas
"""

from __future__ import annotations

import argparse
import glob as _glob
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

SENTINEL_NULL_TOKENS = {"NA", "N/A", "NULL", "NaN", "-999", "-9999"}
DATETIME_NAME_HINTS = ("date", "datetime", "data", "timestamp", "dt_")
SAMPLE_VALUES_MAX = 5
ENCODING_CANDIDATES = ("utf-8", "utf-8-sig", "latin-1")
SEP_CANDIDATES = (",", ";", "\t", "|")
logger = get_logger(__name__)


@dataclass
class ColumnReport:
    name: str
    dtype: str
    nulls: int
    null_pct: float
    empties: int
    sentinels: int
    n_unique: int
    samples: list[str]
    numeric_min: float | None = None
    numeric_max: float | None = None
    numeric_mean: float | None = None
    datetime_min: str | None = None
    datetime_max: str | None = None
    parsed_as_datetime: bool = False


@dataclass
class FileReport:
    path: str
    rows: int
    cols: int
    encoding: str
    sep: str
    duplicate_rows: int
    key_duplicates: int | None
    columns: list[ColumnReport] = field(default_factory=list)
    error: str | None = None


def _read_csv_robust(path: Path) -> tuple[pd.DataFrame, str, str]:
    last_error: Exception | None = None
    for encoding in ENCODING_CANDIDATES:
        for sep in SEP_CANDIDATES:
            try:
                df = pd.read_csv(
                    path, encoding=encoding, sep=sep, dtype=str, low_memory=False
                )
                if df.shape[1] > 1:
                    return df, encoding, sep
            except Exception as exc:
                last_error = exc
    raise RuntimeError(f"Could not parse {path}: {last_error}")


def _is_string_like(series: pd.Series) -> bool:
    return series.dtype == "object" or pd.api.types.is_string_dtype(series)


def _infer_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Re-infer numeric / datetime types from a string-typed dataframe.

    The reader pulls everything as object to keep encoding stable; here we let
    pandas downcast where it can, so the audit reflects the dataset's intended
    types rather than the reader's lowest-common denominator.
    """
    out = df.copy()
    for col in out.columns:
        if _is_string_like(out[col]):
            s = out[col].astype("string").str.strip()
        else:
            s = out[col]
        # Try numeric coercion first (no NaN inflation from non-numeric values).
        numeric = pd.to_numeric(s, errors="coerce")
        if numeric.notna().sum() >= max(1, int(0.95 * s.notna().sum())):
            out[col] = numeric
            continue
        out[col] = s
    return out


def _try_parse_datetime(series: pd.Series, name: str) -> tuple[pd.Series | None, bool]:
    if not _is_string_like(series):
        return None, False
    if not any(hint in name.lower() for hint in DATETIME_NAME_HINTS):
        return None, False
    parsed = pd.to_datetime(series, errors="coerce", utc=False)
    success_ratio = parsed.notna().sum() / max(1, series.notna().sum())
    if success_ratio >= 0.95:
        return parsed, True
    return None, False


def _format_samples(series: pd.Series) -> list[str]:
    non_null = series.dropna()
    if non_null.empty:
        return []
    sampled = non_null.iloc[:SAMPLE_VALUES_MAX].astype(str).tolist()
    return [s if len(s) <= 60 else s[:57] + "..." for s in sampled]


def _column_report(name: str, raw: pd.Series, typed: pd.Series) -> ColumnReport:
    rows = len(typed)
    nulls = int(typed.isna().sum())
    null_pct = (nulls / rows * 100.0) if rows else 0.0

    if _is_string_like(raw):
        stripped = raw.astype("string").str.strip()
        empties = int(((stripped == "") | stripped.isna()).sum() - raw.isna().sum())
        empties = max(empties, 0)
        sentinels = int(stripped.isin(SENTINEL_NULL_TOKENS).sum())
    else:
        empties = 0
        sentinels = 0

    parsed_dt, parsed_ok = _try_parse_datetime(raw, name)
    if parsed_ok and parsed_dt is not None:
        report = ColumnReport(
            name=name,
            dtype=f"datetime64 (parsed from {raw.dtype})",
            nulls=int(parsed_dt.isna().sum()),
            null_pct=float(parsed_dt.isna().sum() / rows * 100.0) if rows else 0.0,
            empties=empties,
            sentinels=sentinels,
            n_unique=int(parsed_dt.dropna().nunique()),
            samples=_format_samples(raw),
            datetime_min=str(parsed_dt.min()) if parsed_dt.notna().any() else None,
            datetime_max=str(parsed_dt.max()) if parsed_dt.notna().any() else None,
            parsed_as_datetime=True,
        )
        return report

    base = ColumnReport(
        name=name,
        dtype=str(typed.dtype),
        nulls=nulls,
        null_pct=null_pct,
        empties=empties,
        sentinels=sentinels,
        n_unique=int(typed.dropna().nunique()),
        samples=_format_samples(typed),
    )

    if pd.api.types.is_numeric_dtype(typed):
        non_null = typed.dropna()
        if not non_null.empty:
            base.numeric_min = float(non_null.min())
            base.numeric_max = float(non_null.max())
            base.numeric_mean = float(non_null.mean())
    return base


def audit_file(path: Path, key_cols: list[str] | None) -> FileReport:
    raw_df, encoding, sep = _read_csv_robust(path)
    typed_df = _infer_dtypes(raw_df)

    duplicate_rows = int(typed_df.duplicated().sum())
    key_dups: int | None
    if key_cols:
        present = [c for c in key_cols if c in typed_df.columns]
        if present:
            key_dups = int(typed_df.duplicated(subset=present).sum())
        else:
            key_dups = None
    else:
        key_dups = None

    cols = [_column_report(c, raw_df[c], typed_df[c]) for c in raw_df.columns]
    return FileReport(
        path=str(path),
        rows=raw_df.shape[0],
        cols=raw_df.shape[1],
        encoding=encoding,
        sep=repr(sep),
        duplicate_rows=duplicate_rows,
        key_duplicates=key_dups,
        columns=cols,
    )


def _format_pct(num: float) -> str:
    if num == 0:
        return "0"
    return f"{num:.4f}".rstrip("0").rstrip(".")


def _md_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        out.append("| " + " | ".join(r) + " |")
    return out


def _column_table_rows(cols: list[ColumnReport]) -> list[list[str]]:
    rows: list[list[str]] = []
    for c in cols:
        sample = ", ".join(c.samples) if c.samples else ""
        if len(sample) > 80:
            sample = sample[:77] + "..."
        extra = ""
        if c.numeric_min is not None:
            extra = (
                f"min={c.numeric_min:g}, max={c.numeric_max:g}, mean={c.numeric_mean:g}"
            )
        elif c.datetime_min is not None:
            extra = f"min={c.datetime_min}, max={c.datetime_max}"
        rows.append(
            [
                c.name,
                c.dtype,
                f"{c.nulls} ({_format_pct(c.null_pct)}%)",
                str(c.empties),
                str(c.sentinels),
                str(c.n_unique),
                sample,
                extra,
            ]
        )
    return rows


def _summarise_cross_file(reports: list[FileReport]) -> dict[str, Any]:
    schemas = {tuple(c.name for c in r.columns) for r in reports if r.error is None}
    schema_consistent = len(schemas) == 1

    dtype_by_col: dict[str, set[str]] = {}
    for r in reports:
        if r.error:
            continue
        for c in r.columns:
            dtype_by_col.setdefault(c.name, set()).add(c.dtype)
    dtype_inconsistencies = {
        col: sorted(dt) for col, dt in dtype_by_col.items() if len(dt) > 1
    }

    total_rows = sum(r.rows for r in reports)
    return {
        "schema_consistent": schema_consistent,
        "schemas": [list(s) for s in schemas],
        "dtype_inconsistencies": dtype_inconsistencies,
        "total_rows": total_rows,
    }


def _datetime_coverage(
    reports: list[FileReport], datetime_col: str | None
) -> tuple[str | None, str | None]:
    if not datetime_col:
        return None, None
    mins, maxs = [], []
    for r in reports:
        for c in r.columns:
            if c.name == datetime_col and c.datetime_min:
                mins.append(c.datetime_min)
                maxs.append(c.datetime_max)
    if not mins:
        return None, None
    return min(mins), max(maxs)


def render_markdown(
    label: str,
    reports: list[FileReport],
    key_cols: list[str] | None,
    datetime_col: str | None,
) -> str:
    summary = _summarise_cross_file(reports)
    dt_min, dt_max = _datetime_coverage(reports, datetime_col)

    lines: list[str] = []
    lines.append(f"# Dataset Audit: {label}")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Files audited: {len(reports)}")
    lines.append(f"- Total rows: {summary['total_rows']:,}")
    lines.append(
        f"- Schema consistent across files: {'yes' if summary['schema_consistent'] else 'NO'}"
    )
    if key_cols:
        lines.append(f"- Key columns for duplicate check: `{', '.join(key_cols)}`")
    if datetime_col:
        lines.append(f"- Primary datetime column: `{datetime_col}`")
        if dt_min and dt_max:
            lines.append(f"- Datetime coverage: {dt_min} to {dt_max}")
    lines.append("")

    if not summary["schema_consistent"] or summary["dtype_inconsistencies"]:
        lines.append("## Cross-file consistency")
        lines.append("")
        if not summary["schema_consistent"]:
            lines.append("Schema mismatch across files. Distinct column sets observed:")
            for sch in summary["schemas"]:
                lines.append(f"- {sch}")
            lines.append("")
        if summary["dtype_inconsistencies"]:
            lines.append("Per-column dtype inconsistencies:")
            for col, dtypes in summary["dtype_inconsistencies"].items():
                lines.append(f"- `{col}`: {dtypes}")
            lines.append("")

    if reports:
        first = next((r for r in reports if not r.error), reports[0])
        if not first.error:
            lines.append("## Schema")
            lines.append("")
            lines.extend(
                _md_table(
                    ["column", "dtype"], [[c.name, c.dtype] for c in first.columns]
                )
            )
            lines.append("")

    lines.append("## Per-file reports")
    lines.append("")
    for r in reports:
        lines.append(f"### {Path(r.path).name}")
        lines.append("")
        if r.error:
            lines.append(f"- ERROR: {r.error}")
            lines.append("")
            continue
        dup_pct = (r.duplicate_rows / r.rows * 100.0) if r.rows else 0.0
        lines.append(f"- Path: `{r.path}`")
        lines.append(f"- Encoding: `{r.encoding}`  -  Separator: {r.sep}")
        lines.append(f"- Shape: {r.rows:,} rows x {r.cols} columns")
        lines.append(
            f"- Duplicate rows (full): {r.duplicate_rows:,} ({_format_pct(dup_pct)}%)"
        )
        if r.key_duplicates is not None:
            kdup_pct = (r.key_duplicates / r.rows * 100.0) if r.rows else 0.0
            lines.append(
                f"- Duplicate rows on key {key_cols}: {r.key_duplicates:,} ({_format_pct(kdup_pct)}%)"
            )
        lines.append("")
        lines.extend(
            _md_table(
                [
                    "column",
                    "dtype",
                    "nulls",
                    "empties",
                    "sentinels",
                    "n_unique",
                    "samples",
                    "stats",
                ],
                _column_table_rows(r.columns),
            )
        )
        lines.append("")
    return "\n".join(lines) + "\n"


def _expand_inputs(globs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for g in globs:
        matched = sorted(_glob.glob(g, recursive=True))
        if not matched:
            logger.info(f"[warn] glob '{g}' matched no files")
        paths.extend(Path(m) for m in matched)
    seen, unique = set(), []
    for p in paths:
        if p in seen:
            continue
        seen.add(p)
        unique.append(p)
    return unique


def run(
    label: str,
    inputs: list[Path],
    output: Path,
    key_cols: list[str] | None,
    datetime_col: str | None,
) -> Path:
    if not inputs:
        raise RuntimeError("No input files to audit")
    reports: list[FileReport] = []
    for path in inputs:
        logger.info(f"[audit] {path}")
        try:
            reports.append(audit_file(path, key_cols))
        except Exception as exc:
            reports.append(
                FileReport(
                    path=str(path),
                    rows=0,
                    cols=0,
                    encoding="?",
                    sep="?",
                    duplicate_rows=0,
                    key_duplicates=None,
                    error=str(exc),
                )
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_markdown(label, reports, key_cols, datetime_col), encoding="utf-8"
    )
    logger.info(f"[done] report written to {output}")
    return output


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generic CSV-dataset audit producing a Markdown report."
    )
    p.add_argument(
        "--label", required=True, help="Dataset label used in the report title."
    )
    p.add_argument(
        "--glob",
        action="append",
        default=[],
        help="Glob pattern for input CSV files. May be passed multiple times.",
    )
    p.add_argument(
        "--input",
        action="append",
        default=[],
        type=Path,
        help="Explicit CSV path. May be passed multiple times.",
    )
    p.add_argument("--output", type=Path, required=True, help="Markdown report path.")
    p.add_argument(
        "--key-cols",
        nargs="*",
        default=None,
        help="Columns to test for key-based duplicates.",
    )
    p.add_argument(
        "--datetime-col",
        type=str,
        default=None,
        help="Primary datetime column to summarise coverage.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_argparser().parse_args(argv)
    inputs = _expand_inputs(args.glob) + list(args.input)
    if not inputs:
        logger.info("[fail] no inputs (use --glob and/or --input)")
        return 1
    try:
        run(args.label, inputs, args.output, args.key_cols, args.datetime_col)
    except Exception as exc:
        logger.info(f"[fail] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
