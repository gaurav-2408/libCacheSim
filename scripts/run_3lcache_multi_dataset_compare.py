from __future__ import annotations

import argparse
import csv
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = REPO_ROOT / "_build"
MANIFEST_PATH = REPO_ROOT / "scripts" / "3lcache_datasets_manifest.csv"
OUTPUT_PATH = BUILD_DIR / "result" / "3lcache-multi-dataset-summary.csv"
MODELS = ("lightgbm", "xgboost", "randomforest", "hybrid")
SUMMARY_FIELDS = (
    "miss_ratio_mean",
    "byte_miss_ratio_mean",
    "runtime_sec_mean",
    "throughput_mqps_mean",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 3LCache for all datasets in the manifest and generate one summary CSV."
    )
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument("--cache-size", default="1gb")
    parser.add_argument("--num-req", default="")
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip rows whose trace files are not present locally.",
    )
    return parser.parse_args()


def safe_float(value: str | None) -> float | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        out = float(value)
    except ValueError:
        return None
    return None if math.isnan(out) else out


def normalize_row(row: dict[str, str]) -> dict[str, str]:
    return {key: (value or "").strip() for key, value in row.items()}


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return [normalize_row(row) for row in csv.DictReader(fh)]


def resolve_trace(trace_path: str) -> Path:
    return (BUILD_DIR / trace_path).resolve()


def side_by_side_path(trace_path: str) -> Path:
    return BUILD_DIR / "result" / f"{Path(trace_path).name}.cachesim.3lcache-side-by-side.csv"


def load_latest_side_by_side_row(path: Path, trace_path: str) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for row in reversed(rows):
        if row.get("trace_path") == trace_path:
            return row
    raise ValueError(f"no row for {trace_path} in {path}")


def run_one_dataset(trace_path: str, trace_type: str, trace_type_params: str, cache_size: str, num_req: str) -> None:
    args = ["./scripts/run_3lcache_model_compare.sh", trace_path, trace_type, cache_size]
    if num_req:
        args.append(num_req)

    if os.name == "nt":
        repo_wsl = windows_to_wsl_path(REPO_ROOT)
        quoted_args = " ".join(shlex.quote(arg) for arg in args)
        prefix = ""
        if trace_type_params:
            prefix = f"TRACE_TYPE_PARAMS={shlex.quote(trace_type_params)} "
        command = f"cd {shlex.quote(repo_wsl)} && {prefix}bash {quoted_args}"
        subprocess.run(["wsl.exe", "bash", "-lc", command], check=True)
        return

    cmd = ["bash", *args]
    env = os.environ.copy()
    if trace_type_params:
        env["TRACE_TYPE_PARAMS"] = trace_type_params
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True, env=env)


def windows_to_wsl_path(path: Path) -> str:
    path_str = str(path.resolve())
    drive = path_str[0].lower()
    suffix = path_str[2:].replace("\\", "/")
    return f"/mnt/{drive}{suffix}"


def empty_summary_row(dataset_name: str, trace_path: str, trace_type: str, status: str) -> dict[str, str]:
    row = {
        "dataset": dataset_name,
        "trace_path": trace_path,
        "trace_type": trace_type,
        "status": status,
    }
    for model in MODELS:
        for field in SUMMARY_FIELDS:
            row[f"{model}_{field}"] = ""
    return row


def dataset_summary_row(dataset: dict[str, str], aggregate_row: dict[str, str]) -> dict[str, str]:
    row = {
        "dataset": dataset["dataset_name"],
        "trace_path": dataset["trace_path"],
        "trace_type": dataset["trace_type"],
        "status": "ok",
    }
    for model in MODELS:
        for field in SUMMARY_FIELDS:
            row[f"{model}_{field}"] = aggregate_row.get(f"{model}_{field}", "")
    return row


def average_row(rows: list[dict[str, str]], fieldnames: list[str]) -> dict[str, str]:
    avg = {field: "" for field in fieldnames}
    avg["dataset"] = "AVERAGE"
    avg["status"] = "computed_over_numeric_columns"
    for field in fieldnames:
        if field in {"dataset", "trace_path", "trace_type", "status"}:
            continue
        values = [safe_float(row.get(field)) for row in rows]
        values = [value for value in values if value is not None]
        if values:
            avg[field] = f"{sum(values) / len(values):.6f}"
    return avg


def write_summary(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["dataset", "trace_path", "trace_type", "status"]
    for model in MODELS:
        for field in SUMMARY_FIELDS:
            fieldnames.append(f"{model}_{field}")
    final_rows = list(rows)
    final_rows.append(average_row(rows, fieldnames))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(final_rows)


def main() -> int:
    args = parse_args()
    manifest_rows = read_manifest(Path(args.manifest))
    summary_rows: list[dict[str, str]] = []

    for dataset in manifest_rows:
        trace_path = dataset["trace_path"]
        trace_type = dataset["trace_type"]
        trace_type_params = dataset["trace_type_params"]
        dataset_name = dataset["dataset_name"]

        if not resolve_trace(trace_path).exists():
            status = "missing"
            print(f"[skip] {dataset_name}: trace not found at {trace_path}")
            if not args.skip_missing:
                summary_rows.append(empty_summary_row(dataset_name, trace_path, trace_type, status))
            continue

        print(f"[run] {dataset_name}: {trace_path}")
        run_one_dataset(trace_path, trace_type, trace_type_params, args.cache_size, args.num_req)
        aggregate_row = load_latest_side_by_side_row(side_by_side_path(trace_path), trace_path)
        summary_rows.append(dataset_summary_row(dataset, aggregate_row))

    write_summary(Path(args.output), summary_rows)
    print(Path(args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
