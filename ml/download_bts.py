"""
One-command batch downloader for US BTS On-Time Performance monthly CSVs.

Usage:
  .venv-train/bin/python -m ml.download_bts --start 2025-01 --end 2025-06
  .venv-train/bin/python -m ml.download_bts --year 2025
  .venv-train/bin/python -m ml.download_bts --months 2025-06,2025-07,2025-08
"""

from __future__ import annotations

import argparse
from pathlib import Path
import zipfile
import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
BTS_RAW_DIR = ROOT_DIR / "ml" / "data" / "bts_raw"
PREZIP_URL_TEMPLATE = (
    "https://transtats.bts.gov/PREZIP/"
    "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
)


def expand_month_range(start_ym: str, end_ym: str) -> list[tuple[int, int]]:
    sy, sm = map(int, start_ym.split("-"))
    ey, em = map(int, end_ym.split("-"))
    if (sy, sm) > (ey, em):
        raise ValueError(f"--start ({start_ym}) must be <= --end ({end_ym})")
    out: list[tuple[int, int]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def download_month(
    year: int,
    month: int,
    out_dir: Path = BTS_RAW_DIR,
    keep_zip: bool = False,
    force: bool = False,
) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_target = out_dir / f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.csv"
    if csv_target.exists() and not force:
        print(f"[skip] {csv_target.name} already exists ({csv_target.stat().st_size / 1e6:.1f} MB)")
        return csv_target

    url = PREZIP_URL_TEMPLATE.format(year=year, month=month)
    zip_target = out_dir / f"bts_{year}_{month:02d}.zip"

    print(f"[fetch] {year}-{month:02d} -> {url}")
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        with client.stream("GET", url) as resp:
            if resp.status_code == 404:
                print(f"[404]   {year}-{month:02d} not published on BTS PREZIP yet, skipping.")
                return None
            resp.raise_for_status()
            total_bytes = int(resp.headers.get("Content-Length", "0"))
            written = 0
            with zip_target.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                    fh.write(chunk)
                    written += len(chunk)
            mb = written / 1e6
            exp_mb = total_bytes / 1e6 if total_bytes else mb
            print(f"[ok]    Downloaded {mb:.1f} / {exp_mb:.1f} MB")

    extracted_csv: Path | None = None
    with zipfile.ZipFile(zip_target, "r") as zf:
        csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError(f"No CSV found inside {zip_target}")
        member = csv_members[0]
        with zf.open(member) as src, csv_target.open("wb") as dst:
            while buf := src.read(1024 * 1024):
                dst.write(buf)
        extracted_csv = csv_target

    if not keep_zip and zip_target.exists():
        zip_target.unlink()

    print(f"[ready] Extracted {extracted_csv.name} ({extracted_csv.stat().st_size / 1e6:.1f} MB)")
    return extracted_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-download US BTS On-Time Performance monthly CSVs.")
    parser.add_argument("--start", type=str, help="Start month YYYY-MM (e.g., 2025-01)")
    parser.add_argument("--end", type=str, help="End month YYYY-MM (e.g., 2025-06)")
    parser.add_argument("--year", type=int, help="Download all 12 months of a given year (e.g., 2025)")
    parser.add_argument("--months", type=str, help="Comma-separated YYYY-MM list (e.g., 2025-06,2025-07)")
    parser.add_argument("--out-dir", type=Path, default=BTS_RAW_DIR, help="Destination directory for CSVs")
    parser.add_argument("--keep-zips", action="store_true", help="Keep downloaded .zip archives after extraction")
    parser.add_argument("--force", action="store_true", help="Re-download even if CSV already exists")
    args = parser.parse_args()

    targets: list[tuple[int, int]] = []
    if args.months:
        for token in args.months.split(","):
            y, m = map(int, token.strip().split("-"))
            targets.append((y, m))
    elif args.year:
        targets = [(args.year, m) for m in range(1, 13)]
    elif args.start and args.end:
        targets = expand_month_range(args.start, args.end)
    else:
        # Sensible default: 3 recent summer months (~2M flights, ~80 MB zipped)
        targets = expand_month_range("2025-06", "2025-08")

    saved: list[Path] = []
    for y, m in targets:
        path = download_month(y, m, out_dir=args.out_dir, keep_zip=args.keep_zips, force=args.force)
        if path is not None:
            saved.append(path)

    print(f"\nDone! {len(saved)} monthly CSV file(s) ready in {args.out_dir}")
    if saved:
        print(f"Train on them with:\n  .venv-train/bin/python -m ml.train --csv \"{args.out_dir}/*.csv\"")


if __name__ == "__main__":
    main()
