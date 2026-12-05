"""Ingest the raw development CSV into data/nvda.csv (NVDA only, contract columns).

Usage: uv run python scripts/ingest.py [--raw PATH] [--out data/nvda.csv] [--through YYYY-MM-DD]
Accepts the raw multi-ticker S&P 500 file (``Name`` column) or an NVDA-only CSV.
``--through`` truncates to rows with date <= the given date (used for DVC v1).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda.data import canonical_sha256, frame_to_bars, load_dataset  # noqa: E402
from nvda.validation import validate_bars  # noqa: E402

DEFAULT_RAW = Path(__file__).resolve().parents[2] / "all_stocks_5yr.csv"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out", type=Path, default=Path("data/nvda.csv"))
    ap.add_argument("--through", default=None)
    args = ap.parse_args(argv)

    if not args.raw.is_file():
        print(f"error: raw dataset not found: {args.raw} (pass --raw PATH)", file=sys.stderr)
        return 2
    df = load_dataset(args.raw)
    if args.through:
        df = df[df["date"] <= args.through].reset_index(drop=True)
    bars = frame_to_bars(df)
    result = validate_bars(bars, as_of=None)
    if result.issues:
        for issue in result.issues[:20]:
            print(f"issue: {issue}", file=sys.stderr)
    out = result.valid  # normalized: float prices, int volume, sorted unique dates
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False, lineterminator="\n")
    print(
        f"wrote {args.out}: rows={len(out)} dropped={len(df) - len(out)} "
        f"range={out['date'].iloc[0]}..{out['date'].iloc[-1]} canonical_sha256={canonical_sha256(frame_to_bars(out))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
