import hashlib
import json
import math

import pandas as pd
import pytest

from nvda.data import bars_to_frame, canonical_json, canonical_sha256, frame_to_bars, load_dataset
from nvda.history import merge_history

B1 = {"date": "2025-03-05", "open": 119.0, "high": 122.0, "low": 118.0, "close": 120.0, "volume": 200000000}
B2 = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000}


def test_canonical_known_vector():
    expected_text = (
        '[{"close":120.0,"date":"2025-03-05","high":122.0,"low":118.0,"open":119.0,"volume":200000000},'
        '{"close":123.0,"date":"2025-03-06","high":124.0,"low":119.0,"open":120.0,"volume":210000000}]'
    )
    # input out of order: canonical form sorts by date
    assert canonical_json([B2, B1]) == expected_text
    ref = json.dumps([B1, B2], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert ref == expected_text
    assert canonical_sha256([B2, B1]) == hashlib.sha256(expected_text.encode("utf-8")).hexdigest()
    # independently computed with: printf %s "<expected_text>" | sha256sum
    assert canonical_sha256([B1, B2]) == "3b72051ec01f078b09feb091a177ace0b303413b058da5d5fb0c6c022e613845"
    assert len(canonical_sha256([B1])) == 64 and canonical_sha256([B1]).islower()


def test_canonical_duplicate_dates_stable():
    a = dict(B1, close=120.0)
    b = dict(B1, close=121.0)
    ja = canonical_json([B2, a, b])
    jb = canonical_json([B2, b, a])
    assert ja != jb  # received order of same-date rows is preserved
    assert ja.index('"close":120.0') < ja.index('"close":121.0')


def test_canonical_nan_and_unserializable_none():
    assert canonical_sha256([dict(B1, close=float("nan"))]) is None
    assert canonical_sha256([dict(B1, close=float("inf"))]) is None
    assert canonical_sha256([dict(B1, close=object())]) is None


def test_canonical_adversarial_rows_do_not_crash():
    h = canonical_sha256([B2, {"open": 1}, "junk", None, B1])
    assert isinstance(h, str)


def test_canonical_utf8_not_ascii_escaped():
    assert "é" in canonical_json([dict(B1, note="é")])


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_load_raw_multiticker(tmp_path):
    p = _write(
        tmp_path,
        "raw.csv",
        "date,open,high,low,close,volume,Name\n"
        "2013-02-11,1,2,0.5,1.5,100,NVDA\n"
        "2013-02-08,10,11,9,10.5,500,AAL\n"
        "2013-02-08,1,2,0.5,1.2,90,NVDA\n",
    )
    df = load_dataset(p)
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert list(df["date"]) == ["2013-02-08", "2013-02-11"]
    assert list(df["volume"]) == [90, 100]


def test_load_nvda_only_keeps_invalid_rows(tmp_path):
    p = _write(
        tmp_path,
        "nvda.csv",
        "date,open,high,low,close,volume\n2013-02-08,1,2,0.5,1.2,90\n2013-02-11,,2,0.5,1.5,-5\n",
    )
    df = load_dataset(p)
    assert len(df) == 2  # loader does not drop; validation does
    assert math.isnan(df.loc[1, "open"])


def test_load_missing_column(tmp_path):
    p = _write(tmp_path, "bad.csv", "date,open,high,low,close\n2013-02-08,1,2,0.5,1.2\n")
    with pytest.raises(ValueError):
        load_dataset(p)


def test_frame_bars_roundtrip():
    df = bars_to_frame([B2, B1])
    assert list(df["date"]) == ["2025-03-05", "2025-03-06"]
    bars = frame_to_bars(df)
    assert bars == [B1, B2]
    assert isinstance(bars[0]["volume"], int) and isinstance(bars[0]["close"], float)
    assert canonical_sha256(bars) == canonical_sha256([B1, B2])


def test_merge_history_repair_and_newly_invalid():
    base = bars_to_frame(
        [
            {"date": "2025-03-03", "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 1},
            {"date": "2025-03-04", "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.6, "volume": 2},
            {"date": "2025-03-05", "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.7, "volume": 3},
        ]
    )
    # snapshot covers 03-04 (now invalid -> removed), 03-05 (repaired), 03-06 (new)
    snap_valid = bars_to_frame(
        [
            {"date": "2025-03-05", "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.9, "volume": 30},
            {"date": "2025-03-06", "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.8, "volume": 4},
        ]
    )
    merged = merge_history(base, snap_valid, {"2025-03-04", "2025-03-05", "2025-03-06"})
    assert list(merged["date"]) == ["2025-03-03", "2025-03-05", "2025-03-06"]
    assert merged.set_index("date").loc["2025-03-05", "close"] == 1.9
    assert merged.set_index("date").loc["2025-03-05", "volume"] == 30
    assert merged["date"].is_unique and merged["date"].is_monotonic_increasing


def test_merge_history_empty_snapshot_keeps_base():
    base = bars_to_frame([B1, B2])
    merged = merge_history(base, bars_to_frame([]), set())
    pd.testing.assert_frame_equal(merged, base)
