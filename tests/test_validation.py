import pytest

from nvda.validation import validate_bars


def bar(date, o=120.0, h=124.0, lo=119.0, c=123.0, v=210000000):
    return {"date": date, "open": o, "high": h, "low": lo, "close": c, "volume": v}


DATES = ["2025-03-04", "2025-03-05", "2025-03-06"]


def clean():
    return [bar(d) for d in DATES]


def test_clean_snapshot():
    r = validate_bars(clean(), "2025-03-06")
    assert r.issues == []
    assert r.latest_valid and r.n_received == 3 and r.n_valid == 3
    assert list(r.valid.columns) == ["date", "open", "high", "low", "close", "volume"]
    assert str(r.valid["volume"].dtype) == "int64"


@pytest.mark.parametrize(
    "field,value,rule",
    [
        ("close", None, "non_numeric"),
        ("close", "123.0", "non_numeric"),
        ("open", True, "non_numeric"),
        ("high", float("nan"), "non_numeric"),
        ("low", float("inf"), "non_numeric"),
        ("close", 0.0, "non_positive_price"),
        ("low", -1.0, "non_positive_price"),
        ("volume", -1, "bad_volume"),
        ("volume", 1.5, "bad_volume"),
        ("volume", True, "bad_volume"),
        ("volume", "100", "bad_volume"),
        ("volume", None, "bad_volume"),
        ("volume", float("nan"), "bad_volume"),
        ("date", "2025-02-30", "bad_date"),
        ("date", "06/03/2025", "bad_date"),
        ("date", 20250305, "bad_date"),
        ("date", None, "bad_date"),
    ],
)
def test_row_rules(field, value, rule):
    bars = clean()
    bars[1][field] = value
    r = validate_bars(bars, "2025-03-06")
    assert rule in r.rules
    assert r.n_valid == 2
    assert "2025-03-05" not in set(r.valid["date"])
    assert r.latest_valid  # middle-row problem does not invalidate the as_of bar


@pytest.mark.parametrize(
    "o,h,lo,c",
    [
        (125.0, 124.0, 119.0, 123.0),  # open > high
        (118.0, 124.0, 119.0, 123.0),  # open < low
        (120.0, 124.0, 119.0, 125.0),  # close > high
        (120.0, 124.0, 119.0, 118.0),  # close < low
        (120.0, 118.0, 119.0, 118.5),  # low > high
    ],
)
def test_ohlc_rules(o, h, lo, c):
    bars = clean()
    bars[2] = bar("2025-03-06", o, h, lo, c)
    r = validate_bars(bars, "2025-03-06")
    assert "ohlc_inconsistent" in r.rules
    assert not r.latest_valid
    assert "latest_invalid" in r.rules


def test_volume_zero_and_integral_float_accepted():
    bars = clean()
    bars[0]["volume"] = 0
    bars[1]["volume"] = 2.1e8  # JSON number that is integral
    r = validate_bars(bars, "2025-03-06")
    assert r.issues == []
    assert list(r.valid["volume"]) == [0, 210000000, 210000000]


def test_integer_prices_accepted():
    bars = clean()
    bars[0].update(open=120, high=124, low=119, close=123)
    assert validate_bars(bars, "2025-03-06").issues == []


def test_missing_key_and_not_object():
    bars = clean()
    del bars[0]["volume"]
    bars.insert(1, "junk")
    bars.insert(1, None)
    r = validate_bars(bars, "2025-03-06")
    assert {"missing_key", "not_object"} <= r.rules
    assert r.n_received == 5 and r.n_valid == 2


def test_extra_keys_ignored():
    bars = clean()
    bars[0]["vwap"] = 1.0
    r = validate_bars(bars, "2025-03-06")
    assert r.issues == [] and r.n_valid == 3


def test_duplicate_identical_kept_once():
    bars = clean()
    bars.insert(2, dict(bars[1]))
    r = validate_bars(bars, "2025-03-06")
    assert r.rules == {"duplicate_identical"}
    assert r.n_valid == 3 and r.valid["date"].is_unique and r.latest_valid


def test_duplicate_conflict_drops_all_copies():
    bars = clean()
    bars.insert(2, dict(bars[1], close=121.0))
    r = validate_bars(bars, "2025-03-06")
    assert "duplicate_conflict" in r.rules
    assert "2025-03-05" not in set(r.valid["date"]) and r.n_valid == 2


def test_duplicate_conflict_on_as_of_invalidates_latest():
    bars = clean()
    bars.append(dict(bars[2], volume=1))
    r = validate_bars(bars, "2025-03-06")
    assert "duplicate_conflict" in r.rules and not r.latest_valid


def test_type_differing_duplicates_conflict():
    bars = clean()
    bars.insert(2, dict(bars[1], volume=True if bars[1]["volume"] == 1 else str(bars[1]["volume"])))
    assert "duplicate_conflict" in validate_bars(bars, "2025-03-06").rules


def test_non_ascending_is_flagged_and_sorted():
    bars = clean()
    bars[0], bars[1] = bars[1], bars[0]
    r = validate_bars(bars, "2025-03-06")
    assert "not_ascending" in r.rules
    assert list(r.valid["date"]) == DATES and r.latest_valid


def test_as_of_mismatch_missing_latest():
    r = validate_bars(clean()[:2], "2025-03-06")
    assert "as_of_mismatch" in r.rules and not r.latest_valid


def test_future_bar_beyond_as_of():
    r = validate_bars(clean(), "2025-03-05")
    assert {"as_of_mismatch", "future_date"} <= r.rules
    assert "2025-03-06" not in set(r.valid["date"])
    assert r.latest_valid  # the as_of bar itself is fine


def test_as_of_none_uses_last_bar():
    assert validate_bars(clean(), None).latest_valid
    bars = clean()
    bars[2]["close"] = None
    assert not validate_bars(bars, None).latest_valid


def test_bad_payload_and_empty():
    r = validate_bars({"bars": []}, "2025-03-06")
    assert "bad_payload" in r.rules and r.n_valid == 0 and not r.latest_valid
    r = validate_bars([], "2025-03-06")
    assert "as_of_mismatch" in r.rules and r.n_valid == 0 and len(r.valid) == 0


@pytest.mark.parametrize("vol", [1e300, 10**20, 2**63, -(10**20)])
def test_huge_volume_rejected_without_overflow(vol):
    bars = clean()
    bars[1]["volume"] = vol
    r = validate_bars(bars, "2025-03-06")
    assert "bad_volume" in r.rules and r.n_valid == 2


def test_roll_no_read_in_offline_mode():
    from nvda.config import load_settings

    s = load_settings({"DATA_MODE": "offline", "ROLL_NO": "022I-1097"})
    assert s.roll_no == "022I-1097" and s.data_mode == "offline"
    assert load_settings({}).roll_no is None
