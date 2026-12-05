# Data versions (DVC)

Source: instructor development CSV `all_stocks_5yr.csv` (multi-ticker S&P 500, extra `Name` column).
`scripts/ingest.py` keeps `Name == "NVDA"`, emits `date,open,high,low,close,volume` (volume int), sorted by date,
after passing every row through `nvda.validation.validate_bars` (0 rows dropped for NVDA).

DVC remote: `localstore` -> `dvc-store/` (relative path, **committed to Git** as the packaged cache), default remote.
`data/nvda.csv` itself is git-ignored (`data/.gitignore`); Git tracks only the pointer `data/nvda.csv.dvc`.

| Version | Pointer | DVC md5 | Size (B) | Rows | Date range | File sha256 | Canonical bars sha256 (README JSON) |
|---|---|---|---|---|---|---|---|
| v1 (initial training snapshot) | `data/versions/nvda_v1.dvcref` | `fff034de8dd6e988811681b7c199d596` | 42397 | 982 | 2013-02-08 .. 2016-12-30 | `e457b2cdfe5b710a82a1e80bf5f2ffc6a020f4c5e87192d7f2242387db884cd8` | `c6179c0af1710230a3cb47b51306883f75afce509cb0054730d24f02cd22854b` |
| v2 (changed snapshot = full dev data, current) | `data/nvda.csv.dvc` (= `data/versions/nvda_v2.dvcref`) | `42b763422347afac23e5491c4f9b03a7` | 55415 | 1259 | 2013-02-08 .. 2018-02-07 | `7d6111d0d9ec78b6b310038e1a65dd78ac76769dde5d3c96e46cdef531e17d48` | `6037638e0fd9636d2809a520d7210c8c74c55f47d76f0d87f249b85ff44acbd8` |

v2 adds 277 trading sessions (2017-01-03 .. 2018-02-07); the v1 rows are byte-identical prefixes of v2.

## Reproduce

```bash
# current version (v2)
uv run dvc pull                      # fetches from dvc-store/ into data/nvda.csv
md5sum data/nvda.csv                 # 42b763422347afac23e5491c4f9b03a7

# initial version (v1)
cp data/versions/nvda_v1.dvcref data/nvda.csv.dvc
uv run dvc checkout data/nvda.csv.dvc || uv run dvc pull data/nvda.csv.dvc
md5sum data/nvda.csv                 # fff034de8dd6e988811681b7c199d596
git checkout data/nvda.csv.dvc && uv run dvc checkout   # back to v2

# rebuild from the raw CSV instead of DVC
uv run python scripts/ingest.py --raw ../all_stocks_5yr.csv --through 2016-12-30   # v1
uv run python scripts/ingest.py --raw ../all_stocks_5yr.csv                        # v2
```

The pointer copies `data/versions/nvda_v{1,2}.dvcref` (renamed so DVC does not treat them as live stages) are byte-identical to the `.dvc` files DVC wrote for each version
(their `path: nvda.csv` is relative to `data/`, so copy them to `data/nvda.csv.dvc` before `dvc checkout`).
Verified: removing `.dvc/cache` then `dvc pull` restores both versions with the md5s above.
