# Test fixtures

| File | Content | Source and licence |
|---|---|---|
| `mp_summary_sample.jsonl.gz` | 110 Materials Project summary documents (database release 2026.04.13), the fields `shieldmap build` reads; ICSD collection codes replaced by placeholders | Materials Project, CC BY 4.0, https://doi.org/10.1063/1.4812323 |
| `ci_data/shieldmap_crystals.parquet` | 131 rows of the crystals table: the frontier crystals of the regression cases, the crystals named in the tests, and the rows of the documents above | shieldmap data record, https://doi.org/10.5281/zenodo.23430619, CC BY 4.0 |

Both are used by the default test run, which needs no network and no credentials. They are distributed under
CC BY 4.0 (`LICENSE-data`).
