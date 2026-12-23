# F1 Data Engineering & Intelligence Platform

![CI](https://github.com/Zulmajdi99/f1-data-platform/actions/workflows/ci.yml/badge.svg)

An end-to-end Formula 1 data platform, built step by step. It downloads race data from two
public APIs, keeps every raw response, checks the quality, and turns it into clean tables that
can be queried with SQL. The clean tables are loaded into a PostgreSQL star schema.

## How it works

```
 Jolpica-F1 ──┐                                              ┌── results, races, qualifying...
              ├──► BRONZE ──► quality checks ──► SILVER ─────┤
 OpenF1 ──────┘    raw JSON                      Parquet     └── laps, stints, telemetry...
                                                    │
                                                CROSSWALK    links the ids of both sources
                                                    │
                                    ┌───────────────┴───────────────┐
                                 DuckDB                      GOLD: PostgreSQL
                          SQL on the files, no server          star schema
```

| Layer | What it holds | Rule |
|---|---|---|
| Bronze | Raw API responses (JSON) and a logbook of every download | Only add, never change |
| Silver | Clean, typed tables (Parquet) | Written only if every check passes; can always be rebuilt |
| Crosswalk | Maps between OpenF1 and Jolpica races, drivers and teams | One match each, no gaps |
| Gold | PostgreSQL star schema | Must match silver: rows and sums are compared after every load |

### The star schema

| Table | One row is | Rows (2023-2026) |
|---|---|---|
| `dim_race`, `dim_driver`, `dim_team`, `dim_circuit` | one race, driver, team or circuit | 93, 51, 14, 26 |
| `fact_race_result` | one driver in one race | 1,904 |
| `fact_sprint_result` | one driver in one sprint | 492 |
| `fact_lap` | one lap of one driver, with its tyre and tyre age | 104,280 |
| `fact_pit_stop` | one pit stop of one driver | 3,279 |

Dimensions are upserted, so their keys never change. Facts are replaced per season in one
transaction. Alembic migrations in `migrations/` describe every change to the tables.
Telemetry stays in Parquet, because it is too large to be worth copying.

## What is in the lake

| Source | Data | Seasons |
|---|---|---|
| [Jolpica-F1](https://github.com/jolpica/jolpica-f1) | Results, qualifying, sprints, schedule, drivers, teams, circuits | 2023-2026 |
| [OpenF1](https://openf1.org) | Laps, tyre stints, pit stops, weather, race control, results | 2023-2026 |
| OpenF1 telemetry | Speed, throttle, brake, gear, RPM, DRS (about 4 readings per second) | Chosen races only |

## Quick start

Needs Python 3.11 or newer.

```
git clone https://github.com/Zulmajdi99/f1-data-platform.git
cd f1-data-platform
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev]"
```

On Mac or Linux, activate with `source .venv/bin/activate` instead.

Build one season, in this order:

```
python -m f1platform jolpica --season 2024
python -m f1platform silver --season 2024
python -m f1platform openf1-sync --year 2024
python -m f1platform silver-openf1 --year 2024
python -m f1platform crosswalk --season 2024
```

`openf1-sync` downloads only what is missing. One full season takes about 5 minutes, because the
free OpenF1 limit is 30 requests per minute.

Telemetry for two drivers in one race:

```
python -m f1platform telemetry --year 2024 --session-key 9550 --drivers 14 63
```

See what you have: `python -m f1platform manifest`

### The warehouse

Needs PostgreSQL (built with version 18). Create a user and a database:

```sql
CREATE ROLE f1_user LOGIN PASSWORD 'choose_a_password';
CREATE DATABASE f1 OWNER f1_user;
```

Put the password in `.env` (see Settings), then create the tables and load every season in silver:

```
alembic upgrade head
python -m f1platform warehouse
```

## Settings

The defaults work without any setup. To change one, copy `.env.example` to `.env` and edit it.

| Setting | Default | Meaning |
|---|---|---|
| `F1_DATA_DIR` | `data` | Folder for bronze and silver |
| `F1_LOG_LEVEL` | `INFO` | How much the tool prints |
| `F1_DB_PASSWORD` | none | PostgreSQL password, needed only for the warehouse |
| `F1_DB_HOST`, `F1_DB_PORT` | `localhost`, `5432` | Where PostgreSQL runs |
| `F1_DB_NAME`, `F1_DB_USER` | `f1`, `f1_user` | Database and user |

## Tests

```
python -m pytest
ruff check .
```

The tests never use the internet. GitHub Actions runs them on every push. There it also starts a
PostgreSQL server for the warehouse tests, which are skipped on a laptop.

## Lessons from the real data

- Jolpica's date for Las Vegas 2024 is one day off. Loading more seasons showed it was a single
  mistake and not a rule, so it is one listed correction in the code.
- The same driver can use two car numbers in one season, and a car number can change hands.
- The 2024 São Paulo race started 90 minutes earlier than Jolpica's schedule says (rain).
- Telemetry has sensor glitches such as 104% throttle. They become empty values.

## Roadmap

- [x] Phase 1: API clients, bronze layer, command-line tool, offline tests
- [x] Phase 2: Silver layer and quality checks
- [x] Phase 3: Data lake with DuckDB, incremental loads, crosswalks and telemetry
- [x] Phase 4: PostgreSQL star schema with migrations, safe reloads and checks against silver
- [ ] Later: Airflow, machine learning, API, dashboard

This is an unofficial, personal learning project. It is not connected to Formula 1.
