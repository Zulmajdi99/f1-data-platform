# F1 Data Engineering & Intelligence Platform

![CI](https://github.com/Zulmajdi99/f1-data-platform/actions/workflows/ci.yml/badge.svg)

An end-to-end Formula 1 data platform, built step by step. It downloads race data from three
public sources, keeps every raw response, checks the quality, and turns it into clean tables that
can be queried with SQL. The clean tables are loaded into a PostgreSQL star schema. Airflow runs
the whole pipeline every week during the F1 season, every run is written in a logbook, and a
failure sends an email. Machine learning models predict the race, a strategy simulator finds the
best pit stops, and a championship simulator plays the rest of the season.

## 🏁 [Try it live: the pit wall](https://dee-pit-wall.streamlit.app/)

Choose a Grand Prix, change the rules of the race, and try to beat the strategies of the real teams.
Put any driver in any car, play the title fight again, and read the sealed predictions for 2027.
Or look things up: results, standings, the calendar, every champion, and the history of every track.
The start page shows four cards: **Results & history**, with what really happened since 1950, and
**Race strategy**, **Beat the teams** and **Season analysis**, with what this project calculated.
Nothing to install. If the page is asleep, one click wakes it up.

[![The start page of the pit wall: a menu on top, and a card for every page](docs/start_page.png)](https://dee-pit-wall.streamlit.app/)

*Work in progress: see the [roadmap](#roadmap).*

## How it works

```
 Jolpica-F1 ──┐                                              ┌── results, races, qualifying...
              ├──► BRONZE ──► quality checks ──► SILVER ─────┤
 OpenF1 ──────┤    raw files                     Parquet     └── laps, stints, telemetry...
 FastF1 ──────┘
                                                    │
                                                CROSSWALK    links the ids of both sources
                                                    │
                                    ┌───────────────┴───────────────┐
                                 DuckDB                      GOLD: PostgreSQL
                          SQL on the files, no server          star schema
```

| Layer | What it holds | Rule |
|---|---|---|
| Bronze | Raw responses, exactly as received, and a logbook of every download | Only add, never change |
| Silver | Clean, typed tables (Parquet) | Written only if every check passes; can always be rebuilt |
| Crosswalk | Maps between the timing data and Jolpica: races, drivers and teams | One match each, no gaps |
| Gold | PostgreSQL star schema | Must match silver: rows and sums are compared after every load |

### The star schema

| Table | One row is | Rows (2021-2026) |
|---|---|---|
| `dim_race`, `dim_driver`, `dim_team`, `dim_circuit` | one race, driver, team or circuit | 137, 58, 14, 30 |
| `fact_race_result` | one driver in one race | 2,784 |
| `fact_sprint_result` | one driver in one sprint | 612 |
| `fact_lap` | one lap of one driver, with its tyre and tyre age | 151,993 |
| `fact_pit_stop` | one pit stop of one driver | 5,180 |

Laps and pit stops have a `data_source` column, which says where each row came from.

Dimensions are upserted, so their keys never change. Facts are replaced per season in one
transaction. Alembic migrations in `migrations/` describe every change to the tables.
Telemetry stays in Parquet, because it is too large to be worth copying.

### Monitoring

```
 every command ──► log_run + log_check ──► health report (a web page)
                           │
                           └──► email, when an Airflow task fails for good
```

| Card | Meaning | What happens |
|---|---|---|
| Green | The check passed | It is written in the logbook |
| Yellow | Possible, but unusual, such as a race with half the normal laps | The data is kept, and a person should look at it |
| Red | Wrong, such as a race with two winners | The clean tables are not written, and the next Airflow tasks do not run |

`log_run` has one row per command and `log_check` has one row per check. The logbook only watches:
if PostgreSQL is off, the download still works.

![The top of the health report: every race since 1950 as a green or yellow square](docs/health_report.png)

## Machine learning

### Part 1: the pre-race prediction

Two questions, answered for every driver just before the start: will this driver finish on the
podium, and in which place?

```
 warehouse + silver ──► feature table ──► models ──► practice 2023-2025 ──► final exam 2026
                        2,784 rows                   (learn from all        (opened once)
                        10 clues                      seasons before)
```

The clues are the grid, the qualifying result and gap, the recent form of the driver and the team,
the championship place, and the weather. They stop at the start of the race: nothing that happens
later may be used.

| Practice exams, 2023-2025 | Podium picks right (of 210) | Places off |
|---|---|---|
| Simple guess: everyone finishes where they start | 144 | 3.33 |
| Logistic and ridge regression, 10 clues | 147 | **3.13** |
| XGBoost, 10 clues | **148** | 3.20 |
| XGBoost, 3 clues (grid, qualifying, team form) | **148** | - |
| Small neural network (PyTorch), 10 clues | 142 | - |

"Places off" is how many places the prediction is wrong per driver, on average. The XGBoost model
with 3 clues was chosen for the podium, because it is as good as 10 clues and simpler. Ridge
regression was chosen for the finishing place.

**The final exam, 2026** (23 races, 22 drivers, new rules and new cars):

| | Podium picks right (of 69) | Places off |
|---|---|---|
| Simple guess | 41 | 3.55 |
| Chosen models | 41 | **3.24** |

![Podium picks right in every race of 2026](docs/final_exam.png)

- **Podium: a draw.** The model picks almost the same three drivers as the grid does.
- **Finishing place: better by 0.31 places per driver.** Redrawing the 23 races 10,000 times gives
  a range from 0.04 to 0.63, so it is probably not luck.
- The chosen models were committed before the final exam was opened in the notebook. A rough test
  with other models had looked at 2026 at the start of the phase, so the season was not completely
  unseen.

Make the feature table with `python -m f1platform features`. Experiments are logged with MLflow in
`data/mlflow`, and SHAP values explain single predictions.

### Part 2: the AI race engineer

What happens during the race: how fast do tyres wear, how fast is the next lap, and when should you
stop? Every season is predicted with earlier seasons only. All numbers below are practice exams on
2023-2025, unless the table says otherwise.

| Question | Simple guess | Best model | Better? |
|---|---|---|---|
| Tyre wear of a race (seconds per lap off) | 0.223 | **0.180**, a blend of this circuit and all circuits | Probably |
| Time of the next lap (seconds off) | 0.368 | **0.331** with XGBoost, 0.330 with an LSTM | Yes, but the LSTM is not better than XGBoost |
| Number of pit stops (stops off) | 0.49, copy the last races here | 0.48, the simulator | No, a draw |
| Will the undercut work? (miss, 2024-2025) | 0.241 | **0.199** | Yes |
| Will the overcut work? (miss, 2024-2025) | 0.109 | 0.103 | About a draw |

"Miss" is the Brier score: 0 is perfect, lower is better.

The simulator adds up tyre wear and pit stops for every possible strategy, and then drives the race
2,000 times with safety cars and bad luck drawn from real races. In a replay of 71 old races, its
strategies would have beaten 80% of the real ones. That is on an empty track: traffic and overtaking
are not in the model, and one of its settings was chosen on these same races. The final exam below
shows the honest number.

**Track families.** K-means puts 24 tracks in three families, from the telemetry of one fast lap per
track. The families look right, but they do not explain tyre wear: neither fast corners nor hard
braking has a clear link with it.

**The final exam, 2026.** The questions, the models and the rule for passing were committed before
the exam was opened. PASS means that the model is still better in at least 97.5% of 10,000 redrawn
seasons.

| Question | Miss of the simple guess | Miss of the model | Verdict |
|---|---|---|---|
| Time of the next lap (seconds) | 0.441 | **0.387** | **Pass** |
| Will this driver stop within 3 laps? | 0.084 | **0.079** | **Pass** |
| Cost of a pit stop (seconds) | 2.54 | 2.03 | Draw |
| Tyre wear of a race (seconds per lap) | 0.268 | 0.270 | Draw |
| Number of pit stops | 0.59 | 0.67 | Draw |
| Will the undercut work? | 0.229 | 0.224 | Draw |
| Will the overcut work? | 0.166 | 0.160 | Draw |

![The seven questions of the final exam: two passes and five draws](docs/race_engineer_exam.png)

- **The two models that watch the race itself passed.** The models that mostly lean on old seasons
  could not beat a simple guess in a season with new cars.
- **The simulator beat 57% of the real strategies** (range 33% to 79%), against 79% in practice.
  That is not clearly better than the middle driver.
- **Why:** tyres wore less than expected, 0.35 against 0.47 seconds per lap. So the simulator
  planned too many stops, for example in Belgium and Singapore.
- 20 of the 23 races could be used, because the other three had rain tyres. An early chart of tyre
  wear had included 2026, but no setting was chosen with it.

### Part 3: championship intelligence

Who is good, the driver or the car? And who wins the title? The rule for passing was written down
before every test.

| Question | Answer |
|---|---|
| Driver or car? | Teammates share a car, so their gaps show the driver. In qualifying, the cars were 1.2 to 4.7 times as far apart as the drivers, depending on the season |
| Does momentum help to guess the next race? | Far too little to be useful: 0.009 places. It is the car, not the driver |
| How good is the championship simulator? | Against a rule that looks at the gap in points: better in 13 of 14 old seasons. Against "the leader wins": better in only 8 of 14, not enough to pass |
| Who wins in 2027? | Antonelli 41%, Verstappen 28%; teams: Mercedes 52%. Only for fun, see below |

- **The simulator** knows the strength of every car and driver, and the size of the luck, from
  earlier races. It plays the races that are left thousands of times. Its chances were honest: when
  it said about 70%, it happened in 74% of the cases.
- **The 2027 forecast** was made on 1 January 2027, before any test or race. In 14 old seasons it
  beat "everybody has the same chance", but not "last year's champion wins again". So it is marked
  as only for fun.

**The prediction diary.** Write first, race later. In 2027, every prediction is written in
`diary/2027.jsonl` before the race and pushed to GitHub. Every page holds the fingerprint (SHA-256)
of the page before it, so a change in an old page is found. In a rehearsal on 2026, the podium
chances were better than a simple rule in 10 of 20 races, which did not pass our test. The real test
is 2027.

![The diary tab: the sealed first page and the bets for 2027](docs/diary_2.png)

### Do older seasons help?

The same models, learning from 2010 on instead of 2021 on. The rules were fixed before the test.

| Model | Result with 11 more seasons |
|---|---|
| Podium | A draw: a better miss in 5 of 5 seasons, but so little that it can be luck |
| Finishing place | Worse by 0.03 places per driver |
| Driver or car? (qualifying) | A draw: closer for 12 of 21 pairs of teammates, and 14 were needed |

So the models still learn from 2021 on. More data is not always better: before 2021 there were more
cars and more breakdowns, and drivers change over the years.

The seasons 1950 to 2009 are only on the results pages. We did not test them in a model, but there are
good reasons to leave them out: in 1984 only 41 of 100 cars were classified at the finish (83 in 2009),
there are no lap times or tyres, and qualifying is only complete since 2003.

### Results and history

The page "Results & history" has facts and no predictions: the calendar of 2027, results, qualifying and
standings since 1950, drivers, teams, champions, and who won most on every track. Two
things are our own: the standings show how fast a driver is without the car, and the calendar shows what
the diary says.

Old seasons had other rules. Until 1957 two drivers could share one car and its points, and in many
seasons only the best results counted: in 1988 Prost won 105 points and Senna 94, but 87 and 90 counted,
so Senna was champion. So the standings before 2010 are the official ones, with all won points next to
them. We checked 1950 to 2009 against the official lists: all podiums and all wins are equal.

![The championship of 1988: fewer points counted than were won](docs/standings_1988_2.png)

![The history of Sepang: every winner since 1999](docs/track_history_2.png)

### What a model may know

| Model | Knows everything until | Status |
|---|---|---|
| Podium and finishing place | Just before the start | Done |
| Tyre wear, lap times and strategy | The end of the current lap | Done |
| Championship simulator and diary | The last finished race | Done |
| 2027 forecast | 1 January 2027 | Done |

## What is in the lake

| Source | Data | Seasons |
|---|---|---|
| [Jolpica-F1](https://github.com/jolpica/jolpica-f1) | Results, qualifying, sprints, schedule, drivers, teams, circuits | 2021-2026 |
| Jolpica-F1 (old seasons) | Results and sprints, for the results pages and to test the simulator and the forecast | 2010-2020 |
| Jolpica-F1 (first seasons) | Results and official standings, only for the results pages. Qualifying since 1994, complete since 2003 | 1950-2009 |
| Jolpica-F1 (history) | Every podium and every world champion | 1950-2026 |
| Jolpica-F1 (filled gaps) | Laps and pit stops that OpenF1 does not have | 7 races of 2023 and 2025 |
| [OpenF1](https://openf1.org) | Laps, tyre stints, pit stops, weather, race control, results | 2023-2026 |
| [FastF1](https://github.com/theOehrly/Fast-F1) | Laps, tyre stints, pit stops, weather, race control | 2021-2022 |
| OpenF1 telemetry | Speed, throttle, brake, gear, RPM, DRS (about 4 readings per second) | Chosen races, and one fast lap of 24 tracks |

## Quick start

Needs Python 3.11 or newer.

```
git clone https://github.com/Zulmajdi99/f1-data-platform.git
cd f1-data-platform
python -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[dev,ml,app]"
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

OpenF1 starts in 2023. For 2021 and 2022, use the FastF1 commands in place of the two OpenF1 ones:

```
python -m f1platform fastf1-sync --season 2021
python -m f1platform silver-fastf1 --season 2021
```

These files come from the free mirror of the FastF1 project. They contain F1's own session keys,
which OpenF1 uses too, so both sources fit in the same tables.

OpenF1 has no pit stops for the first races of 2023, and it misses laps of Miami 2025. After
building both seasons, borrow them from Jolpica:

```
python -m f1platform fill-gaps
```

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

### The health report

```
python -m f1platform report
```

This writes `data/reports/health.html`. The page shows what failed and is not repaired yet, every
race as a green or yellow square, the older seasons that have only results (1950 to 2020), the size
of the warehouse and the newest runs.

### The pit wall page

Needs the warehouse, because the page reads the feature tables:

```
python -m f1platform features
python -m f1platform tracks
python -m f1platform drivers
python -m f1platform title
python -m f1platform simulator
python -m f1platform history
python -m f1platform forecast
python -m f1platform seasons
python -m streamlit run app/pit_wall_page.py
```

`history` downloads the seasons 1950 to 2020 and takes about 30 minutes, because of the limit of the
free API. You can stop it and start it again: it skips what is there. `forecast` and `seasons` need it. `seasons` asks for every champion once, which can take 10 minutes the
first time. The badges and the flag behind the title are drawn by code: there are
no official logos or photos.

After every race of 2027, load the weekend into silver and write the next page of the diary. Push it
before the next race starts:

```
python -m f1platform jolpica --season 2027
python -m f1platform silver --season 2027
python -m f1platform seasons
python -m f1platform diary
python -m f1platform diary --check
```

`app/pit_wall_page.py` is only the front door: the look, the menu and the footer. Every page is its own
file in `app/views`, and only the page that you open runs. What you choose stays there when you go to
another page, until you refresh the browser.

The online version starts from `online/streamlit_app.py` and reads a small copy of the tables in
`online/tables`. Make a new copy with `python online/make_tables.py`. After a push, the online page
updates itself.

### Run it every week with Airflow

Needs [Docker Desktop](https://docs.docker.com/desktop/), the warehouse above and the `.env` file.

```
docker compose up -d --build
```

Open http://localhost:8080, choose `f1_weekly` and turn on its switch. Stop with
`docker compose down`. The run history is kept.

```
jolpica ──────► silver ──────────┐
                                 ├──► crosswalk ──► warehouse
openf1_sync ──► silver_openf1 ───┘
```

| Rule | Setting |
|---|---|
| When | Every Tuesday at 08:00 (Kuala Lumpur), March to December |
| Which season | The current one, or the one typed in the Trigger window |
| A task fails | Two more tries, 5 minutes apart. The tasks after it do not run, so the warehouse keeps its old data |
| It still fails after the last try | You get an email with the reason, if you added the email settings |
| No race has finished yet this season | The tasks that need a race are skipped, which is not a failure |
| The computer was off | Airflow catches up when it starts. One run downloads every missing race |

Airflow and `f1platform` share one image but have separate virtual environments, because they need
different versions of the same packages. This setup is for one computer: the page has no login and
can only be opened from that computer.

### Email when something fails

Create an [app password](https://support.google.com/accounts/answer/185833) in your Google account
and put it in `.env` with your Gmail address (see Settings). The email goes from you to yourself.
Try it:

```
python -m f1platform alert --test
```

## Settings

The defaults work without any setup. To change one, copy `.env.example` to `.env` and edit it.

| Setting | Default | Meaning |
|---|---|---|
| `F1_DATA_DIR` | `data` | Folder for bronze, silver and the report |
| `F1_LOG_LEVEL` | `INFO` | How much the tool prints |
| `F1_DB_PASSWORD` | none | PostgreSQL password, needed only for the warehouse |
| `F1_DB_HOST`, `F1_DB_PORT` | `localhost`, `5432` | Where PostgreSQL runs |
| `F1_DB_NAME`, `F1_DB_USER` | `f1`, `f1_user` | Database and user |
| `F1_EMAIL_ADDRESS`, `F1_EMAIL_APP_PASSWORD` | none | Gmail address and app password, needed only for the emails |

## Tests

```
python -m pytest
ruff check .
```

More than 700 tests. They never use the internet and never send an email. GitHub Actions runs them
on every push. There it also starts a PostgreSQL server for the warehouse tests, and it builds the
Airflow image to test the DAGs. Both are skipped on a laptop.

## Lessons from the real data

- Jolpica's date for Las Vegas 2024 is one day off. Loading more seasons showed it was a single
  mistake and not a rule, so it is one listed correction in the code.
- The same driver can use two car numbers in one season, and a car number can change hands.
- The 2024 São Paulo race started 90 minutes earlier than Jolpica's schedule says (rain).
- In Austria 2022 the tyre lap counter was broken, so the tyre stints come from the pit stops.
- OpenF1 misses 446 laps of Miami 2025. Jolpica has them, and the laps that both have agree.
- A pit stop of 10 minutes or more is a red flag: the cars wait in the pit lane.
- Disqualified drivers have 0 official laps, but their laps were timed.
- The grid is very hard to beat: ten clues and four kinds of models improved the podium picks by at
  most 4 of 210 in practice, and by none in the final exam.
- Old tyres look fast if you only compare lap times, because the car gets lighter as it burns fuel.
  Comparing cars on the same lap shows the real wear.
- An LSTM is not better than XGBoost at forecasting the next lap, so the simple model stays.
- A score from practice is too kind. The strategy simulator went from 79% in practice to 57% in a new
  season.
- A simple rule is a strong opponent: "the leader wins" and "last year's champion wins again" were
  not beaten in our tests of the title.
- Telemetry has sensor glitches such as 104% throttle. They become empty values.

## Roadmap

- [x] Phase 1: API clients, bronze layer, command-line tool, offline tests
- [x] Phase 2: Silver layer and quality checks
- [x] Phase 3: Data lake with DuckDB, incremental loads, crosswalks and telemetry
- [x] Phase 4: PostgreSQL star schema with migrations, safe reloads and checks against silver
- [x] Extra seasons: 2021 and 2022 with FastF1
- [x] Phase 5: weekly runs with Airflow in Docker, with retries and tested DAGs
- [x] Phase 6: logbook, warnings for strange data, filled gaps, email alerts and a health report
- [x] Phase 7, part 1: pre-race prediction with scikit-learn, XGBoost, SHAP, MLflow and PyTorch
- [x] Phase 7, part 2: tyre wear, lap times, pit stops, a strategy simulator, track families and the
  online pit wall
- [x] Phase 7, part 2: the final exam on 2026
- [x] Phase 7, part 3: driver or car, the title fight, a championship simulator, the 2027 forecast and
  the prediction diary
- [x] Results, standings, calendar, champions and the history of every track on the page
- [x] A start page and a menu on top, with one file for every page
- [ ] During 2027: a new page in the diary after every race
- [ ] Phase 8: our own API

## Credits

The data comes from [OpenF1](https://openf1.org) and
[Jolpica-F1](https://github.com/jolpica/jolpica-f1), both under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The tables in `online/tables`
are changed and combined from them and have the same licence: non-commercial use only. The seasons
2021 and 2022 were loaded with [FastF1](https://github.com/theOehrly/Fast-F1).

The round flags are made from [circle-flags](https://github.com/HatScripts/circle-flags) by HatScripts
(MIT licence, in `src/f1platform/fonts`).
The team badges are our own drawings, with letters from Liberation Sans (SIL Open Font License).

This is a personal learning project. This website is unofficial and is not associated in any way with
the Formula 1 companies. F1, FORMULA ONE, FORMULA 1, FIA FORMULA ONE WORLD CHAMPIONSHIP, GRAND PRIX and
related marks are trade marks of Formula One Licensing B.V.
