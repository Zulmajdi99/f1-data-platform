# The map of the code

Every Python file, with its purpose. The eight groups follow the way of the data: first get it, then
clean it, then use it, and at the end show it.

![The eight groups of files](code_map_2.png)

The number behind a file is the notebook about it. Every file starts with a few lines of text that
explain it, so you can also open the file and read the top.

## 1. Get the data

Ask the websites for data, and keep every answer exactly as it came (bronze).

| File in `src/f1platform` | Its purpose | Notebook |
|---|---|---|
| [`rate_limit.py`](../src/f1platform/rate_limit.py) | Waits when needed, so we never ask faster than an API allows | 02 |
| [`http_client.py`](../src/f1platform/http_client.py) | Asks the internet a question, and tries again when it fails | 02 |
| [`clients.py`](../src/f1platform/clients.py) | Makes one ready client for Jolpica and one for OpenF1 | 02 |
| [`extractors/jolpica.py`](../src/f1platform/extractors/jolpica.py) | Knows which questions Jolpica can answer: results, qualifying, drivers... | 03 |
| [`extractors/openf1.py`](../src/f1platform/extractors/openf1.py) | The same for OpenF1: laps, tyres, pit stops, weather... | 03 |
| [`bronze.py`](../src/f1platform/bronze.py) | Saves every raw answer, and writes each download in a list (the manifest) | 04 |
| [`landing.py`](../src/f1platform/landing.py) | Saves a whole season or a whole session in one go | 04 |
| [`incremental.py`](../src/f1platform/incremental.py) | Finds out which races are missing, and gets only those | 08 |
| [`fastf1_sync.py`](../src/f1platform/fastf1_sync.py) | Gets the raw timing files of 2021 and 2022 | 18 |
| [`history.py`](../src/f1platform/history.py) | Gets the old seasons, 2010 to 2020: results and qualifying | 49 |
| [`first_seasons.py`](../src/f1platform/first_seasons.py) | Gets and checks the first seasons, 1950 to 2009, with the official standings | 56 |
| [`track_history.py`](../src/f1platform/track_history.py) | Gets every podium and every champion since 1950 |  |

## 2. Clean the data

Turn raw answers into clean tables (silver). Wrong data is stopped here.

| File in `src/f1platform` | Its purpose | Notebook |
|---|---|---|
| [`silver.py`](../src/f1platform/silver.py) | Cleans the Jolpica data and saves it as Parquet tables | 05 |
| [`silver_openf1.py`](../src/f1platform/silver_openf1.py) | The same for OpenF1, one session at a time | 07 |
| [`silver_fastf1.py`](../src/f1platform/silver_fastf1.py) | The same for the timing files of 2021 and 2022 | 18 |
| [`telemetry.py`](../src/f1platform/telemetry.py) | Gets and cleans speed, throttle and brake of chosen drivers | 10 |
| [`checks.py`](../src/f1platform/checks.py) | The red cards: rules that must pass, or nothing is saved | 05 |
| [`strange.py`](../src/f1platform/strange.py) | The yellow cards: possible, but unusual, so a person should look | 20 |
| [`crosswalk.py`](../src/f1platform/crosswalk.py) | The dictionary between the ids of Jolpica and those of the timing data | 09 |
| [`sources.py`](../src/f1platform/sources.py) | Says which source has the timing of a season: FastF1 or OpenF1 |  |
| [`gaps.py`](../src/f1platform/gaps.py) | Borrows missing laps and pit stops from Jolpica |  |

## 3. The warehouse

Put the clean tables in PostgreSQL (gold), ready for SQL.

| File in `src/f1platform` | Its purpose | Notebook |
|---|---|---|
| [`database.py`](../src/f1platform/database.py) | Connects to PostgreSQL | 12 |
| [`tables.py`](../src/f1platform/tables.py) | Describes every table: its columns and its rules | 13 |
| [`dimensions.py`](../src/f1platform/dimensions.py) | Loads who and where: races, drivers, teams, circuits | 13 |
| [`facts.py`](../src/f1platform/facts.py) | Loads what happened: results, sprints, laps, pit stops | 14 |
| [`warehouse.py`](../src/f1platform/warehouse.py) | Loads everything with one call, and proves that it matches silver | 15 |

## 4. Before the race

Phase 7, part 1: predict the podium and the finishing place.

| File in `src/f1platform` | Its purpose | Notebook |
|---|---|---|
| [`features.py`](../src/f1platform/features.py) | Makes the clue table: what did we know just before the start? | 21 |
| [`scoring.py`](../src/f1platform/scoring.py) | Gives the marks: right picks, miss, and places off | 22 |
| [`models.py`](../src/f1platform/models.py) | The models: weights (regression) and trees (XGBoost) | 23 |
| [`experiments.py`](../src/f1platform/experiments.py) | The recipe book: writes every try down with MLflow | 25 |
| [`network.py`](../src/f1platform/network.py) | The small neural network (PyTorch) | 26 |
| [`final_exam.py`](../src/f1platform/final_exam.py) | The final exam on 2026, and the luck check | 27 |
| [`surprises.py`](../src/f1platform/surprises.py) | Who finished much better or worse than expected? | 28 |
| [`old_seasons.py`](../src/f1platform/old_seasons.py) | Do older seasons help the podium and the finishing place? | 54 |

## 5. During the race

Phase 7, part 2: the race engineer. Tyres, lap times and strategy.

| File in `src/f1platform` | Its purpose | Notebook |
|---|---|---|
| [`laps.py`](../src/f1platform/laps.py) | The lap table, with a label that says if a lap can be used | 29 |
| [`tyre_wear.py`](../src/f1platform/tyre_wear.py) | How fast do tyres wear? | 30 |
| [`forecast.py`](../src/f1platform/forecast.py) | Predicts the next laps of a driver | 31 |
| [`memory.py`](../src/f1platform/memory.py) | The same with a network that has a memory (LSTM) | 32 |
| [`pit_stops.py`](../src/f1platform/pit_stops.py) | What does a stop cost, and will this driver stop soon? | 33 |
| [`strategy.py`](../src/f1platform/strategy.py) | Finds the best strategy for a calm race | 34 |
| [`luck.py`](../src/f1platform/luck.py) | Adds safety cars and bad luck to the strategy | 35 |
| [`duels.py`](../src/f1platform/duels.py) | Undercut or overcut: who wins when one car stops first? | 36 |
| [`replay.py`](../src/f1platform/replay.py) | You against the real teams in an old race | 37 |
| [`tracks.py`](../src/f1platform/tracks.py) | Describes every track, and puts similar tracks in families | 39 |
| [`race_engineer_exam.py`](../src/f1platform/race_engineer_exam.py) | The final exam of this part on 2026 | 40 |

## 6. The championship

Phase 7, part 3: who is good, and who wins the title?

| File in `src/f1platform` | Its purpose | Notebook |
|---|---|---|
| [`teammates.py`](../src/f1platform/teammates.py) | Compares teammates: same car, so the driver is left | 41 |
| [`conditions.py`](../src/f1platform/conditions.py) | Is the gap different in the rain, in the heat, or on other tracks? | 42 |
| [`ratings.py`](../src/f1platform/ratings.py) | The chain: a rating for every driver without the car, and for every car | 43 |
| [`old_chain.py`](../src/f1platform/old_chain.py) | Do older seasons help the chain? | 55 |
| [`title_fight.py`](../src/f1platform/title_fight.py) | The championship table after every weekend | 44 |
| [`what_if.py`](../src/f1platform/what_if.py) | Changes a result of the past, and counts the title again | 45 |
| [`momentum.py`](../src/f1platform/momentum.py) | Does momentum exist? | 46 |
| [`dice.py`](../src/f1platform/dice.py) | Throws the dice for one race: strength, luck, not finishing | 47 |
| [`simulator.py`](../src/f1platform/simulator.py) | Plays the rest of a season thousands of times | 48 |
| [`honest_test.py`](../src/f1platform/honest_test.py) | Are the title chances better than simple rules? | 49 |
| [`winter.py`](../src/f1platform/winter.py) | How much strength survives the winter? | 50 |
| [`season_forecast.py`](../src/f1platform/season_forecast.py) | The forecast before a season starts | 51 |
| [`diary.py`](../src/f1platform/diary.py) | Writes the sealed predictions of 2027 | 53 |

## 7. The page

Show everything in the browser. These files mostly draw.

| File in `src/f1platform` | Its purpose | Notebook |
|---|---|---|
| [`page_parts.py`](../src/f1platform/page_parts.py) | The parts that more than one page uses, such as the boxes of a strategy |  |
| [`pit_wall.py`](../src/f1platform/pit_wall.py) | The thinking behind the strategy tabs | 38 |
| [`engineer.py`](../src/f1platform/engineer.py) | Pit windows, tyre charts and radio messages | 38 |
| [`driver_car.py`](../src/f1platform/driver_car.py) | The tab "Driver or car?" |  |
| [`title_page.py`](../src/f1platform/title_page.py) | The tab "Title fight" |  |
| [`simulator_page.py`](../src/f1platform/simulator_page.py) | The tab "Simulator" |  |
| [`forecast_page.py`](../src/f1platform/forecast_page.py) | The tab "2027 forecast" |  |
| [`diary_page.py`](../src/f1platform/diary_page.py) | The tab "Prediction diary" |  |
| [`seasons_page.py`](../src/f1platform/seasons_page.py) | The page "Results & history" |  |
| [`look.py`](../src/f1platform/look.py) | The look: black, red lines, glowing cards |  |
| [`badges.py`](../src/f1platform/badges.py) | Our own badges for drivers and teams |  |
| [`flags.py`](../src/f1platform/flags.py) | The small round flags |  |

## 8. The control room

Start the work, and watch if it goes well.

| File in `src/f1platform` | Its purpose | Notebook |
|---|---|---|
| [`cli.py`](../src/f1platform/cli.py) | All commands: `python -m f1platform ...` |  |
| [`__main__.py`](../src/f1platform/__main__.py) | The tiny door that lets Python start `cli.py` |  |
| [`settings.py`](../src/f1platform/settings.py) | Every value you can change without touching code, such as folders and the password |  |
| [`logging_config.py`](../src/f1platform/logging_config.py) | How the messages in the terminal look | 02 |
| [`logbook.py`](../src/f1platform/logbook.py) | Writes every run and every check in PostgreSQL | 19 |
| [`report.py`](../src/f1platform/report.py) | Makes the health report, a web page with green and yellow squares |  |
| [`alerts.py`](../src/f1platform/alerts.py) | Sends you an email when the pipeline fails |  |

## Outside `src`

| File | Its purpose |
|---|---|
| `app/pit_wall_page.py` | The front door of the page: the look, the menu on top and the footer |
| `app/views/start_page.py` | The start page: the big title and the four cards |
| `app/views/results_history.py` | The page "Results & history" |
| `app/views/race_strategy.py` | The page "Race strategy" |
| `app/views/beat_the_teams.py` | The page "Beat the teams" |
| `app/views/season_analysis.py` | The page "Season analysis" |
| `online/streamlit_app.py` | The front door of the online page. It opens `app/pit_wall_page.py` |
| `online/make_tables.py` | Makes the small copy of the tables for the online page |
| `dags/f1_weekly.py` | Tells Airflow what to do every Tuesday |
| `dags/practice_pit_stop.py` | The practice DAG, to learn Airflow |
| `migrations/env.py` | Connects Alembic to our database |
| `migrations/versions/0001` to `0005` | Every change to the PostgreSQL tables, in order |
| `tests/` | 73 test files. Most follow one rule: `test_silver.py` tests `silver.py` |
| `tests/conftest.py`, `tests/fakes.py` | Helpers for the tests, such as a fake internet and a fake clock |
| `__init__.py` | Empty. It tells Python that the folder is a package |

## Where to start reading

Read these seven in this order. Together they show the whole idea, from a question to an answer.

1. `rate_limit.py`: short, and only one idea
2. `http_client.py`: how we talk to the internet
3. `bronze.py`: how we keep the raw answers
4. `silver.py`: how raw becomes clean
5. `features.py`: how clean becomes clues
6. `scoring.py`: how we give marks
7. `old_seasons.py`: a whole test that uses the bricks above
