# Data sources

## Jolpica-F1
- Base URL: https://api.jolpi.ca/ergast/f1/
- Auth / required headers: no login; a custom User-Agent header is required
- Rate limits: 4 requests/second burst, 500 requests/hour; HTTP 429 when exceeded
- Pagination: limit (default 30, max 100) + offset; the response gives the total
- Coverage: 1950 to now (results, qualifying, schedule; no telemetry)
- How it identifies things:
  - driver: driverId slug (e.g. max_verstappen); number = car number at that race
  - team: constructorId slug (e.g. red_bull)
  - race: season + round
- Surprises / gotchas:
  - permanentNumber is the CURRENT number, not the historical one (Norris = 1 in 2025 data)
  - every value arrives as text, including numbers ("1", "25")
  - date and time are both UTC, but Las Vegas 2024 is one day too early (a mistake in the
    source, repaired by START_CORRECTIONS in silver.py)
  - a start time that was moved on the day may still show the old time (São Paulo 2024)
  - in long downloads it asks us to wait about a minute after 30 to 40 requests (HTTP 429), also
    below the official limits. The client waits and tries again
  - qualifying: nothing before 1994, 83 races missing from 1994 to 2002, complete since 2003
  - until 1964 a driver can have two rows in one race, because drivers could take over a car. Two
    drivers can share one place, and until 1957 also the points
  - before 1991 the official points can be lower than all points together, because only the best
    results counted. So old standings come from driverstandings and constructorstandings
  - a few cars of the 1950s have the word "None" as their number

## OpenF1
- Base URL: https://api.openf1.org/v1/
- Auth: none for historical data (2023+); live data needs a paid account
- Rate limits (free): 3 requests/second and 30 requests/minute
- Pagination: none; narrow results with filters (year, session_key, driver_number)
- Coverage: 2023 to now, including lap times and telemetry
- How it identifies things:
  - driver: driver_number (number used in that session) + name_acronym (VER)
  - team: team_name, full text (e.g. Red Bull Racing)
  - event: meeting_key = Grand Prix weekend; session_key = one session in it
- Surprises / gotchas:
  - session_type=Race also returns Sprints; use session_name to tell them apart
  - an unknown endpoint and "no results" both answer 404
  - a retired driver's unfinished lap has no time and no tyre stint
  - car_data has sensor glitches (throttle 104, gear 75); silver makes them empty
  - pit_duration and drivers.country_code are being removed after 2026; we do not use them

## FastF1 (not used)
- Since about 15 October 2026 its data source needs an F1 account login.
- OpenF1 has the same main telemetry channels for 2023+ without a login.
- FastF1 would add 2018-2022 telemetry if we ever need it.

## Cross-source notes (see src/f1platform/crosswalk.py)
- Race matching: start times less than 12 hours apart.
- Driver matching: same race + same car number. The three-letter codes are the proof.
- Team matching: through the drivers, one constructorId per team name per season.
- Date/time: everything in silver is UTC, except race_date_local.
