# Data sources

## Jolpica-F1
- Base URL: https://api.jolpi.ca/ergast/f1/
- Auth / required headers: no login; a custom User-Agent header is required
- Rate limits: 4 requests/second burst, 500 requests/hour; HTTP 429 when exceeded
- Pagination: limit (default 30, max 100) + offset; response says total
- Coverage: 1950 to now (results, standings, schedule; no telemetry)
- Endpoints we use:
  - /{season}/races/ : one row = one Grand Prix; key = season + round
  - /{season}/{round}/results/ : one row = one driver's result in one race;
    key = season + round + driverId
- How it identifies things:
  - driver: driverId slug (e.g. max_verstappen); code (VER); number = car number at that race
  - team: constructorId slug (e.g. red_bull)
  - race: season + round
- Surprises / gotchas:
  - permanentNumber is the CURRENT number, not the historical one (Norris = 1 in 2025 data)
  - every value arrives as text, including numbers ("1", "25")
  - an unsupported path returns 400 Bad Request, not 404
  - race date is the LOCAL date, with no time zone

## OpenF1
- Base URL: https://api.openf1.org/v1/
- Auth: none for historical data (2023+); live data needs a paid account
- Rate limits: not published in the docs; slow down and retry on HTTP 429
- Pagination: none; narrow results with filters (year, session_key, driver_number)
- Coverage: 2023 to now, including lap times and telemetry
- Endpoints we use:
  - /sessions : one row = one session (practice, qualifying, sprint, race); key = session_key
  - /drivers : one row = one driver in one session; key = session_key + driver_number
  - /laps : one row = one lap by one driver in one session;
    key = session_key + driver_number + lap_number
- How it identifies things:
  - driver: driver_number (number used in that session) + name_acronym (VER)
  - team: team_name, full text (e.g. Red Bull Racing)
  - event: meeting_key = Grand Prix weekend; session_key = one session in it
- Surprises / gotchas:
  - session_type=Race also returns Sprints; use session_name to tell them apart
  - times are exact UTC timestamps (2025-03-16T04:00:00+00:00)
  - responses are a plain list; no wrapper, no total

## Cross-source notes
- Driver matching: never by number (it changes). Match Jolpica Driver.code to
  OpenF1 name_acronym within the same season, confirmed by family name.
- Team matching: names differ between sources; keep a small mapping table per season.
- Event matching: Jolpica season + round <-> OpenF1 meeting_key; match on year +
  country + date (allow +/- 1 day), never on race name text.
- Date/time: Jolpica gives local dates, OpenF1 gives UTC; we store everything in UTC.
```
Keep each line short. You can leave FastF1 out for now, since it comes in Phase 3.

**3. Commit your work.**
```
git add notebooks docs
git commit -m "Explore Jolpica and OpenF1 endpoints; document sources"