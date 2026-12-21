"""Tests for the Jolpica and OpenF1 extractors, with a fake API client."""
import pytest
import requests

from f1platform.extractors import jolpica, openf1
from fakes import FakeApiClient, FakeResponse


# ---------- Jolpica: paging ----------

def jolpica_page(total, limit, offset, races):
    """One Jolpica answer. Jolpica sends numbers as strings, so we do too."""
    return {"MRData": {"total": str(total), "limit": str(limit), "offset": str(offset),
                       "RaceTable": {"Races": races}}}


def test_fetch_all_pages_walks_every_page():
    client = FakeApiClient(lambda path, params: jolpica_page(250, 100, params["offset"], []))
    pages = jolpica.fetch_all_pages(client, "2024/results.json")
    assert len(pages) == 3
    assert [params["offset"] for _, params in client.calls] == [0, 100, 200]


def test_fetch_all_pages_follows_the_limit_the_api_really_used():
    # We ask for 100 but the API only gives 30 per page.
    client = FakeApiClient(lambda path, params: jolpica_page(70, 30, params["offset"], []))
    jolpica.fetch_all_pages(client, "x.json")
    assert [params["offset"] for _, params in client.calls] == [0, 30, 60]


def test_fetch_all_pages_with_no_rows_makes_one_call():
    client = FakeApiClient(lambda path, params: jolpica_page(0, 100, 0, []))
    assert len(jolpica.fetch_all_pages(client, "2099/results.json")) == 1
    assert len(client.calls) == 1


# ---------- Jolpica: merging a race split across two pages ----------

def test_fetch_races_merges_a_race_split_across_pages():
    page1 = [{"season": "2024", "round": "1", "raceName": "Bahrain",
              "Results": [{"position": "1"}, {"position": "2"}]}]
    page2 = [{"season": "2024", "round": "1", "raceName": "Bahrain",
              "Results": [{"position": "3"}]},
             {"season": "2024", "round": "2", "raceName": "Saudi Arabia",
              "Results": [{"position": "1"}]}]
    pages = {0: page1, 2: page2}
    client = FakeApiClient(lambda path, params: jolpica_page(4, 2, params["offset"],
                                                             pages[params["offset"]]))
    races = jolpica.fetch_races(client, "2024/results.json", page_size=2)

    assert [r["raceName"] for r in races] == ["Bahrain", "Saudi Arabia"]
    assert [r["position"] for r in races[0]["Results"]] == ["1", "2", "3"]


def test_get_drivers_reads_the_driver_table():
    answer = {"MRData": {"total": "2", "limit": "100", "offset": "0",
                         "DriverTable": {"Drivers": [{"driverId": "norris"},
                                                     {"driverId": "piastri"}]}}}
    client = FakeApiClient(lambda path, params: answer)
    drivers = jolpica.get_drivers(client, 2024)
    assert [d["driverId"] for d in drivers] == ["norris", "piastri"]
    assert client.calls[0][0] == "2024/drivers.json"


# ---------- OpenF1 ----------

def test_openf1_fetch_passes_filters_as_params():
    client = FakeApiClient(lambda path, params: [{"lap_number": 1}])
    rows = openf1.get_laps(client, 9472, driver_number=1)
    assert rows == [{"lap_number": 1}]
    assert client.calls == [("laps", {"session_key": 9472, "driver_number": 1})]


def test_openf1_unknown_endpoint_is_refused_before_any_call():
    client = FakeApiClient(lambda path, params: [])
    with pytest.raises(ValueError, match="Unknown OpenF1 endpoint"):
        openf1.fetch(client, "lapz", session_key=1)
    assert client.calls == []


def raise_http_error(status):
    """An answer function that fails like the real HttpClient does."""
    def answer(path, params):
        raise requests.HTTPError(f"{status} Error", response=FakeResponse(status))
    return answer


def test_openf1_404_means_no_results():
    client = FakeApiClient(raise_http_error(404))
    assert openf1.get_pit_stops(client, 1) == []


def test_openf1_other_errors_are_not_hidden():
    client = FakeApiClient(raise_http_error(500))
    with pytest.raises(requests.HTTPError):
        openf1.get_pit_stops(client, 1)