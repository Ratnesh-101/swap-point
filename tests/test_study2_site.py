import copy
import json
from pathlib import Path

import pytest

import study2_site_data as data

ROOT = Path(__file__).resolve().parents[1]
read = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8"))
IPL, BBL, EXP = read("study2/ipl.json"), read("study2/bbl.json"), read("study2/exploratory_overs.json")
SITE = read("docs/data/study2.json")
COUNTS = {f"{b}-{o}": (100 if SITE["grid"][f"{b}-{o}"] else 0) for b in range(12, 61, 6) for o in range(1, 6)}


def test_site_numbers_are_the_study_numbers():
    for league, study in zip(SITE["leagues"], (IPL, BBL)):
        for key in data.KEYS:
            assert league[key] == study[key]
    assert SITE["coveredPer100"] == pytest.approx(IPL["share_repaid"] * 100)
    assert data.build(IPL, BBL, EXP, COUNTS) == SITE


def test_headline_follows_the_preregistered_rule():
    assert SITE["outcome"] == data.outcome_for(IPL["D"]) == IPL["outcome"]
    assert [data.outcome_for(d) for d in ({"lo": -3, "hi": -1}, {"lo": 1, "hi": 3}, {"lo": -1, "hi": 1})] == list("ABC")
    wrong = copy.deepcopy(IPL)
    wrong["outcome"] = "B"
    with pytest.raises(ValueError):
        data.build(wrong, BBL, EXP, COUNTS)


def test_nothing_outside_the_display_limits_is_published():
    keys = [tuple(map(int, k.split("-"))) for k in SITE["grid"]]
    assert {b for b, _ in keys} == set(range(12, 61)) and {o for _, o in keys} == set(range(1, 6))
    low = data.build(IPL, BBL, EXP, {k: 49 for k in COUNTS})
    assert all(v is None for v in low["card"]["cells"].values()) and all(v is None for v in low["grid"].values())
    edge = data.build(IPL, BBL, EXP, {k: 50 for k in COUNTS})
    assert all(v is not None for v in edge["card"]["cells"].values())


def test_the_price_depends_only_on_balls_and_outs():
    from swappoint import price

    predict = lambda rn, bl, wk: price.predict(IPL["model"], rn, bl, wk)
    assert len({float(price.price(predict, rn, 54, 2)) for rn in (60, 103, 160)}) == 1


def test_captain_batting_side_is_the_first_team():
    match = next(m for m in read("docs/data/captain.json") if m["id"] == "1136565")
    assert match["teams"].startswith("Chennai") and match["after"]["chase_won"]


def test_every_card_box_matches_the_calculator_answer():
    for key, box in SITE["card"]["cells"].items():
        assert SITE["grid"][key] == box


def test_balls_between_over_starts_use_the_start_of_that_over():
    counts = {k: 100 for k in COUNTS}
    counts["30-2"] = 49
    grid = data.build(IPL, BBL, EXP, counts)["grid"]
    assert all(grid[f"{b}-2"] is None for b in range(25, 31))
    assert grid["24-2"] and grid["31-2"]


def test_card_sentences_are_backed_by_the_numbers():
    assert SITE["card"]["jumps_at_five"] and SITE["card"]["five_widest"]
    assert SITE["exploratory"]["price_falls_late"] == {"ipl": True, "bbl": True}
