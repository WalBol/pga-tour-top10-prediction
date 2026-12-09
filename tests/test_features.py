"""Guards for the two failure modes that matter most in this project:
leakage and rolling features crossing player boundaries.

Run with:  pytest -q
"""

import numpy as np
import pandas as pd
import pytest

from src.pga_top10 import FEATURES, build_features, split_data


def _row(player_id, player, date, course, sg_t2g, strokes, n_rounds, pos, made_cut, season=2021):
    return {
        "player id": player_id,
        "player": player,
        "tournament id": int(pd.Timestamp(date).timestamp()),
        "course": course,
        "date": pd.Timestamp(date),
        "season": season,
        "strokes": strokes,
        "n_rounds": n_rounds,
        "no_cut": 0,
        "made_cut": made_cut,
        "pos": pos,
        "purse": 8.0,
        "hole_par": 72 * n_rounds,  # deliberately present: it must not be used
        "sg_putt": sg_t2g / 4,
        "sg_arg": sg_t2g / 4,
        "sg_app": sg_t2g / 4,
        "sg_ott": sg_t2g / 4,
        "sg_t2g": sg_t2g,
    }


@pytest.fixture
def raw():
    df = pd.DataFrame(
        [
            _row(1, "A", "2020-12-01", "Course W", 0.0, 288, 4, 30, 1, season=2020),
            _row(1, "A", "2021-01-07", "Course X", 3.0, 280, 4, 5, 1),
            _row(1, "A", "2021-02-07", "Course Y", 2.0, 282, 4, 12, 1),
            _row(1, "A", "2021-03-07", "Course X", 1.0, 285, 4, 20, 1),
            _row(2, "B", "2021-01-07", "Course Z", -1.0, 145, 2, np.nan, 0),
            _row(2, "B", "2021-02-07", "Course X", 0.5, 290, 4, 40, 1),
        ]
    )
    df["top10"] = ((df["made_cut"] == 1) & (df["pos"] <= 10)).astype(int)
    return df.sort_values(["player id", "date"]).reset_index(drop=True)


def test_hole_par_never_used_as_a_feature():
    # hole_par == par x rounds played, so it encodes whether the cut was made.
    assert "hole_par" not in FEATURES
    assert "n_rounds" not in FEATURES


def test_rolling_features_do_not_cross_players(raw):
    featured = build_features(raw)

    # Player B's first event has no prior history: it must be dropped rather
    # than inheriting player A's values from the row above.
    assert len(featured[featured["player id"] == 2]) == 1
    first_b = featured[featured["player id"] == 2].iloc[0]
    assert first_b["prev_sg_t2g"] == pytest.approx(-1.0)


def test_course_features_use_previous_visits_only(raw):
    featured = build_features(raw)
    second_visit_x = featured[
        (featured["player id"] == 1) & (featured["course"] == "Course X")
    ].iloc[1]
    # First visit at Course X scored 3.0 SG tee-to-green; the second visit must
    # not see its own (1.0) result.
    assert second_visit_x["course_sg_t2g"] == pytest.approx(3.0)
    assert second_visit_x["course_experience"] == 1


def test_target_definition(raw):
    cut = raw[raw["player"] == "B"].iloc[0]
    winner = raw[(raw["player"] == "A") & (raw["pos"] == 5)].iloc[0]
    assert cut["top10"] == 0     # missed the cut
    assert winner["top10"] == 1  # finished 5th
    assert raw.loc[raw["pos"] == 12, "top10"].item() == 0


def test_temporal_split_holds_out_the_latest_season(raw):
    raw["season"] = np.where(raw["player"] == "B", 2022, 2021)
    featured = build_features(raw)
    _, _, X_test, _, meta = split_data(featured, "temporal")
    assert not X_test.empty
    assert meta["season"].unique().tolist() == [2022]
