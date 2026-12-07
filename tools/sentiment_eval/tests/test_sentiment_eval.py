import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze, common, score  # noqa: E402


def _csv(tmp_path, rows):
    p = tmp_path / "labeled.csv"
    pd.DataFrame(rows, columns=["row_id", "date", "title", "source", "url", "source_db", "manual_label", "labeled_at", "url_dipakai"]).to_csv(p, index=False)
    return p


def test_load_gold_drops_pre_2018_trial_rows_and_marks_title_only_group(tmp_path):
    p = _csv(tmp_path, [
        [0, "2013-01-01", "old trial", "x", "", "crypto_parsed_2013_2017", -2, "t", ""],
        [5, "2024-07-06", "A", "cryptopanic", "", "cryptopanic_public", -3, "t", ""],
        [6, "2024-07-06", "B", "CoinDesk", "http://x", "cryptocompare", 4, "t", "http://x"],
    ])
    g = common.load_gold(p)
    assert list(g["row_id"]) == [5, 6]
    assert list(g["group"]) == ["judul_saja", "berurl"]


def test_day_groups_keep_all_labeled_titles_of_a_day_in_row_order(tmp_path):
    p = _csv(tmp_path, [[7, "2024-07-06", "B", "s", "", "cryptocompare", 1, "t", ""], [5, "2024-07-06", "A", "s", "", "cryptocompare", 2, "t", ""],
                        [9, "2024-07-07", "C", "s", "", "cryptocompare", 3, "t", ""]])
    days = common.day_groups(common.load_gold(p))
    assert days["2024-07-06"] == [(5, "A"), (7, "B")] and days["2024-07-07"] == [(9, "C")]


def test_parse_int_clips_and_handles_unicode_minus_and_garbage():
    assert score.parse_int("-3") == -3 and score.parse_int("+7") == 7
    assert score.parse_int("−4") == -4            # tanda minus unicode
    assert score.parse_int("15") == 10 and score.parse_int("-99") == -10
    assert score.parse_int("no number") is None


def test_prompts_match_the_frozen_notebook_text():
    v1 = score.build_prompt("v1", "detail", ["Headline A", "Headline B"])
    assert "Headlines (up to 5 from the same day): Headline A | Headline B" in v1      # v1: digabung dengan " | "
    v2 = score.build_prompt("v2", "bullbear", ["Headline A", "Headline B"])
    assert "[1] Headline A\n[2] Headline B" in v2 and "GROUND RULES" in v2             # v2: bernomor + aturan umum


def test_cache_resumes_and_archives_when_prompt_hash_changes(tmp_path):
    c = score.ScoreCache(tmp_path / "s.csv", tmp_path / "s.meta.json", "h1", ["a", "b"])
    c.put("k1", {"a": 1.0, "b": 2.0}); c.save()
    again = score.ScoreCache(tmp_path / "s.csv", tmp_path / "s.meta.json", "h1", ["a", "b"])
    assert again.get("k1") == {"a": 1.0, "b": 2.0}
    changed = score.ScoreCache(tmp_path / "s.csv", tmp_path / "s.meta.json", "h2", ["a", "b"])
    assert changed.get("k1") is None and list(tmp_path.glob("s_arsip_*.csv"))


def test_run_llm_scores_every_missing_item_once_and_resumes(tmp_path):
    calls = []

    def fake_call(prompt):
        calls.append(prompt)
        return 3, {"in_tok": 10, "out_tok": 1}

    items = {"d1": ["t1", "t2"], "d2": ["t3"]}
    cache = score.ScoreCache(tmp_path / "s.csv", tmp_path / "s.meta.json", "h", list(score.KINDS))
    score.run_llm(items, "v1", cache, fake_call, workers=1)
    assert len(calls) == 6                                                              # 2 item x 3 prompt
    score.run_llm(items, "v1", cache, fake_call, workers=1)
    assert len(calls) == 6                                                              # lanjut: tidak mengulang
    assert cache.get("d1")["detail"] == 3


def test_metrics_perfect_agreement_and_constant_bias():
    g = pd.Series([-4, -2, 0, 3, 5, 6])
    m = analyze.metrics(g, g)
    assert m["spearman"] == pytest.approx(1.0) and m["qwk"] == pytest.approx(1.0) and m["mae"] == 0 and m["bias"] == 0
    shifted = analyze.metrics(g, g + 2)
    assert shifted["spearman"] == pytest.approx(1.0) and shifted["bias"] == pytest.approx(2.0)
    assert shifted["mae"] == pytest.approx(2.0) and shifted["mae_tanpa_bias"] == pytest.approx(0.0)


def test_metrics_three_class_uses_dead_zone_around_zero():
    g = pd.Series([3, -3, 0, 2, -2, 4]); p = pd.Series([0.5, -0.5, 0.2, 1.5, -1.5, 3])   # |s|<1 -> netral
    assert analyze.to3(pd.Series([0.9, -0.9, 1, -1, 5])).tolist() == [0, 0, 1, -1, 1]
    m = analyze.metrics(g, p)
    assert -1 <= m["kappa3"] <= 1


def test_cluster_bootstrap_ci_brackets_the_estimate_and_is_reproducible():
    rng = np.random.RandomState(0)
    days = np.repeat(np.arange(40), 5)
    g = pd.Series(rng.randint(-5, 6, size=200)); p = g + pd.Series(rng.randint(-2, 3, size=200))
    lo, hi = analyze.cluster_ci(g, p, days, "spearman", n_boot=200, seed=1)
    est = analyze.metrics(g, p)["spearman"]
    assert lo <= est <= hi and (lo, hi) == analyze.cluster_ci(g, p, days, "spearman", n_boot=200, seed=1)


def test_evaluate_reports_one_row_per_level_for_a_single_column_scorer(tmp_path):
    gold = pd.DataFrame({"row_id": range(9), "date": ["2024-07-01"] * 3 + ["2024-07-02"] * 3 + ["2024-07-03"] * 3, "title": list("abcdefghi"),
                         "source": "s", "manual_label": [-2, 1, 3, 4, -1, 2, 0, 5, -3], "group": "berurl"})
    fb = pd.DataFrame({"key": [str(i) for i in range(9)], "finbert": [-1.0, 0.5, 2.0, 3.0, -0.5, 1.0, 0.2, 4.0, -2.0]}); fb["rata2"] = fb["finbert"]
    t = analyze.evaluate(gold, {("finbert", "headline"): fb}, n_boot=20)
    assert sorted(t["tingkat"]) == ["hari", "judul"] and set(t["prompt"]) == {"finbert"}


def test_usage_log_survives_rows_with_and_without_an_error_field(tmp_path):
    c = score.ScoreCache(tmp_path / "s.csv", tmp_path / "s.meta.json", "h", list(score.KINDS))
    c.put("k1", {"detail": 1.0})
    c.usage += [{"key": "k1", "prompt": "detail", "skor": 1, "in_tok": 10, "out_tok": 1, "percobaan": 1}]
    c.save()
    c.usage += [{"key": "k2", "prompt": "detail", "skor": 2, "in_tok": 20, "out_tok": 2, "percobaan": 2, "galat": "RateLimitError"}]
    c.save()
    u = score.read_usage(tmp_path / "s.usage.csv")
    assert len(u) == 2 and int(u.in_tok.sum()) == 30 and int(u.galat.notna().sum()) == 1


def test_default_gold_path_prefers_data_folder_over_stale_root_copy(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "news_labeled_manual.csv").write_text("lama")
    (tmp_path / "data" / "news_labeled_manual.csv").write_text("baru")
    monkeypatch.setattr(common, "ROOT", tmp_path)
    assert common.default_gold_path() == tmp_path / "data" / "news_labeled_manual.csv"


def test_load_gold_assigns_period_at_split_date(tmp_path):
    p = _csv(tmp_path, [[1, "2024-12-31", "A", "s", "", "cryptocompare", 1, "t", ""], [2, "2025-01-01", "B", "s", "", "cryptocompare", 2, "t", ""]])
    g = common.load_gold(p)
    assert list(g["periode"]) == ["pengembangan", "uji"]


def _gold_two_periods():
    dates = ["2024-12-28"] * 2 + ["2024-12-29"] * 2 + ["2024-12-30"] * 2 + ["2025-06-01"] * 2 + ["2025-06-02"] * 2 + ["2025-06-03"] * 2
    return pd.DataFrame({"row_id": range(12), "date": dates, "title": list("abcdefghijkl"), "source": "s",
                         "manual_label": [-2, 1, 3, 4, -1, 2, 0, 5, -3, 2, 2, 1], "group": "berurl",
                         "periode": ["pengembangan"] * 6 + ["uji"] * 6, "dasar": ["judul"] * 6 + ["judul+isi"] * 6})


def test_evaluate_by_period_never_mixes_periods_and_skips_unscored_days():
    gold = _gold_two_periods()
    days = ["2024-12-28", "2024-12-29", "2024-12-30", "2025-06-01", "2025-06-02", "2025-06-03"]
    day = pd.DataFrame({"key": days, "detail": [1.0, 2.0, 0.5, 1.5, 0.0, 2.5]}); day["rata2"] = day["detail"]
    t = analyze.evaluate_by_period(gold, {("haiku_v1", "day"): day}, n_boot=10)
    d = t[t.prompt == "detail"]
    assert dict(zip(d["periode"], d["n"])) == {"pengembangan": 3, "uji": 3}
    t2 = analyze.evaluate_by_period(gold, {("haiku_v1", "day"): day.iloc[:3]}, n_boot=10)
    assert set(t2["periode"]) == {"pengembangan"}                                      # uji tanpa skor: tidak dilaporkan, bukan NaN


def test_label_stats_split_by_period_and_basis():
    s = analyze.label_stats(_gold_two_periods())
    assert set(zip(s["periode"], s["dasar"])) == {("pengembangan", "judul"), ("uji", "judul+isi")}
    r = s[s.periode == "uji"].iloc[0]
    assert r["judul"] == 6 and r["hari"] == 3 and r["rata2"] == pytest.approx(7 / 6)


def test_notebook_cache_becomes_a_day_level_scorer_with_the_three_prompt_names(tmp_path):
    cache = tmp_path / "cache.csv"
    pd.DataFrame({"date": ["2024-12-28", "2025-06-01"], "news_sentiment_pemahaman": [3.0, 1.0], "news_sentiment_detail": [2.0, 1.0],
                  "news_sentiment_bullbear": [4.0, 4.0]}).to_csv(cache, index=False)
    preds = analyze.build_predictions(_gold_two_periods(), tmp_path / "kosong", notebook_cache=cache)
    df = preds[("notebook", "day")]
    assert list(df["key"]) == ["2024-12-28", "2025-06-01"] and list(df["rata2"]) == [3.0, 2.0]
    assert {"pemahaman", "detail", "bullbear"} <= set(df.columns)


def test_missing_notebook_cache_is_skipped_not_an_error(tmp_path):
    assert analyze.build_predictions(_gold_two_periods(), tmp_path / "kosong", notebook_cache=tmp_path / "tidak_ada.csv") == {}
