import csv, json, sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import blind  # noqa: E402


def gold_rows(n=300):
    return [{"row_id": i, "date": f"2024-{1 + i % 12:02d}-{1 + i % 27:02d}", "title": f"t{i}", "source": "s", "url": "",
             "source_db": "cryptocompare", "manual_label": str((i % 9) - 3), "labeled_at": "2026-11-20 10:00:00"} for i in range(n)]


def test_pick_sample_is_reproducible_unique_shuffled_and_skips_pre_2018():
    rows = gold_rows() + [{"row_id": 9999, "date": "2013-01-01", "title": "trial", "source": "s", "url": "", "source_db": "x", "manual_label": "1", "labeled_at": "t"}]
    a = blind.pick_sample(rows, 100, seed=7)
    assert a == blind.pick_sample(rows, 100, seed=7) and len(set(a)) == 100 and 9999 not in a
    assert a != sorted(a)                                  # urutan acak, bukan urut baris atau tanggal
    assert a != blind.pick_sample(rows, 100, seed=8)


def test_pick_sample_never_exceeds_available_rows():
    assert len(blind.pick_sample(gold_rows(10), 100, seed=1)) == 10


def test_sample_is_stored_and_stays_stable_when_gold_grows(tmp_path):
    f = tmp_path / "sample.json"
    first = blind.load_sample(f, gold_rows(300), 100, seed=3)
    again = blind.load_sample(f, gold_rows(500), 100, seed=3)   # label bertambah: sampel tidak boleh berubah
    assert first == again and json.loads(f.read_text())["ids"] == first


def test_blind_store_roundtrip_has_no_original_label_or_title(tmp_path):
    f = tmp_path / "blind.csv"
    store = blind.BlindStore(f)
    store.set(5, 3); store.set(6, -2); store.set(5, None)
    assert store.get(5) is None and store.get(6)["label"] == -2
    again = blind.BlindStore(f)
    assert again.get(6)["label"] == -2 and len(again.all()) == 1
    header = next(csv.reader(open(f, encoding="utf-8")))
    assert header == ["row_id", "blind_label", "labeled_at"]


@pytest.mark.parametrize("bad", [11, -11, "x", 1.5, None.__class__])
def test_blind_store_rejects_out_of_range_labels(tmp_path, bad):
    with pytest.raises(ValueError):
        blind.BlindStore(tmp_path / "b.csv").set(1, bad)


def test_item_payload_hides_original_label_date_and_day_context():
    rows = gold_rows(5)
    p = blind.item_payload(rows[2], blind_label=None, alt=None, i=0, total=5)
    assert set(p) == {"i", "total", "id", "title", "source", "url", "alt", "label"} and p["label"] is None
    assert "manual_label" not in p and "date" not in p


def test_report_perfect_and_disagreeing():
    rows = [{"row_id": i, "manual_label": str(v), "labeled_at": "2026-11-12 10:00:00"} for i, v in enumerate([-3, -1, 0, 2, 4, 5, 3, -2, 1, 6])]
    same = {r["row_id"]: {"label": int(r["manual_label"]), "at": "2026-11-22 10:00:00"} for r in rows}
    rep = blind.report(rows, same)
    assert rep["n"] == 10 and rep["qwk"] == pytest.approx(1.0) and rep["spearman"] == pytest.approx(1.0)
    assert rep["persen_sama_persis"] == 100 and rep["selisih_median_hari"] == pytest.approx(10.0)
    flipped = {r["row_id"]: {"label": -int(r["manual_label"]), "at": "2026-11-22 10:00:00"} for r in rows}
    assert blind.report(rows, flipped)["spearman"] < -0.9


def test_report_counts_within_one_point_and_three_class_agreement():
    rows = [{"row_id": i, "manual_label": str(v), "labeled_at": "2026-11-12 10:00:00"} for i, v in enumerate([3, 3, -3, -3, 0])]
    other = {0: 3, 1: 4, 2: -3, 3: 1, 4: 0}
    rep = blind.report(rows, {k: {"label": v, "at": "2026-11-12 10:00:00"} for k, v in other.items()})
    assert rep["persen_sama_persis"] == 60 and rep["persen_dalam_1"] == 80
    assert rep["persen_3kelas_sama"] == 80      # -3 vs +1 beda tanda; sisanya sama kelas
