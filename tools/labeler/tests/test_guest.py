import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest

import guest

OK = {"bersedia": "ya", "nama": "Budi", "status": "mahasiswa", "latar_belakang": "S1 Informatika", "asal": "",
      "pengalaman_kripto": "tidak ada", "bahasa_inggris": "menengah"}


def test_decline_stores_no_personal_data():
    row, err = guest.validate_profile({"bersedia": "tidak", "nama": "Budi", "latar_belakang": "rahasia"})
    assert err is None and row == {"bersedia": "tidak"}


@pytest.mark.parametrize("patch", [{"bersedia": ""}, {"nama": "  "}, {"status": "x"}, {"latar_belakang": ""},
                                   {"pengalaman_kripto": "ahli"}, {"bahasa_inggris": ""}])
def test_invalid_profile_rejected(patch):
    row, err = guest.validate_profile({**OK, **patch})
    assert row is None and err


def test_valid_profile_and_formula_text_neutralised():
    row, err = guest.validate_profile({**OK, "nama": "=HYPERLINK(\"http://x\")", "asal": "A" * 500})
    assert err is None and row["nama"].startswith("'=") and len(row["asal"]) <= 120


def test_kode_format_and_uniqueness():
    ks = {guest.new_kode(set()) for _ in range(50)}
    assert len(ks) == 50 and all(guest.KODE_RE.match(k) for k in ks)
    assert guest.new_kode({"AAAAAAAA"}) != "AAAAAAAA"


def test_label_path_rejects_traversal():
    for bad in ("../x", "ABCDEFG", "abcdefgh", "AAAAAAA0"):
        with pytest.raises(AssertionError):
            guest.label_path(bad)
    assert guest.label_path("ABCDEFGH").name == "labels_ABCDEFGH.csv"


def test_order_is_stable_per_guest_and_differs_between_guests():
    ids = list(range(100))
    a1, a2, b = guest.order_for("AAAAAAAA", ids), guest.order_for("AAAAAAAA", ids), guest.order_for("BBBBBBBB", ids)
    assert a1 == a2 and a1 != b and sorted(a1) == ids


def test_guest_roundtrip(tmp_path):
    p = tmp_path / "g.csv"
    guest.append_guest({**{c: "" for c in guest.GUEST_COLS}, **OK, "kode": "AAAAAAAA", "waktu": "t"}, p)
    guest.append_guest({**{c: "" for c in guest.GUEST_COLS}, "bersedia": "tidak", "kode": "BBBBBBBB", "waktu": "t"}, p)
    g = guest.load_guests(p)
    assert g["AAAAAAAA"]["nama"] == "Budi" and g["BBBBBBBB"]["nama"] == "" and g["BBBBBBBB"]["bersedia"] == "tidak"
