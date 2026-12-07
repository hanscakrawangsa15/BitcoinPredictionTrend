#!/usr/bin/env python3
"""Mode label ulang buta (untuk kappa intra-penilai). Terpisah dari labeler utama.

Jalankan:   python3 tools/labeler/blind.py          lalu buka http://127.0.0.1:8801
Laporan:    python3 tools/labeler/blind.py --report  (bandingkan dengan label lama; jangan dijalankan sebelum selesai melabeli)

Yang tampil hanya judul, sumber, dan isi artikel. Tidak ada label lama, tanggal, atau rata-rata harian; urutan diacak.
Keluaran: data/blind_labels.csv (row_id, blind_label, labeled_at). Labeler utama (port 8800) dan berkasnya tidak disentuh.
"""
import csv, json, math, os, random, sys, tempfile, threading, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "data" / "news_labeled_manual.csv"
SAMPLE = ROOT / "data" / "blind_sample.json"
OUT = ROOT / "data" / "blind_labels.csv"
REPORT = ROOT / "data" / "blind_report.txt"
HOST, PORT = "127.0.0.1", 8801
N_SAMPLE, SEED, MIN_DATE = 100, 20261122, "2018-02-01"


def load_gold(path=GOLD):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pick_sample(rows, n, seed):
    """n row_id acak (tanpa ulang), urutan tampil juga acak. Baris percobaan sebelum 2018 tidak ikut."""
    ids = sorted(int(r["row_id"]) for r in rows if r["date"] >= MIN_DATE)
    rng = random.Random(seed)
    rng.shuffle(ids)
    return ids[:n]


def load_sample(path, rows, n=N_SAMPLE, seed=SEED):
    """Sampel disimpan sekali; label yang bertambah kemudian tidak mengubahnya."""
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["ids"]
    ids = pick_sample(rows, n, seed)
    path.write_text(json.dumps({"seed": seed, "dibuat": time.strftime("%Y-%m-%d %H:%M:%S"), "ids": ids}), encoding="utf-8")
    return ids


class BlindStore:
    """row_id -> {label, at}. Hanya label buta; tidak menyimpan label lama maupun judul."""

    def __init__(self, path):
        self.path, self.d = Path(path), {}
        if self.path.exists():
            with open(self.path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    self.d[int(r["row_id"])] = {"label": int(r["blind_label"]), "at": r["labeled_at"]}

    def get(self, rid):
        return self.d.get(rid)

    def all(self):
        return dict(self.d)

    def set(self, rid, label):
        if label is None:
            self.d.pop(rid, None)
        else:
            if isinstance(label, bool) or not isinstance(label, int) or not -10 <= label <= 10:
                raise ValueError("label harus bilangan bulat -10 sampai 10")
            self.d[rid] = {"label": label, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._save()

    def _save(self):
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["row_id", "blind_label", "labeled_at"])
            for rid, v in sorted(self.d.items()):
                w.writerow([rid, v["label"], v["at"]])
        os.replace(tmp, self.path)


def item_payload(row, blind_label, alt, i, total):
    """Satu berita untuk layar. Sengaja tanpa label lama dan tanpa tanggal."""
    return {"i": i, "total": total, "id": int(row["row_id"]), "title": row["title"], "source": row["source"],
            "url": row.get("url", ""), "alt": alt, "label": blind_label}


# ---------- laporan (Python murni: tidak butuh numpy/sklearn) ----------
def _ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r, i = [0.0] * len(x), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def _pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    sa = math.sqrt(sum((x - ma) ** 2 for x in a)); sb = math.sqrt(sum((y - mb) ** 2 for y in b))
    return float("nan") if sa == 0 or sb == 0 else sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb)


def _qwk(a, b, lo=-10, hi=10):
    k = hi - lo + 1
    O = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        O[x - lo][y - lo] += 1
    n = len(a)
    ra = [sum(O[i]) for i in range(k)]; rb = [sum(O[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * O[i][j]; den += w * ra[i] * rb[j] / n
    return float("nan") if den == 0 else 1 - num / den


def _cls(v):
    return 1 if v >= 1 else -1 if v <= -1 else 0


def _kappa3(a, b):
    n = len(a); po = sum(_cls(x) == _cls(y) for x, y in zip(a, b)) / n
    pe = sum((sum(_cls(x) == c for x in a) / n) * (sum(_cls(y) == c for y in b) / n) for c in (-1, 0, 1))
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def report(gold_rows, blind):
    """Bandingkan label lama (gold) dengan label buta untuk row_id yang sudah dilabeli ulang."""
    by = {int(r["row_id"]): r for r in gold_rows}
    ids = sorted(i for i in blind if i in by)
    a = [int(by[i]["manual_label"]) for i in ids]; b = [blind[i]["label"] for i in ids]
    n = len(ids)
    gaps = sorted((datetime.strptime(blind[i]["at"], "%Y-%m-%d %H:%M:%S") - datetime.strptime(by[i]["labeled_at"], "%Y-%m-%d %H:%M:%S")).total_seconds() / 86400 for i in ids)
    mid = gaps[n // 2] if n % 2 else (gaps[n // 2 - 1] + gaps[n // 2]) / 2
    return {"n": n, "spearman": _pearson(_ranks(a), _ranks(b)), "qwk": _qwk(a, b), "kappa3": _kappa3(a, b),
            "persen_sama_persis": 100 * sum(x == y for x, y in zip(a, b)) / n,
            "persen_dalam_1": 100 * sum(abs(x - y) <= 1 for x, y in zip(a, b)) / n,
            "persen_3kelas_sama": 100 * sum(_cls(x) == _cls(y) for x, y in zip(a, b)) / n,
            "selisih_rata2": sum(abs(x - y) for x, y in zip(a, b)) / n, "bias_buta_minus_lama": sum(y - x for x, y in zip(a, b)) / n,
            "selisih_median_hari": mid}


def print_report():
    gold = load_gold(); blind = BlindStore(OUT).all()
    if not blind:
        sys.exit("Belum ada label buta.")
    r = report(gold, blind)
    f = lambda x, d=2: "–" if x != x else f"{x:.{d}f}".replace(".", ",")
    txt = "\n".join([f"Label ulang buta: {r['n']} judul (dari sampel {N_SAMPLE}).",
                     f"Jeda median antara label lama dan label ulang: {f(r['selisih_median_hari'], 1)} hari.",
                     f"Spearman {f(r['spearman'])} | weighted kappa (-10..10) {f(r['qwk'])} | kappa 3 kelas {f(r['kappa3'])}",
                     f"Sama persis {f(r['persen_sama_persis'], 0)}% | selisih paling banyak 1 poin {f(r['persen_dalam_1'], 0)}% | kelas (neg/netral/pos) sama {f(r['persen_3kelas_sama'], 0)}%",
                     f"Rata-rata |selisih| {f(r['selisih_rata2'])} | bias (buta minus lama) {f(r['bias_buta_minus_lama'])}",
                     "", "Ini batas atas kesepakatan yang realistis bagi pemberi skor otomatis: mesin tidak bisa diharapkan lebih konsisten dengan Anda daripada Anda sendiri.",
                     "n kecil -> selang kepercayaan lebar; satu penilai, satu jeda."])
    REPORT.write_text(txt, encoding="utf-8"); print(txt)


# ---------- server ----------
def serve():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse
    import server as main_labeler                      # pemakaian ulang ekstraksi dan terjemahan; hanya baca

    main_labeler.load_override()
    gold = load_gold()
    by = {int(r["row_id"]): r for r in gold}
    order = load_sample(SAMPLE, gold)
    pos = {rid: i for i, rid in enumerate(order)}
    store, lock = BlindStore(OUT), threading.Lock()

    def payload(i):
        rid = order[i]
        return item_payload(by[rid], (store.get(rid) or {}).get("label"), main_labeler.OVERRIDE.get(rid), i, len(order))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

        def _rid(self, q):
            try:
                rid = int((q.get("id") or ["-1"])[0]); assert rid in pos; return rid
            except Exception:
                return None

        def do_GET(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if u.path == "/":
                return self._send(200, (Path(__file__).parent / "blind.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                with lock:
                    done = [i for i, rid in enumerate(order) if store.get(rid)]
                    first = next((i for i, rid in enumerate(order) if not store.get(rid)), len(order) - 1)
                return self._send(200, {"total": len(order), "done": len(done), "first_todo": first})
            if u.path == "/api/item":
                try:
                    i = int((q.get("i") or ["0"])[0]); assert 0 <= i < len(order)
                except Exception:
                    return self._send(400, {"error": "indeks tidak valid"})
                with lock:
                    return self._send(200, payload(i))
            if u.path in ("/api/extract", "/api/translate"):
                rid = self._rid(q)
                if rid is None:
                    return self._send(400, {"error": "id tidak valid"})
                return self._send(200, main_labeler.get_extract(rid).result() if u.path.endswith("extract") else main_labeler.translate_item(rid))
            self._send(404, {"error": "tidak ditemukan"})

        def do_POST(self):
            if urlparse(self.path).path != "/api/label":
                return self._send(404, {"error": "tidak ditemukan"})
            if self.headers.get("Origin") not in (None, f"http://{HOST}:{PORT}", f"http://localhost:{PORT}"):
                return self._send(403, {"error": "origin ditolak"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                rid, label = int(body["id"]), body["label"]
                assert rid in pos
                if label is not None:
                    label = int(label)
                with lock:
                    store.set(rid, label)
                    return self._send(200, payload(pos[rid]))
            except Exception:
                return self._send(400, {"error": "data tidak valid (label harus bilangan bulat -10 sampai 10)"})

    print(f"{len(order)} judul dalam sampel, {len(store.all())} sudah dilabeli ulang.")
    print(f"Buka http://{HOST}:{PORT}   (Ctrl+C untuk berhenti)")
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()


if __name__ == "__main__":
    print_report() if "--report" in sys.argv else serve()
