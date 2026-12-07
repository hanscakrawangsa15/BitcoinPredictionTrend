#!/usr/bin/env python3
"""Labeler untuk penilai tamu (kesepakatan antar-penilai). Terpisah dari labeler utama dan dari mode buta.

Jalankan:   python3 tools/labeler/guest.py            lalu buka tautan yang dicetak (memuat kode akses)
Laporan:    python3 tools/labeler/guest.py --report   (kesepakatan tiap tamu dengan label Anda; jalankan setelah tamu selesai)

Alur tamu: info + persetujuan + profil -> panduan -> 100 judul (sampel yang sama dengan label ulang buta, urutan diacak per tamu).
Yang dikirim ke tamu: judul, sumber, isi artikel. Tidak ada label Anda, tanggal, atau skor model.
Keluaran (semua di data/guest/): guests.csv (profil dan persetujuan), labels_<kode>.csv (label tiap tamu).
Labeler utama (port 8800), mode buta (port 8801), dan berkas labelnya tidak disentuh. Kode akses wajib untuk semua permintaan.
"""
import csv, hmac, json, os, random, re, secrets, sys, threading, time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import agreement
import blind

ROOT = blind.ROOT
DIR = ROOT / "data" / "guest"
GUESTS = DIR / "guests.csv"
TOKEN_FILE = ROOT / "data" / ".guest_token"
REPORT = DIR / "guest_report.txt"
PORT = 8802
HOST = "127.0.0.1" if "--local" in sys.argv else "0.0.0.0"
GUEST_COLS = ["kode", "waktu", "bersedia", "nama", "status", "latar_belakang", "asal", "pengalaman_kripto", "bahasa_inggris"]
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"        # tanpa huruf yang mirip (I, O, 0, 1)
KODE_RE = re.compile(r"^[A-HJ-NP-Z2-9]{8}$")
STATUS = {"mahasiswa", "bekerja", "lainnya"}
PENGALAMAN = {"tidak ada", "pemula (kurang dari 1 tahun)", "menengah (1 sampai 3 tahun)", "berpengalaman (lebih dari 3 tahun)"}
INGGRIS = {"dasar", "menengah", "lancar"}


def clean(s, n=120):
    """Teks bebas: dipotong, satu baris, dan dinetralkan dari awalan rumus agar aman dibuka di spreadsheet."""
    s = re.sub(r"\s+", " ", str(s or "")).strip()[:n]
    return "'" + s if s and s[0] in "=+-@" else s


def new_kode(existing):
    while True:
        k = "".join(secrets.choice(ALPHABET) for _ in range(8))
        if k not in existing:
            return k


def load_guests(path=GUESTS):
    if not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["kode"]: r for r in csv.DictReader(f) if r["kode"]}


def append_guest(row, path=GUESTS):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=GUEST_COLS)
        if new:
            w.writeheader()
        w.writerow(row)


def validate_profile(b):
    """Kembalikan (baris profil, galat). Persetujuan 'tidak' tidak menyimpan data pribadi apa pun."""
    if b.get("bersedia") == "tidak":
        return {"bersedia": "tidak"}, None
    if b.get("bersedia") != "ya":
        return None, "Pilih bersedia atau tidak."
    nama = clean(b.get("nama"), 80)
    if not nama:
        return None, "Isi nama (boleh inisial)."
    if b.get("status") not in STATUS:
        return None, "Pilih status."
    if not clean(b.get("latar_belakang")):
        return None, "Isi latar belakang (kampus dan jurusan, atau bidang pekerjaan)."
    if b.get("pengalaman_kripto") not in PENGALAMAN or b.get("bahasa_inggris") not in INGGRIS:
        return None, "Lengkapi pengalaman kripto dan kemampuan bahasa Inggris."
    return {"bersedia": "ya", "nama": nama, "status": b["status"], "latar_belakang": clean(b.get("latar_belakang")),
            "asal": clean(b.get("asal")), "pengalaman_kripto": b["pengalaman_kripto"], "bahasa_inggris": b["bahasa_inggris"]}, None


def order_for(kode, ids):
    """Urutan tampil acak yang tetap untuk satu tamu (sama setiap dibuka, beda antar tamu)."""
    o = list(ids)
    random.Random(kode).shuffle(o)
    return o


def load_token():
    if TOKEN_FILE.exists() and len(TOKEN_FILE.read_text().strip()) >= 24:
        return TOKEN_FILE.read_text().strip()
    t = secrets.token_urlsafe(24)
    fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(t)
    return t


def label_path(kode):
    assert KODE_RE.match(kode)
    return DIR / f"labels_{kode}.csv"


# ---------- laporan ----------
def print_report():
    guests = {k: v for k, v in load_guests().items() if v.get("bersedia") == "ya"}
    gold = blind.load_gold()
    own_blind = blind.BlindStore(blind.OUT).all()
    # label buta Anda sendiri sebagai pembanding kedua, dalam bentuk baris "gold" semu
    blind_rows = [{"row_id": str(i), "manual_label": str(v["label"]), "labeled_at": v["at"], "date": "2100-01-01"} for i, v in own_blind.items()]
    f = lambda x, d=2: "–" if x != x else f"{x:.{d}f}".replace(".", ",")
    lines = []
    for kode, g in guests.items():
        if not label_path(kode).exists():
            continue
        st = blind.BlindStore(label_path(kode)).all()
        if not st:
            continue
        for nama, ref in (("label asli Anda", gold), ("label buta Anda", blind_rows)):
            if nama == "label buta Anda" and not blind_rows:
                continue
            r = blind.report(ref, st)
            if r["n"] < 3:
                continue
            lines.append(f"Penilai {kode} ({g['status']}, {g['bahasa_inggris']}, kripto: {g['pengalaman_kripto']}) vs {nama}: n={r['n']} | "
                         f"Spearman {f(r['spearman'])} | weighted kappa {f(r['qwk'])} | kappa 3 kelas {f(r['kappa3'])} | "
                         f"sama persis {f(r['persen_sama_persis'], 0)}% | selisih <=1 {f(r['persen_dalam_1'], 0)}% | kelas sama {f(r['persen_3kelas_sama'], 0)}% | bias tamu-Anda {f(-r['bias_buta_minus_lama'])}")
    if not lines:
        sys.exit("Belum ada tamu yang bersedia dan sudah memberi label.")
    asli = {int(r["row_id"]): float(r["manual_label"]) for r in gold}
    buta = {i: float(v["label"]) for i, v in own_blind.items()}
    per_tamu = {k: {i: float(v["label"]) for i, v in blind.BlindStore(label_path(k)).all().items()} for k in guests if label_path(k).exists()}
    ids = set(buta) | {i for t in per_tamu.values() for i in t}
    lines += [""] + agreement.three_rater_lines({i: asli[i] for i in ids if i in asli}, buta, {k: t for k, t in per_tamu.items() if t})
    txt = "\n".join(lines + ["", "n kecil -> selang kepercayaan lebar; tamu bukan pakar keuangan. Bias = rata-rata (nilai tamu minus nilai Anda)."])
    DIR.mkdir(parents=True, exist_ok=True); REPORT.write_text(txt, encoding="utf-8"); print(txt)


# ---------- server ----------
def serve():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import server as main_labeler                      # pemakaian ulang ekstraksi dan terjemahan; hanya baca

    main_labeler.load_override()
    gold = blind.load_gold()
    by = {int(r["row_id"]): r for r in gold}
    ids = blind.load_sample(blind.SAMPLE, gold)
    token, lock = load_token(), threading.Lock()
    DIR.mkdir(parents=True, exist_ok=True)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
            b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store"); self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers(); self.wfile.write(b)

        def _cookie(self, name):
            for part in (self.headers.get("Cookie") or "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == name:
                    return v
            return ""

        def _gate(self):
            return hmac.compare_digest(self._cookie("gk"), token)

        def _kode(self):
            k = self._cookie("gid")
            g = load_guests().get(k) if KODE_RE.match(k) else None
            return k if g and g.get("bersedia") == "ya" else None

        def _body(self):
            return json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 20000)))

        def _items(self, kode):
            return order_for(kode, ids)

        def _payload(self, kode, i):
            order = self._items(kode); rid = order[i]
            p = blind.item_payload(by[rid], (blind.BlindStore(label_path(kode)).get(rid) or {}).get("label"), main_labeler.OVERRIDE.get(rid), i, len(order))
            return p

        def do_GET(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if not self._gate():
                k = (q.get("k") or [""])[0]
                if u.path == "/" and k and hmac.compare_digest(k, token):
                    return self._send(302, b"", "text/plain", {"Location": "/", "Set-Cookie": f"gk={token}; Path=/; Max-Age=2592000; HttpOnly; SameSite=Strict"})
                return self._send(403, "Akses ditolak. Buka tautan undangan lengkap dari peneliti.".encode(), "text/plain; charset=utf-8")
            if u.path == "/":
                return self._send(200, (Path(__file__).parent / "guest.html").read_bytes(), "text/html; charset=utf-8")
            if u.path == "/api/me":
                kode = self._kode()
                if not kode:
                    return self._send(200, {"registered": False})
                with lock:
                    st = blind.BlindStore(label_path(kode)); order = self._items(kode)
                    done = sum(1 for r in order if st.get(r)); first = next((i for i, r in enumerate(order) if not st.get(r)), len(order) - 1)
                return self._send(200, {"registered": True, "kode": kode, "total": len(order), "done": done, "first_todo": first})
            kode = self._kode()
            if not kode:
                return self._send(401, {"error": "belum terdaftar"})
            order = self._items(kode)
            if u.path == "/api/item":
                try:
                    i = int((q.get("i") or ["0"])[0]); assert 0 <= i < len(order)
                except Exception:
                    return self._send(400, {"error": "indeks tidak valid"})
                with lock:
                    return self._send(200, self._payload(kode, i))
            if u.path in ("/api/extract", "/api/translate"):
                try:
                    rid = int((q.get("id") or ["-1"])[0]); assert rid in order
                except Exception:
                    return self._send(400, {"error": "id tidak valid"})
                return self._send(200, main_labeler.get_extract(rid).result() if u.path.endswith("extract") else main_labeler.translate_item(rid))
            self._send(404, {"error": "tidak ditemukan"})

        def do_POST(self):
            path = urlparse(self.path).path
            if not self._gate():
                return self._send(403, {"error": "akses ditolak"})
            origin = self.headers.get("Origin")
            if origin is not None and urlparse(origin).netloc != self.headers.get("Host"):
                return self._send(403, {"error": "origin ditolak"})
            try:
                b = self._body()
            except Exception:
                return self._send(400, {"error": "data tidak valid"})
            if path == "/api/register":
                row, err = validate_profile(b)
                if err:
                    return self._send(400, {"error": err})
                with lock:
                    guests = load_guests()
                    kode = new_kode(guests)
                    append_guest({**{c: "" for c in GUEST_COLS}, **row, "kode": kode, "waktu": time.strftime("%Y-%m-%d %H:%M:%S")})
                if row["bersedia"] == "tidak":
                    return self._send(200, {"declined": True})
                return self._send(200, {"kode": kode}, extra={"Set-Cookie": f"gid={kode}; Path=/; Max-Age=2592000; HttpOnly; SameSite=Strict"})
            if path == "/api/resume":
                kode = str(b.get("kode", "")).strip().upper()
                g = load_guests().get(kode) if KODE_RE.match(kode) else None
                if not g or g.get("bersedia") != "ya":
                    return self._send(404, {"error": "Kode peserta tidak ditemukan."})
                return self._send(200, {"kode": kode}, extra={"Set-Cookie": f"gid={kode}; Path=/; Max-Age=2592000; HttpOnly; SameSite=Strict"})
            if path == "/api/label":
                kode = self._kode()
                if not kode:
                    return self._send(401, {"error": "belum terdaftar"})
                order = self._items(kode)
                try:
                    rid, label = int(b["id"]), b["label"]
                    assert rid in order
                    label = None if label is None else int(label)
                    with lock:
                        blind.BlindStore(label_path(kode)).set(rid, label)
                        return self._send(200, self._payload(kode, order.index(rid)))
                except Exception:
                    return self._send(400, {"error": "data tidak valid (label harus bilangan bulat -10 sampai 10)"})
            self._send(404, {"error": "tidak ditemukan"})

    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as so:
            so.connect(("192.0.2.1", 9)); ip = so.getsockname()[0]
    except OSError:
        ip = "127.0.0.1"
    print(f"{len(ids)} judul dalam sampel; {len([g for g in load_guests().values() if g.get('bersedia') == 'ya'])} tamu terdaftar.")
    print(f"Tautan undangan (rahasia, untuk tamu): http://{'127.0.0.1' if HOST == '127.0.0.1' else ip}:{PORT}/?k={token}")
    print("Ctrl+C untuk berhenti. Tamu di luar jaringan ini membutuhkan jalur akses terpisah (lihat penjelasan peneliti).")
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()


if __name__ == "__main__":
    print_report() if "--report" in sys.argv else serve()
