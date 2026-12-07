#!/usr/bin/env python3
"""Alat pelabelan sentimen manual (-10..10), per hari, maksimal 5 berita per hari.

Jalankan:  python3 tools/labeler/server.py   lalu buka http://127.0.0.1:8800
Keluaran (di folder data/), ditulis ulang otomatis setiap kali label disimpan:
  news_labeled_manual.csv      satu baris per berita yang sudah dilabeli
  sentiment_daily_manual.csv   rata-rata label per hari
"""
import csv, hashlib, hmac, html, json, os, re, secrets, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import requests

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "news_bitcoin_clean.csv"
OUT_NEWS = ROOT / "data" / "news_labeled_manual.csv"
OUT_DAILY = ROOT / "data" / "sentiment_daily_manual.csv"
PER_DAY = 5
PORT = 8800
LAN = "--lan" in sys.argv            # mode HP: dengarkan di jaringan Wi-Fi yang sama, wajib kode akses
HOST = "0.0.0.0" if LAN else "127.0.0.1"
TOKEN_FILE = ROOT / "data" / ".lan_token"
TOKEN = ""
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"

# ---------- data ----------
with open(SRC, newline="", encoding="utf-8") as f:
    ROWS = list(csv.DictReader(f))
for i, r in enumerate(ROWS):
    r["row_id"] = i


def _rank(r):  # urutan stabil: berita ber-URL dulu, lalu acak tetap (hash) agar sama setiap kali dibuka
    return (0 if r["url"] else 1, hashlib.md5(f'{r["row_id"]}'.encode()).hexdigest())


DAYS = {}  # tanggal -> daftar maksimal 5 baris yang ditampilkan
_by_day = {}
for r in ROWS:
    _by_day.setdefault(r["date"], []).append(r)
for d, rs in _by_day.items():
    DAYS[d] = sorted(rs, key=_rank)[:PER_DAY]
DATES = sorted(DAYS)

LOCK = threading.Lock()
LABELS = {}  # row_id -> {"label": int, "at": str}
NEWS_COLS = ["row_id", "date", "title", "source", "url", "source_db", "manual_label", "labeled_at", "url_dipakai", "dasar"]


def load_labels():
    if not OUT_NEWS.exists():
        return
    with open(OUT_NEWS, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rid = int(r["row_id"])
            if rid < len(ROWS) and ROWS[rid]["title"] == r["title"]:
                LABELS[rid] = {"label": int(r["manual_label"]), "at": r["labeled_at"]}


def _atomic_csv(path, header, rows):
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def daily_stats():
    out = []
    for d in DATES:
        shown = DAYS[d]
        got = [LABELS[r["row_id"]]["label"] for r in shown if r["row_id"] in LABELS]
        if not got:
            continue
        out.append((d, len(_by_day[d]), len(shown), len(got), round(sum(got) / len(got), 4), int(len(got) == len(shown))))
    return out


def dasar(rid):
    """Bahan yang tersedia saat melabeli: 'judul+isi' bila ada tautan (asli/pengganti), selain itu 'judul'.
    Ini ketersediaan tautan, bukan jaminan ekstraksi isi berhasil."""
    return "judul+isi" if (OVERRIDE.get(rid) or ROWS[rid]["url"]) else "judul"


def save_all():
    _atomic_csv(OUT_NEWS, NEWS_COLS, [
        [rid, ROWS[rid]["date"], ROWS[rid]["title"], ROWS[rid]["source"], ROWS[rid]["url"], ROWS[rid]["source_db"], v["label"], v["at"],
         OVERRIDE.get(rid) or ROWS[rid]["url"],   # tautan yang dipakai membaca: pengganti bila ada, jika tidak URL asli
         dasar(rid)]
        for rid, v in sorted(LABELS.items())
    ])
    _atomic_csv(OUT_DAILY, ["date", "news_total_that_day", "news_shown", "news_labeled", "sentiment_mean", "day_complete"], daily_stats())


# ---------- ekstraksi artikel ----------
SKIP = {"script", "style", "noscript", "nav", "footer", "aside", "form", "header", "svg", "button", "iframe"}


class Extractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.in_article = 0
        self.in_p = False
        self.in_title = False
        self.in_h1 = False
        self.in_ld = False
        self.title = ""
        self.h1 = ""
        self.og = ""
        self.ld = []
        self.cur = []
        self.paras = []       # semua <p>
        self.art_paras = []   # <p> di dalam <article>

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and a.get("property") == "og:title":
            self.og = a.get("content") or ""
        if tag == "script" and "ld+json" in (a.get("type") or ""):
            self.in_ld = True
            self.ld.append("")
            return
        if tag in SKIP:
            self.skip += 1
        if tag == "article":
            self.in_article += 1
        if tag == "title":
            self.in_title = True
        if tag == "h1":
            self.in_h1 = True
        if tag == "p" and not self.skip:
            self.in_p, self.cur = True, []

    def handle_endtag(self, tag):
        if tag == "script" and self.in_ld:
            self.in_ld = False
            return
        if tag in SKIP and self.skip:
            self.skip -= 1
        if tag == "article" and self.in_article:
            self.in_article -= 1
        if tag == "title":
            self.in_title = False
        if tag == "h1":
            self.in_h1 = False
        if tag == "p" and self.in_p:
            self.in_p = False
            t = re.sub(r"\s+", " ", "".join(self.cur)).strip()
            if len(t) >= 40:
                self.paras.append(t)
                if self.in_article:
                    self.art_paras.append(t)

    def handle_data(self, data):
        if self.in_ld:
            self.ld[-1] += data
            return
        if self.in_title:
            self.title += data
        if self.in_h1 and not self.h1:
            self.h1 += data
        if self.in_p and not self.skip:
            self.cur.append(data)


def _find_body(obj):
    if isinstance(obj, dict):
        b = obj.get("articleBody")
        if isinstance(b, str) and len(b) > 200:
            return b
        for v in obj.values():
            r = _find_body(v)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_body(v)
            if r:
                return r
    return None


def extract_url(url):
    """Kembalikan {ok, title, text, reason}. ok=False berarti tampilkan tautan saja."""
    if not url:
        return {"ok": False, "reason": "Baris ini tidak punya URL."}
    if urlparse(url).scheme not in ("http", "https"):
        return {"ok": False, "reason": "URL tidak valid."}
    try:
        resp = requests.get(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=(6, 12), stream=True)
        raw = resp.raw.read(2_500_000, decode_content=True)
        status = resp.status_code
        if status >= 400:
            return {"ok": False, "reason": f"Situs membalas HTTP {status} (kemungkinan diblokir atau halaman sudah tidak ada)."}
        enc = resp.encoding if resp.encoding and "html" in resp.headers.get("content-type", "") and "charset" in resp.headers.get("content-type", "") else "utf-8"
        page = raw.decode(enc, errors="replace")
    except requests.RequestException as e:
        return {"ok": False, "reason": f"Gagal membuka halaman ({type(e).__name__})."}
    if re.search(r"just a moment|attention required|enable javascript and cookies", page[:4000], re.I):
        return {"ok": False, "reason": "Halaman dilindungi pemeriksaan bot (Cloudflare)."}
    p = Extractor()
    try:
        p.feed(page)
    except Exception:
        pass
    title = html.unescape((p.og or p.h1 or p.title).strip())
    text = None
    for blob in p.ld:
        try:
            text = _find_body(json.loads(blob))
        except Exception:
            continue
        if text:
            break
    if not text:
        seen, paras = set(), []
        for t in (p.art_paras if sum(map(len, p.art_paras)) > 300 else p.paras):
            if t not in seen:
                seen.add(t)
                paras.append(t)
        text = "\n\n".join(paras)
    text = text.strip()
    if len(text) < 300:
        return {"ok": False, "title": title, "reason": "Isi artikel tidak berhasil diambil (halaman memakai JavaScript, berbayar, atau terlalu pendek)."}
    return {"ok": True, "title": title, "text": text[:8000], "truncated": len(text) > 8000}


OUT_OVR = ROOT / "data" / "url_override.json"
OVERRIDE = {}   # row_id -> tautan pengganti yang ditempel pengguna (hasil mencari judul di Google)


def load_override():
    try:
        OVERRIDE.update({int(k): v for k, v in json.loads(OUT_OVR.read_text(encoding="utf-8")).items()})
    except (OSError, ValueError):
        pass


def save_override():
    fd, tmp = tempfile.mkstemp(dir=OUT_OVR.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in sorted(OVERRIDE.items())}, f, ensure_ascii=False, indent=1)
    os.replace(tmp, OUT_OVR)


def wayback_url(url):
    """Salinan arsip (Wayback Machine) dari URL asli, atau None. Bentuk 'id_' memberi HTML asli tanpa bilah arsip."""
    try:
        j = requests.get("https://archive.org/wayback/available", params={"url": url}, headers={"User-Agent": UA}, timeout=(6, 12)).json()
        snap = (j.get("archived_snapshots") or {}).get("closest")
    except (requests.RequestException, ValueError):
        return None
    if not snap or not snap.get("available"):
        return None
    return re.sub(r"/web/(\d+)/", r"/web/\1id_/", snap["url"].replace("http://", "https://", 1), count=1)


def extract_row(rid):
    """Urutan: tautan pengganti buatan pengguna; tautan asli; salinan arsip bila tautan asli gagal."""
    url, alt = ROWS[rid]["url"], OVERRIDE.get(rid)
    if alt:
        res = extract_url(alt)
        res.update(via="manual", via_url=alt)
        if not res["ok"]:
            res["reason"] = "Tautan pengganti: " + res["reason"]
        return res
    res = extract_url(url)
    if not res["ok"] and url:
        snap = wayback_url(url)
        if snap:
            arc = extract_url(snap)
            if arc["ok"]:
                arc.update(via="arsip", via_url=snap)
                return arc
    return res


POOL = ThreadPoolExecutor(4)
CACHE = {}  # row_id -> Future


def get_extract(rid):
    with LOCK:
        fut = CACHE.get(rid)
        if fut is None:
            fut = CACHE[rid] = POOL.submit(extract_row, rid)
            if len(CACHE) > 300:
                CACHE.pop(next(iter(CACHE)))
    return fut


# ---------- terjemahan (endpoint publik Google Translate, tanpa kunci) ----------
TR_CACHE = {}


TR_LOCK = threading.Lock()   # satu permintaan pada satu waktu + jeda kecil, agar tidak kena batas laju
_tr_state = {"last": 0.0, "primary_down_until": 0.0}


def _gt_primary(text):
    r = requests.post("https://translate.googleapis.com/translate_a/single",
                      params={"client": "gtx", "sl": "auto", "tl": "id", "dt": "t"},
                      data={"q": text}, headers={"User-Agent": UA}, timeout=(6, 20))
    r.raise_for_status()
    return "".join(seg[0] for seg in r.json()[0] if seg and seg[0])


def _gt_fallback(text):
    r = requests.post("https://clients5.google.com/translate_a/t",
                      params={"client": "dict-chrome-ex", "sl": "auto", "tl": "id"},
                      data={"q": text}, headers={"User-Agent": UA}, timeout=(6, 20))
    r.raise_for_status()
    j = r.json()
    return j[0][0] if isinstance(j[0], list) else j[0]


def gt(text):
    with TR_LOCK:
        wait = 0.35 - (time.time() - _tr_state["last"])
        if wait > 0:
            time.sleep(wait)
        try:
            order = [_gt_fallback, _gt_primary] if time.time() < _tr_state["primary_down_until"] else [_gt_primary, _gt_fallback]
            err = None
            for fn in order:
                try:
                    out = fn(text)
                    if out:
                        return out
                except requests.RequestException as e:
                    err = e
                    if fn is _gt_primary:
                        _tr_state["primary_down_until"] = time.time() + 600
            raise err or RuntimeError("terjemahan kosong")
        finally:
            _tr_state["last"] = time.time()


def translate_item(rid):
    if rid in TR_CACHE:
        return TR_CACHE[rid]
    try:
        out = {"ok": True, "title": gt(ROWS[rid]["title"]), "text": None}
        ex = get_extract(rid).result() if (ROWS[rid]["url"] or rid in OVERRIDE) else {}
        if ex.get("ok"):
            chunks, cur = [], ""
            for para in ex["text"].split("\n\n"):
                if cur and len(cur) + len(para) > 3500:
                    chunks.append(cur)
                    cur = ""
                cur += ("\n\n" if cur else "") + para
            if cur:
                chunks.append(cur)
            out["text"] = "\n\n".join(gt(c) for c in chunks)
    except Exception as e:
        return {"ok": False, "reason": f"Terjemahan gagal ({type(e).__name__}). Coba lagi sebentar lagi."}
    TR_CACHE[rid] = out
    return out


# ---------- HTTP ----------
def item(r):
    lab = LABELS.get(r["row_id"])
    return {"id": r["row_id"], "title": r["title"], "source": r["source"], "url": r["url"], "alt": OVERRIDE.get(r["row_id"]), "label": lab["label"] if lab else None}


def day_payload(d):
    rs = DAYS[d]
    got = [LABELS[r["row_id"]]["label"] for r in rs if r["row_id"] in LABELS]
    return {"date": d, "total": len(_by_day[d]), "items": [item(r) for r in rs],
            "mean": round(sum(got) / len(got), 2) if got else None}


def load_token():
    """Kode akses acak, disimpan agar HP tidak perlu masuk ulang setiap server dinyalakan lagi."""
    if TOKEN_FILE.exists():
        t = TOKEN_FILE.read_text().strip()
        if len(t) >= 24:
            return t
    t = secrets.token_urlsafe(24)
    fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(t)
    return t


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _cookie_ok(self):
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == "lk" and hmac.compare_digest(v, TOKEN):
                return True
        return False

    def _send(self, code, body, ctype="application/json; charset=utf-8", extra=None):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if LAN and not self._cookie_ok():
            k = (q.get("k") or [""])[0]
            if u.path == "/" and k and hmac.compare_digest(k, TOKEN):  # masuk pertama kali: simpan cookie lalu bersihkan URL
                return self._send(302, b"", "text/plain", {
                    "Location": "/", "Set-Cookie": f"lk={TOKEN}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Strict"})
            return self._send(403, b"Akses ditolak. Buka tautan lengkap dari terminal (dengan ?k=...).", "text/plain; charset=utf-8")
        if u.path == "/":
            return self._send(200, (Path(__file__).parent / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/days":  # semua tanggal beserta status: tidak ada / sebagian / selesai
            out = []
            with LOCK:
                for d in DATES:
                    n = sum(1 for r in DAYS[d] if r["row_id"] in LABELS)
                    out.append([d, len(DAYS[d]), n])
            return self._send(200, out)
        if u.path == "/api/day":
            d = (q.get("date") or [""])[0]
            if d not in DAYS:
                return self._send(404, {"error": "tanggal tidak ada"})
            with LOCK:
                return self._send(200, day_payload(d))
        if u.path == "/api/extract":
            try:
                rid = int((q.get("id") or ["-1"])[0])
                assert 0 <= rid < len(ROWS)
            except Exception:
                return self._send(400, {"error": "id tidak valid"})
            return self._send(200, get_extract(rid).result())
        if u.path == "/api/translate":
            try:
                rid = int((q.get("id") or ["-1"])[0])
                assert 0 <= rid < len(ROWS)
            except Exception:
                return self._send(400, {"error": "id tidak valid"})
            return self._send(200, translate_item(rid))
        if u.path == "/api/stats":
            with LOCK:
                st = daily_stats()
            return self._send(200, {"days": len(st), "complete": sum(s[5] for s in st), "labels": len(LABELS),
                                    "mean": round(sum(s[4] for s in st) / len(st), 3) if st else None})
        if u.path in ("/export/news", "/export/daily"):
            p = OUT_NEWS if u.path.endswith("news") else OUT_DAILY
            if not p.exists():
                return self._send(404, {"error": "belum ada label"})
            return self._send(200, p.read_bytes(), "text/csv; charset=utf-8", {"Content-Disposition": f'attachment; filename="{p.name}"'})
        self._send(404, {"error": "tidak ditemukan"})

    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/label", "/api/override"):
            return self._send(404, {"error": "tidak ditemukan"})
        if LAN and not self._cookie_ok():
            return self._send(403, {"error": "akses ditolak"})
        ok_origins = (None, f"http://{self.headers.get('Host')}") if LAN else (None, f"http://{HOST}:{PORT}", f"http://localhost:{PORT}")
        if self.headers.get("Origin") not in ok_origins:
            return self._send(403, {"error": "origin ditolak"})
        if path == "/api/override":
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                rid, url = int(body["id"]), (body.get("url") or "").strip()
                assert 0 <= rid < len(ROWS)
                assert not url or urlparse(url).scheme in ("http", "https")
            except Exception:
                return self._send(400, {"error": "tautan harus diawali http:// atau https://"})
            with LOCK:
                if url:
                    OVERRIDE[rid] = url
                else:
                    OVERRIDE.pop(rid, None)
                CACHE.pop(rid, None)
                TR_CACHE.pop(rid, None)
                save_override()
                save_all()
                return self._send(200, day_payload(ROWS[rid]["date"]))
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            rid, label = int(body["id"]), body["label"]
            assert 0 <= rid < len(ROWS)
            if label is not None:
                label = int(label)
                assert -10 <= label <= 10
        except Exception:
            return self._send(400, {"error": "data tidak valid (label harus bilangan bulat -10 sampai 10)"})
        with LOCK:
            if label is None:
                LABELS.pop(rid, None)
            else:
                LABELS[rid] = {"label": label, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
            save_all()
            self._send(200, day_payload(ROWS[rid]["date"]))


if __name__ == "__main__":
    load_labels()
    load_override()
    save_all()   # tulis ulang CSV agar kolom url_dipakai langsung ada dan terisi
    print(f"{len(ROWS)} berita, {len(DATES)} hari, {len(LABELS)} label tersimpan sebelumnya.")
    if LAN:
        import socket
        TOKEN = load_token()
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as so:
                so.connect(("192.0.2.1", 9))   # tidak mengirim apa pun; hanya mencari alamat Wi-Fi/LAN
                ip = so.getsockname()[0]
        except OSError:
            ip = "ALAMAT-LAPTOP"
        print(f"Mode HP aktif. Buka di HP (Wi-Fi yang sama): http://{ip}:{PORT}/?k={TOKEN}")
        print("Tautan berisi kode akses rahasia; jangan dibagikan. Cukup dibuka sekali per perangkat.")
    print(f"Buka http://{HOST}:{PORT}   (Ctrl+C untuk berhenti)")
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()
