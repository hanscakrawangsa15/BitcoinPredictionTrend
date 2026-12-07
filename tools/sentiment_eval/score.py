#!/usr/bin/env python3
"""Skor ulang judul berlabel manual dengan FinBERT, Haiku 4.5 (prompt v1), atau Sonnet 5.5 (prompt v2).

  --unit headline : tiap judul dinilai sendiri (satuan yang sama dengan label manual)
  --unit day      : judul yang Anda beri label pada hari itu dinilai bersama (konfigurasi produksi notebook)

Kunci API dibaca hanya dari variabel lingkungan ANTHROPIC_API_KEY dan tidak pernah dicetak.
Hasil di out/ bersifat lanjutan: dijalankan ulang hanya mengisi yang belum ada.
"""
import argparse, hashlib, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import common

KINDS = ("pemahaman", "detail", "bullbear")
PROMPTS = json.loads((common.HERE / "prompts.json").read_text(encoding="utf-8"))
FINBERT_ID = "ProsusAI/finbert"


def parse_int(text):
    m = re.search(r"-?\d+", (text or "").replace("−", "-"))
    return None if not m else max(-10, min(10, int(m.group(0))))


def build_prompt(version, kind, titles):
    tpl = PROMPTS[version]["prompts"][kind]
    if version == "v1":
        return tpl.replace("{headlines}", " | ".join(titles[:5]))
    return tpl.replace("{headlines}", "\n".join(f"[{i}] {t}" for i, t in enumerate(titles, 1)))


def prompt_hash(version):
    cfg = {k: v for k, v in PROMPTS[version].items() if k != "prompts"}
    return hashlib.sha1(json.dumps({"p": PROMPTS[version]["prompts"], **cfg}, sort_keys=True).encode()).hexdigest()[:12]


USAGE_COLS = ["key", "prompt", "skor", "in_tok", "out_tok", "percobaan", "galat"]


def read_usage(path):
    """Baca log pemakaian; tahan terhadap berkas lama yang barisnya kadang punya kolom 'galat' dan kadang tidak."""
    return pd.read_csv(path, names=USAGE_COLS, header=None, skiprows=1, dtype={"key": str})


class ScoreCache:
    """CSV kunci -> skor per kolom. Hash prompt/model berubah -> berkas lama diarsipkan, tidak dicampur."""

    def __init__(self, path, meta_path, hash_, cols):
        self.path, self.meta, self.hash, self.cols = Path(path), Path(meta_path), hash_, list(cols)
        self.data, self.usage = {}, []
        if self.path.exists():
            if self.meta.exists() and json.loads(self.meta.read_text()).get("hash") == hash_:
                df = pd.read_csv(self.path, dtype={"key": str})
                self.data = {r["key"]: {c: r.get(c, np.nan) for c in self.cols} for r in df.to_dict("records")}
            else:
                arsip = self.path.with_name(f"{self.path.stem}_arsip_{datetime.now():%Y%m%d_%H%M%S}.csv")
                self.path.rename(arsip)
                print(f"PERINGATAN: hash berbeda; cache lama diarsipkan ke {arsip.name}", file=sys.stderr)

    def get(self, key):
        return self.data.get(key)

    def missing(self, key, col):
        v = self.data.get(key, {}).get(col, np.nan)
        return v is None or (isinstance(v, float) and np.isnan(v))

    def put(self, key, values):
        row = self.data.setdefault(key, {c: np.nan for c in self.cols})
        row.update({k: (np.nan if v is None else v) for k, v in values.items()})

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame([{"key": k, **v} for k, v in self.data.items()])
        tmp = self.path.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, self.path)
        self.meta.write_text(json.dumps({"hash": self.hash, "diperbarui": str(datetime.now())}))
        if self.usage:
            u = self.path.with_name(self.path.stem + ".usage.csv")
            pd.DataFrame(self.usage).reindex(columns=USAGE_COLS).to_csv(u, mode="a", header=not u.exists(), index=False)
            self.usage.clear()


def run_llm(items, version, cache, call, workers=4, save_every=100):
    """items: kunci -> daftar judul. call(prompt) -> (skor | None, info). Aman dihentikan dan dilanjutkan."""
    work = [(k, kind) for k in items for kind in KINDS if cache.missing(k, kind)]
    print(f"{len(work)} panggilan perlu dijalankan ({len(items)} item x {len(KINDS)} prompt)", file=sys.stderr)
    if not work:
        return
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(call, build_prompt(version, kind, items[k])): (k, kind) for k, kind in work}
        try:
            for f in as_completed(futs):
                k, kind = futs[f]
                skor, info = f.result()
                cache.put(k, {kind: skor})
                cache.usage.append({"key": k, "prompt": kind, "skor": skor, **info})
                done += 1
                if done % save_every == 0:
                    cache.save(); print(f"  {done}/{len(work)}", file=sys.stderr)
        finally:
            cache.save()


def make_call(version):
    """Pemanggil API sungguhan. Kunci hanya dari lingkungan; tidak dicetak."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY belum diatur di shell ini (export ANTHROPIC_API_KEY=...).")
    from anthropic import Anthropic
    cfg = PROMPTS[version]
    client = Anthropic(max_retries=5, timeout=180.0)

    def call(prompt):
        info = {"in_tok": 0, "out_tok": 0, "percobaan": 0}
        maks = cfg.get("max_tokens", 2048)
        for percobaan in range(1, 7):
            info["percobaan"] = percobaan
            try:
                kw = dict(model=cfg["model"], max_tokens=maks, messages=[{"role": "user", "content": prompt}])
                if "effort" in cfg:
                    kw["extra_body"] = {"output_config": {"effort": cfg["effort"]}}
                r = client.messages.create(**kw)
            except Exception as e:  # noqa: BLE001
                info["galat"] = type(e).__name__
                time.sleep(min(2 ** percobaan, 30)); continue
            info["in_tok"] += int(r.usage.input_tokens); info["out_tok"] += int(r.usage.output_tokens)
            skor = parse_int("".join(b.text for b in r.content if getattr(b, "type", "") == "text"))
            if skor is not None:
                return skor, info
            if r.stop_reason == "max_tokens" and "effort" in cfg:
                maks = min(maks * 2, 8192)      # berpikir menghabiskan jatah sebelum jawaban muncul
        return None, info
    return call


def score_finbert(titles, batch=64):
    """(P(positif) - P(negatif)) x 10 per judul, identik dengan notebook (sel 11.2). Butuh torch dan transformers."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        sys.exit("FinBERT butuh torch dan transformers (belum terpasang). Lihat README.md bagian FinBERT.")
    tok = AutoTokenizer.from_pretrained(FINBERT_ID)
    mdl = AutoModelForSequenceClassification.from_pretrained(FINBERT_ID).eval()
    idx = {str(v).lower(): int(k) for k, v in mdl.config.id2label.items()}
    assert {"positive", "negative", "neutral"} <= set(idx), mdl.config.id2label
    out = []
    with torch.no_grad():
        for i in range(0, len(titles), batch):
            enc = tok(titles[i:i + batch], padding=True, truncation=True, max_length=128, return_tensors="pt")
            p = torch.softmax(mdl(**enc).logits, dim=-1)
            out += ((p[:, idx["positive"]] - p[:, idx["negative"]]) * 10).tolist()
    return out


def select_items(unit, gold, limit_days, seed=0):
    days = common.day_groups(gold)
    keys = sorted(days)
    if limit_days:
        rng = np.random.RandomState(seed)
        keys = sorted(rng.choice(keys, size=min(limit_days, len(keys)), replace=False))
    if unit == "day":
        return {d: [t for _, t in days[d]] for d in keys}
    return {str(rid): [t] for d in keys for rid, t in days[d]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scorer", required=True, choices=["finbert", "haiku_v1", "sonnet_v2"])
    ap.add_argument("--unit", default="headline", choices=["headline", "day"])
    ap.add_argument("--limit-days", type=int, default=0, help="pilot: hanya N hari acak (seed tetap), sama untuk semua pemberi skor")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true", help="hitung jumlah panggilan dan perkiraan token, tanpa memanggil apa pun")
    a = ap.parse_args(argv)
    if a.scorer == "finbert" and a.unit == "day":
        sys.exit("FinBERT dinilai per judul; rata-rata harinya dihitung oleh analyze.py.")
    gold = common.load_gold()
    items = select_items(a.unit, gold, a.limit_days)
    name = f"scores_{a.scorer}_{a.unit}"
    path, meta = common.OUT / f"{name}.csv", common.OUT / f"{name}.meta.json"

    if a.scorer == "finbert":
        cache = ScoreCache(path, meta, FINBERT_ID, ["finbert"])
        todo = [k for k in items if cache.missing(k, "finbert")]
        if a.dry_run:
            return print(f"FinBERT: {len(todo)} judul perlu dinilai (lokal, tanpa biaya API).")
        if todo:
            for k, s in zip(todo, score_finbert([items[k][0] for k in todo])):
                cache.put(k, {"finbert": s})
            cache.save()
        return print(f"FinBERT selesai: {len(items)} judul -> {path}")

    version = "v1" if a.scorer == "haiku_v1" else "v2"
    cache = ScoreCache(path, meta, prompt_hash(version), list(KINDS))
    if a.dry_run:
        n = sum(cache.missing(k, kind) for k in items for kind in KINDS)
        chars = sum(len(build_prompt(version, kind, items[k])) for k in items for kind in KINDS if cache.missing(k, kind))
        print(f"{a.scorer}/{a.unit}: {n} panggilan, perkiraan masukan sekitar {chars // 4:,} token (karakter/4), model {PROMPTS[version]['model']}.")
        print("Contoh prompt:\n" + build_prompt(version, "bullbear", next(iter(items.values()))))
        return
    run_llm(items, version, cache, make_call(version), workers=a.workers)
    u = cache.path.with_name(cache.path.stem + ".usage.csv")
    if u.exists():
        d = read_usage(u)
        print(f"Total token tercatat: masukan {int(d.in_tok.sum()):,}, keluaran {int(d.out_tok.sum()):,} (cek harga resmi sebelum menghitung biaya).")
        print(f"Panggilan yang sempat galat lalu berhasil diulang: {int(d.galat.notna().sum())} dari {len(d)}; tanpa skor: {int(d.skor.isna().sum())}.")
    print(f"Selesai -> {path}")


if __name__ == "__main__":
    main()
