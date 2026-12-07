#!/usr/bin/env python3
"""Analisis kesepakatan antara label manual (gold) dan skor otomatis. Jalankan setelah score.py.

Metrik (ditetapkan sebelum melihat hasil):
  spearman  korelasi peringkat; tidak terpengaruh bias skala
  qwk       weighted kappa kuadratik pada skala -10..10 (skor dibulatkan)
  kappa3    kappa 3 kelas (negatif / netral / positif), netral = |skor| < 1
  mae       rata-rata |skor - gold|;  bias = rata-rata (skor - gold);  mae_tanpa_bias = MAE setelah bias dibuang
Selang kepercayaan 95%: bootstrap per hari (judul sehari dianggap satu kelompok, bukan sampel bebas).
"""
import argparse, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import common

LABELS = list(range(-10, 11))


def to3(s):
    s = pd.Series(s).astype(float)
    return pd.Series(np.where(s >= 1, 1, np.where(s <= -1, -1, 0)), index=s.index)


def _rint(s):
    return np.clip(np.rint(pd.Series(s).astype(float)), -10, 10).astype(int)


def metrics(g, p):
    d = pd.DataFrame({"g": pd.Series(g).astype(float).values, "p": pd.Series(p).astype(float).values}).dropna()
    if len(d) < 3:
        return dict(n=len(d), spearman=np.nan, qwk=np.nan, kappa3=np.nan, mae=np.nan, bias=np.nan, mae_tanpa_bias=np.nan)
    diff = d.p - d.g
    return dict(n=len(d), spearman=float(d.g.rank().corr(d.p.rank())),
                qwk=float(cohen_kappa_score(_rint(d.g), _rint(d.p), weights="quadratic", labels=LABELS)),
                kappa3=float(cohen_kappa_score(to3(d.g), to3(d.p))),
                mae=float(diff.abs().mean()), bias=float(diff.mean()), mae_tanpa_bias=float((diff - diff.mean()).abs().mean()))


def cluster_ci(g, p, clusters, metric, n_boot=1000, seed=0):
    d = pd.DataFrame({"g": np.asarray(g, float), "p": np.asarray(p, float), "c": np.asarray(clusters)}).dropna()
    groups = [x[["g", "p"]].values for _, x in d.groupby("c")]
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.randint(0, len(groups), size=len(groups))
        a = np.vstack([groups[i] for i in pick])
        vals.append(metrics(a[:, 0], a[:, 1])[metric])
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def _load(name, out):
    f = out / f"scores_{name}.csv"
    return pd.read_csv(f, dtype={"key": str}) if f.exists() else None


def build_predictions(gold, out, notebook_cache=None):
    """Return {(scorer, unit): DataFrame}. Tiap frame: key + kolom prompt + 'rata2'. Rata-rata harian dari skor per judul ikut dibentuk."""
    res = {}
    for scorer, kinds in (("finbert", ["finbert"]), ("haiku_v1", list(("pemahaman", "detail", "bullbear"))), ("sonnet_v2", list(("pemahaman", "detail", "bullbear")))):
        for unit in ("headline", "day"):
            df = _load(f"{scorer}_{unit}", out)
            if df is None:
                continue
            df = df.copy(); df["rata2"] = df[kinds].mean(axis=1) if len(kinds) > 1 else df[kinds[0]]
            res[(scorer, unit)] = df
    nb = Path(notebook_cache) if notebook_cache else common.NOTEBOOK_CACHE
    if nb.exists():
        df = pd.read_csv(nb, dtype={"date": str}).rename(columns={"date": "key", **{f"news_sentiment_{k}": k for k in ("pemahaman", "detail", "bullbear")}})
        df = df[["key", "pemahaman", "detail", "bullbear"]]; df["rata2"] = df[["pemahaman", "detail", "bullbear"]].mean(axis=1)
        res[("notebook", "day")] = df
    return res


def evaluate(gold, preds, n_boot=1000):
    """Tabel metrik per (pemberi skor, satuan, prompt) di tingkat judul dan tingkat hari."""
    g_head = gold.assign(key=gold.row_id.astype(str)).set_index("key")
    g_day = gold.groupby("date").manual_label.mean().rename("g")
    rows = []
    for (scorer, unit), df in preds.items():
        cols = [c for c in df.columns if c != "key" and not (scorer == "finbert" and c == "rata2")]   # satu kolom saja: rata2 identik dengan finbert
        for col in cols:
            if unit == "headline":
                m = df.set_index("key")[col].reindex(g_head.index)
                levels = [("judul", g_head.manual_label, m, g_head.date)]
                day_pred = m.groupby(g_head.date).mean()                 # rata-rata harian dari skor per judul
                levels.append(("hari", g_day, day_pred.reindex(g_day.index), pd.Series(g_day.index, index=g_day.index)))
            else:
                m = df.set_index("key")[col].reindex(g_day.index)
                levels = [("hari", g_day, m, pd.Series(g_day.index, index=g_day.index))]
            for level, gg, pp, cl in levels:
                ok = pp.notna()
                if ok.sum() < 3:
                    continue
                r = dict(pemberi_skor=scorer, satuan=unit, prompt=col, tingkat=level, **metrics(gg[ok], pp[ok]))
                for met in ("spearman", "qwk"):
                    r[f"{met}_lo"], r[f"{met}_hi"] = cluster_ci(gg[ok].values, pp[ok].values, cl[ok].values, met, n_boot=n_boot)
                rows.append(r)
    return pd.DataFrame(rows)


def evaluate_by_period(gold, preds, n_boot=1000):
    """evaluate() dihitung terpisah untuk tiap periode. Periode tanpa skor sama sekali tidak muncul (bukan baris NaN)."""
    parts = []
    for per in ("pengembangan", "uji"):
        t = evaluate(gold[gold.periode == per], preds, n_boot)
        if not t.empty:
            parts.append(t.assign(periode=per))
    if not parts:
        return pd.DataFrame()
    t = pd.concat(parts, ignore_index=True)
    return t[["periode"] + [c for c in t.columns if c != "periode"]]


def label_stats(gold):
    """Statistik label manual per periode dan per dasar penilaian (judul / judul+isi); tidak butuh skor otomatis."""
    g = gold.assign(dasar=gold["dasar"] if "dasar" in gold else "tidak_dicatat")
    rows = []
    for (per, das), x in g.groupby(["periode", "dasar"]):
        rows.append(dict(periode=per, dasar=das, judul=len(x), hari=x.date.nunique(), rata2=x.manual_label.mean(), sd=x.manual_label.std(),
                         pct_negatif=(x.manual_label < 0).mean(), pct_nol=(x.manual_label == 0).mean(), pct_positif=(x.manual_label > 0).mean()))
    return pd.DataFrame(rows)


def breakdowns(gold, preds):
    """Spearman dan bias skor rata-rata (satuan judul) per kelompok sumber dan per tahun."""
    g = gold.assign(key=gold.row_id.astype(str)).set_index("key"); g["tahun"] = g.date.str[:4]
    rows = []
    for (scorer, unit), df in preds.items():
        if unit != "headline":
            continue
        p = df.set_index("key")["rata2"].reindex(g.index)
        for dim in [d for d in ("group", "tahun", "source", "periode", "dasar") if d in g]:
            for val, idx in g.groupby(dim).groups.items():
                if len(idx) < 30:
                    continue
                m = metrics(g.loc[idx, "manual_label"], p.loc[idx])
                rows.append(dict(pemberi_skor=scorer, dimensi=dim, nilai=val, n=m["n"], spearman=m["spearman"], bias=m["bias"], qwk=m["qwk"]))
    return pd.DataFrame(rows)


def between_scorers(preds, level="judul", gold=None):
    cols = {}
    for (scorer, unit), df in preds.items():
        if unit == "headline":
            cols[scorer] = df.set_index("key")["rata2"]
    return pd.DataFrame(cols).corr(method="spearman") if len(cols) > 1 else None


def _fmt(x, d=2):
    return "–" if pd.isna(x) else f"{x:.{d}f}".replace(".", ",")


def write_report(gold, table, bd, bs, out, by_period=None, stats=None):
    L = ["# Laporan kesepakatan: label manual vs pemberi skor otomatis", "",
         f"Gold: {len(gold)} judul berlabel pada {gold.date.nunique()} hari ({gold.date.min()} sampai {gold.date.max()}). "
         f"Rata-rata label {_fmt(gold.manual_label.mean())}, SD {_fmt(gold.manual_label.std())}; {(gold.manual_label < 0).mean():.0%} negatif, "
         f"{(gold.manual_label == 0).mean():.0%} nol, {(gold.manual_label > 0).mean():.0%} positif. {(gold.group == 'judul_saja').mean():.0%} judul tanpa URL (dinilai dari judul saja).", "",
         "Selang 95% adalah bootstrap per hari. Satu penilai (Anda), sehingga batas atas kesepakatan yang mungkin dicapai belum diketahui "
         "(butuh label ulang buta untuk kappa intra-penilai).", ""]
    for level in ("judul", "hari"):
        t = table[(table.tingkat == level) & (table.prompt.isin(["rata2", "finbert"]))]
        if t.empty:
            continue
        L += [f"## Ringkasan tingkat {level}", "", "| Pemberi skor | Satuan | n | Spearman [95%] | QWK [95%] | kappa 3 kelas | MAE | bias | MAE tanpa bias |", "|---|---|---|---|---|---|---|---|---|"]
        for r in t.itertuples():
            L.append(f"| {r.pemberi_skor} | {r.satuan} | {r.n} | {_fmt(r.spearman)} [{_fmt(r.spearman_lo)}; {_fmt(r.spearman_hi)}] | {_fmt(r.qwk)} [{_fmt(r.qwk_lo)}; {_fmt(r.qwk_hi)}] | "
                     f"{_fmt(r.kappa3)} | {_fmt(r.mae)} | {_fmt(r.bias)} | {_fmt(r.mae_tanpa_bias)} |")
        L.append("")
    if stats is not None and not stats.empty:
        L += ["## Label manual per periode dan dasar penilaian", "",
              f"Pemisah: pengembangan < {common.SPLIT_DATE} <= uji. Prompt dikunci dari pengembangan; uji dilihat sekali.", "",
              "| Periode | Dasar | Judul | Hari | Rata-rata | SD | % negatif | % nol | % positif |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r.periode} | {r.dasar} | {r.judul} | {r.hari} | {_fmt(r.rata2)} | {_fmt(r.sd)} | {r.pct_negatif:.0%} | {r.pct_nol:.0%} | {r.pct_positif:.0%} |" for r in stats.itertuples()]
        L.append("")
    if by_period is not None and not by_period.empty:
        L += ["## Kesepakatan per periode (rata-rata prompt, tingkat hari)", "",
              "n adalah jumlah hari yang punya skor otomatis; hari tanpa skor tidak dihitung.", "",
              "| Periode | Pemberi skor | n hari | Spearman [95%] | QWK [95%] | kappa 3 kelas | MAE | bias |", "|---|---|---|---|---|---|---|---|"]
        t = by_period[(by_period.tingkat == "hari") & by_period.prompt.isin(["rata2", "finbert"])]
        L += [f"| {r.periode} | {r.pemberi_skor} | {r.n} | {_fmt(r.spearman)} [{_fmt(r.spearman_lo)}; {_fmt(r.spearman_hi)}] | {_fmt(r.qwk)} [{_fmt(r.qwk_lo)}; {_fmt(r.qwk_hi)}] | {_fmt(r.kappa3)} | {_fmt(r.mae)} | {_fmt(r.bias)} |" for r in t.itertuples()]
        L.append("")
    sub = table[(table.tingkat == "hari") & ~table.prompt.isin(["rata2", "finbert"])]
    if not sub.empty:
        L += ["## Per prompt (tingkat hari)", "", "| Pemberi skor | Satuan | Prompt | Spearman | QWK | bias |", "|---|---|---|---|---|---|"]
        L += [f"| {r.pemberi_skor} | {r.satuan} | {r.prompt} | {_fmt(r.spearman)} | {_fmt(r.qwk)} | {_fmt(r.bias)} |" for r in sub.itertuples()]
        L.append("")
    if bs is not None:
        L += ["## Kesepakatan antar pemberi skor (Spearman, tingkat judul)", "", bs.round(2).to_markdown() if hasattr(bs, "to_markdown") else bs.round(2).to_string(), ""]
    if not bd.empty:
        L += ["## Rincian (tingkat judul, skor rata-rata)", "", "| Pemberi skor | Dimensi | Nilai | n | Spearman | bias |", "|---|---|---|---|---|---|"]
        L += [f"| {r.pemberi_skor} | {r.dimensi} | {r.nilai} | {r.n} | {_fmt(r.spearman)} | {_fmt(r.bias)} |" for r in bd.itertuples()]
        L.append("")
    (out / "laporan_kesepakatan.md").write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(common.OUT)); ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv); out = Path(a.out)
    gold = common.load_gold(); preds = build_predictions(gold, out)
    if not preds:
        sys.exit(f"Belum ada berkas scores_*.csv di {out}. Jalankan score.py dulu.")
    table = evaluate(gold, preds, a.n_boot); bd = breakdowns(gold, preds); bs = between_scorers(preds)
    by_period = evaluate_by_period(gold, preds, a.n_boot); stats = label_stats(gold)
    table.to_csv(out / "tabel_kesepakatan.csv", index=False); bd.to_csv(out / "tabel_rincian.csv", index=False)
    by_period.to_csv(out / "tabel_kesepakatan_periode.csv", index=False); stats.to_csv(out / "tabel_label_periode.csv", index=False)
    write_report(gold, table, bd, bs, out, by_period, stats)
    print((out / "laporan_kesepakatan.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
