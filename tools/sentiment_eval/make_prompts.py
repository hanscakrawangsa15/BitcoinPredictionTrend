"""Sekali jalan: ekstrak prompt v1 (sel 33) dan v2 (sel 285) dari notebook ke prompts.json, tanpa mengetik ulang.

    python3 make_prompts.py "../../TA_Bitcoin_EKSPERIMEN_Sentimen_FinBERT_Sonnet55(3).ipynb"
"""
import json, re, sys
from pathlib import Path

nb = json.load(open(sys.argv[1], encoding="utf-8"))
cells = [''.join(c['source']) for c in nb['cells']]

# v1: tiga prompt di dalam f-string fungsi (sel 33); {combined} -> {headlines}
v1_src = next(s for s in cells if 'def get_sentiment_score_pemahaman' in s)
bodies = re.findall(r'prompt = f"""(.*?)"""', v1_src, re.S)
assert len(bodies) == 3, len(bodies)
v1 = {k: b.replace('{combined}', '{headlines}') for k, b in zip(('pemahaman', 'detail', 'bullbear'), bodies)}

# v2: _ATURAN_UMUM dan _TEMPLATES (sel 285), dieksekusi hanya bagian definisinya
v2_src = next(s for s in cells if s.startswith('# ===== 11.3 TIGA PROMPT v2'))
ns = {}
exec(v2_src.split('PROMPT_V2 =')[0], ns)
v2 = {k: v.replace('{ATURAN_UMUM}', ns['_ATURAN_UMUM']) for k, v in ns['_TEMPLATES'].items()}

out = {"sumber": "TA_Bitcoin_EKSPERIMEN_Sentimen_FinBERT_Sonnet55(3).ipynb sel 33 (v1) dan 285 (v2)",
       "v1": {"model": "claude-haiku-4-5", "max_tokens": 5, "prompts": v1},
       "v2": {"model": "claude-sonnet-5-5", "effort": "medium", "prompts": v2}}
Path(__file__).with_name("prompts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print({k: {n: len(t) for n, t in out[k]["prompts"].items()} for k in ("v1", "v2")})
