import concurrent.futures
import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(BASE_DIR, exist_ok=True)

# 1. Read full task-Flanker_events.json for ds007139
with urllib.request.urlopen("https://s3.amazonaws.com/openneuro.org/ds007139/task-Flanker_events.json", timeout=15) as r:
    ev_meta = json.loads(r.read().decode())
print("=== ds007139 Event Codes ===")
print(json.dumps(ev_meta.get("value", {}).get("Levels", {}), indent=2))

# 2. List all *_events.tsv files in ds007139
keys = []
token = None
ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
while True:
    url = "https://s3.amazonaws.com/openneuro.org/?list-type=2&prefix=ds007139/"
    if token:
        url += "&continuation-token=" + urllib.parse.quote(token, safe="")
    with urllib.request.urlopen(url, timeout=20) as r:
        root = ET.fromstring(r.read())
    for c in root.findall(".//s3:Contents", ns):
        k = c.find("s3:Key", ns).text
        if k.endswith("_task-Flanker_events.tsv"):
            keys.append(k)
    trunc = root.find(".//s3:IsTruncated", ns)
    if trunc is not None and trunc.text == "true":
        token = root.find(".//s3:NextContinuationToken", ns).text
    else:
        break

print(f"\nTotal arquivos events.tsv em ds007139: {len(keys)}")

# Exact verified ERP CORE Flanker response mapping from ds007139 JSON:
# Correct: Response Left+Target Left (111,121) or Response Right+Target Right (212,222)
# Error:   Response Left+Target Right (112,122) or Response Right+Target Left (211,221)
stim_codes = {"11", "12", "21", "22"}
cor_codes = {"111", "121", "212", "222"}
err_codes = {"112", "122", "211", "221"}
print("Stim codes:", sorted(stim_codes))
print("Correct codes:", sorted(cor_codes))
print("Error codes:", sorted(err_codes))


def analyze_subject(key):
    sub = key.split("/")[1]
    url = f"https://s3.amazonaws.com/openneuro.org/{key}"
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            lines = r.read().decode().splitlines()
    except Exception:
        return None
    if len(lines) < 5:
        return None
    header = lines[0].split("\t")
    try:
        i_on = header.index("onset")
        i_val = header.index("value")
    except ValueError:
        return None

    trials = []  # list of (stim_onset, resp_onset, rt, is_error)
    last_stim = None
    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) <= max(i_on, i_val):
            continue
        val = parts[i_val].strip()
        try:
            onset = float(parts[i_on])
        except ValueError:
            continue
        if val in stim_codes:
            last_stim = onset
        elif val in cor_codes or val in err_codes:
            rt = (onset - last_stim) if last_stim is not None else np.nan
            if not np.isnan(rt) and (rt < 0.05 or rt > 2.0):
                rt = np.nan
            trials.append((onset, rt, 1 if val in err_codes else 0))
            last_stim = None

    if len(trials) < 50:
        return None

    n_trials = len(trials)
    n_err = sum(t[2] for t in trials)
    corr_after_err = 0
    rep_err = 0
    rt_post_cor = []
    rt_post_err_cor = []
    rt_post_err_rep = []

    for i in range(len(trials) - 1):
        _, rt_curr, err_curr = trials[i]
        _, rt_next, err_next = trials[i + 1]
        if err_curr == 0 and err_next == 0 and not np.isnan(rt_next):
            rt_post_cor.append(rt_next)
        elif err_curr == 1:
            if err_next == 0:
                corr_after_err += 1
                if not np.isnan(rt_next):
                    rt_post_err_cor.append(rt_next)
            else:
                rep_err += 1
                if not np.isnan(rt_next):
                    rt_post_err_rep.append(rt_next)

    return {
        "subject": sub,
        "n_trials": n_trials,
        "n_errors": n_err,
        "err_rate": round(n_err / n_trials, 4),
        "err_corrected": corr_after_err,
        "err_repeated": rep_err,
        "rt_post_cor_ms": round(np.mean(rt_post_cor) * 1000, 1) if rt_post_cor else np.nan,
        "rt_post_err_cor_ms": round(np.mean(rt_post_err_cor) * 1000, 1) if rt_post_err_cor else np.nan,
        "rt_post_err_rep_ms": round(np.mean(rt_post_err_rep) * 1000, 1) if rt_post_err_rep else np.nan,
    }


import urllib.parse
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    res = [r for r in ex.map(analyze_subject, keys) if r is not None]

df = pd.DataFrame(res).sort_values("err_repeated", ascending=False).reset_index(drop=True)
out_csv = os.path.join(BASE_DIR, "ds007139_comportamental_292.csv")
df.to_csv(out_csv, index=False)

from scipy import stats
valid = df.dropna(subset=["rt_post_err_cor_ms", "rt_post_err_rep_ms"])
t_stat, p_val = stats.ttest_rel(valid["rt_post_err_cor_ms"], valid["rt_post_err_rep_ms"])
t_pes, p_pes = stats.ttest_rel(valid["rt_post_err_cor_ms"], valid["rt_post_cor_ms"])

print(f"\n=== AUDITORIA COMPORTAMENTAL REAL (ds007139: n = {len(df)} humanos) ===")
print(f"Total de tentativas analisadas: {df['n_trials'].sum():,}")
print(f"Total de erros corrigidos (Erro -> Acerto): {df['err_corrected'].sum():,}")
print(f"Total de erros repetidos  (Erro -> Erro):   {df['err_repeated'].sum():,}")
print(f"Participantes com >= 10 erros repetidos E >= 10 corrigidos: {len(df[(df['err_repeated'] >= 10) & (df['err_corrected'] >= 10)])}")
print(f"Participantes com >= 6 erros repetidos E >= 10 corrigidos:  {len(df[(df['err_repeated'] >= 6) & (df['err_corrected'] >= 10)])}")
print(f"\nTempo de Reacao (n={len(valid)} humanos com ambos os eventos):")
print(f" - Apos Acerto -> Acerto:           {valid['rt_post_cor_ms'].mean():.1f} ms")
print(f" - Apos Erro -> CORRIGIU (freiou):  {valid['rt_post_err_cor_ms'].mean():.1f} ms (PES vs acerto: p = {p_pes:.3e})")
print(f" - Apos Erro -> REPETIU O ERRO:     {valid['rt_post_err_rep_ms'].mean():.1f} ms (Corrigiu vs Repetiu: t={t_stat:.2f}, p = {p_val:.3e})")
print(f"\nSalvo em: {out_csv}")
