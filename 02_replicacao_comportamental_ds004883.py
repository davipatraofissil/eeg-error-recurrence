import concurrent.futures
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

keys = []
token = None
while True:
    url = "https://s3.amazonaws.com/openneuro.org/?list-type=2&prefix=ds004883/"
    if token:
        url += "&continuation-token=" + urllib.parse.quote(token, safe="")
    with urllib.request.urlopen(url, timeout=20) as r:
        root = ET.fromstring(r.read())
    for c in root.findall(".//s3:Contents", ns):
        k = c.find("s3:Key", ns).text
        if k.endswith("_events.tsv"):
            keys.append(k)
    trunc = root.find(".//s3:IsTruncated", ns)
    if trunc is not None and trunc.text == "true":
        token = root.find(".//s3:NextContinuationToken", ns).text
    else:
        break

print(f"Total arquivos events.tsv em ds004883: {len(keys)}")


def parse_events(key):
    parts_k = key.split("/")
    sub = parts_k[1]
    fname = parts_k[-1]
    task = fname.split("task-")[1].split("_")[0] if "task-" in fname else "unk"
    url = f"https://s3.amazonaws.com/openneuro.org/{key}"
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            lines = r.read().decode().splitlines()
    except Exception:
        return None
    if len(lines) < 10:
        return None
    header = lines[0].split("\t")
    try:
        i_on = header.index("onset")
        i_tt = header.index("trial_type")
    except ValueError:
        return None

    trials = []  # (onset, rt, is_err, is_inc)
    last_stim = None
    last_inc = 0
    for ln in lines[1:]:
        p = ln.split("\t")
        if len(p) <= max(i_on, i_tt):
            continue
        tt = p[i_tt].strip().lower()
        try:
            on = float(p[i_on])
        except ValueError:
            continue
        if tt in ("con", "inc"):
            last_stim = on
            last_inc = 1 if tt == "inc" else 0
        elif tt in ("cor", "err"):
            rt = (on - last_stim) if last_stim is not None else np.nan
            if not np.isnan(rt) and (rt < 0.05 or rt > 2.0):
                rt = np.nan
            trials.append((on, rt, 1 if tt == "err" else 0, last_inc))
            last_stim = None

    if len(trials) < 30:
        return None

    corr_after_err = rep_err = 0
    rt_pc, rt_pec, rt_per = [], [], []
    for i in range(len(trials) - 1):
        _, _, e0, _ = trials[i]
        _, rt1, e1, _ = trials[i + 1]
        if e0 == 0 and e1 == 0 and not np.isnan(rt1):
            rt_pc.append(rt1)
        elif e0 == 1:
            if e1 == 0:
                corr_after_err += 1
                if not np.isnan(rt1):
                    rt_pec.append(rt1)
            else:
                rep_err += 1
                if not np.isnan(rt1):
                    rt_per.append(rt1)
    return {
        "subject": sub,
        "task": task,
        "key": key,
        "n_trials": len(trials),
        "n_errors": sum(t[2] for t in trials),
        "err_corrected": corr_after_err,
        "err_repeated": rep_err,
        "rt_post_cor_ms": np.mean(rt_pc) * 1000 if rt_pc else np.nan,
        "rt_post_err_cor_ms": np.mean(rt_pec) * 1000 if rt_pec else np.nan,
        "rt_post_err_rep_ms": np.mean(rt_per) * 1000 if rt_per else np.nan,
    }


with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    rows = [r for r in ex.map(parse_events, keys) if r is not None]

df_runs = pd.DataFrame(rows)
df_runs.to_csv(os.path.join(BASE_DIR, "ds004883_runs_comportamental.csv"), index=False)

# Aggregate per subject across runs
sub_df = df_runs.groupby("subject").agg(
    n_runs=("key", "count"),
    n_trials=("n_trials", "sum"),
    n_errors=("n_errors", "sum"),
    err_corrected=("err_corrected", "sum"),
    err_repeated=("err_repeated", "sum"),
    rt_post_cor_ms=("rt_post_cor_ms", "mean"),
    rt_post_err_cor_ms=("rt_post_err_cor_ms", "mean"),
    rt_post_err_rep_ms=("rt_post_err_rep_ms", "mean"),
).reset_index().sort_values("err_repeated", ascending=False)
sub_df.to_csv(os.path.join(BASE_DIR, "ds004883_comportamental_172.csv"), index=False)

valid = sub_df.dropna(subset=["rt_post_err_cor_ms", "rt_post_err_rep_ms"])
t_stat, p_val = stats.ttest_rel(valid["rt_post_err_cor_ms"], valid["rt_post_err_rep_ms"])
t_pes, p_pes = stats.ttest_rel(valid["rt_post_err_cor_ms"], valid["rt_post_cor_ms"])

print(f"\n=== REPLICACAO COMPORTAMENTAL EXTERNA (ds004883: n = {len(sub_df)} humanos, {len(df_runs)} sessoes) ===")
print(f"Total tentativas: {sub_df['n_trials'].sum():,}")
print(f"Erros corrigidos: {sub_df['err_corrected'].sum():,} | Erros repetidos: {sub_df['err_repeated'].sum():,}")
print(f"Humanos com >= 10 erros repetidos E >= 10 corrigidos: {len(sub_df[(sub_df['err_repeated'] >= 10) & (sub_df['err_corrected'] >= 10)])}")
print(f"Tempo de Reacao (n={len(valid)} humanos):")
print(f" - Apos Acerto -> Acerto:           {valid['rt_post_cor_ms'].mean():.1f} ms")
print(f" - Apos Erro -> CORRIGIU (freiou):  {valid['rt_post_err_cor_ms'].mean():.1f} ms (PES vs acerto: p = {p_pes:.3e})")
print(f" - Apos Erro -> REPETIU O ERRO:     {valid['rt_post_err_rep_ms'].mean():.1f} ms (Corrigiu vs Repetiu: t={t_stat:.2f}, p = {p_val:.3e})")
