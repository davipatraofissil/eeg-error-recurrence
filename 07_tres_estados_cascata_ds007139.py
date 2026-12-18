import concurrent.futures
import os
import subprocess
import tempfile
import time
import warnings
import mne
import numpy as np
import pandas as pd
from scipy import fft as sp_fft, signal, stats

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MAIN_CSV = os.path.join(BASE_DIR, "ds007139_tfr_plv_continuo.csv")
OUT_CSV = os.path.join(BASE_DIR, "ds007139_tres_estados_cascata.csv")

STIM_CODES = {"11", "12", "21", "22"}
COR_CODES = {"111", "121", "212", "222"}
ERR_CODES = {"112", "122", "211", "221"}

subs = pd.read_csv(MAIN_CSV)["subject"].tolist()
print(f"Analise dos 3 Estados do Erro (Isolado vs Onset vs Cascata) em n = {len(subs)} humanos (ds007139)")


def curl_dl(url, dst, timeout_s=60):
    for _ in range(2):
        r = subprocess.run(["curl", "-fsSL", "--max-time", str(timeout_s), url, "-o", dst],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 100:
            return True
        time.sleep(1.0)
    return False


def cont_pow(data_2d, sfreq, fmin, fmax):
    sos = signal.butter(4, [fmin, fmax], btype="bandpass", fs=sfreq, output="sos")
    filt = signal.sosfiltfilt(sos, data_2d, axis=-1)
    n_t = filt.shape[-1]
    an = signal.hilbert(filt, N=sp_fft.next_fast_len(n_t), axis=-1)[..., :n_t]
    return np.abs(an) ** 2


def proc(sub):
    with tempfile.TemporaryDirectory() as tmpd:
        ev_p = os.path.join(tmpd, f"{sub}_ev.tsv")
        set_p = os.path.join(tmpd, f"{sub}.set")
        base = f"https://s3.amazonaws.com/openneuro.org/ds007139/{sub}/eeg/{sub}_task-Flanker_"
        if not curl_dl(base + "events.tsv", ev_p, 20) or not curl_dl(base + "eeg.set", set_p, 60):
            return None
        try:
            ev_df = pd.read_csv(ev_p, sep="\t")
            raw = mne.io.read_raw_eeglab(set_p, preload=True, verbose="ERROR")
        except Exception:
            return None

        sfreq = float(raw.info["sfreq"])
        chs = raw.ch_names
        if "TP9" in chs and "TP10" in chs:
            raw.set_eeg_reference(["TP9", "TP10"], verbose="ERROR")
        else:
            raw.set_eeg_reference("average", verbose="ERROR")

        picks = [c for c in ["Fz", "Cz", "CPz", "Pz", "FP1", "FP2"] if c in chs]
        if not all(c in picks for c in ["Fz", "Cz", "CPz", "Pz"]):
            return None
        raw.pick(picks)
        raw.filter(0.1, 30.0, verbose="ERROR")
        p_names = raw.ch_names
        data_c = raw.get_data() * 1e6
        th_c = cont_pow(data_c, sfreq, 4.0, 8.0)
        al_c = cont_pow(data_c, sfreq, 8.0, 12.0)

        trials = []
        last_stim = None
        for _, r in ev_df.iterrows():
            v = str(r["value"]).strip()
            try:
                on = float(r["onset"])
                samp = int(round(on * sfreq))
            except Exception:
                continue
            if v in STIM_CODES:
                last_stim = on
            elif v in COR_CODES or v in ERR_CODES:
                rt = (on - last_stim) if last_stim is not None else np.nan
                if not np.isnan(rt) and (rt < 0.05 or rt > 2.0):
                    rt = np.nan
                trials.append((samp, rt, 1 if v in ERR_CODES else 0))
                last_stim = None

        pre_s, post_s = int(round(0.4 * sfreq)), int(round(0.6 * sfreq))
        n_tot = raw.n_times
        i_fz, i_cz, i_cpz, i_pz = p_names.index("Fz"), p_names.index("Cz"), p_names.index("CPz"), p_names.index("Pz")

        # 4 states:
        # 0 = Cor (Cor->Cor->Cor)
        # 1 = Isolated Corrected Error (Cor -> Err -> Cor)
        # 2 = Onset of Repeated Error  (Cor -> Err -> Err)  [First slip leading to repeat!]
        # 3 = Sustained Cascade Error  (Err -> Err -> Err)  [Already inside an error streak!]
        ep_raw_l, ep_th_l, ep_al_l, states, rts1 = [], [], [], [], []
        for i in range(1, len(trials) - 1):
            _, _, e_prev = trials[i - 1]
            s0, rt0, e_curr = trials[i]
            _, rt1, e_next = trials[i + 1]
            if s0 - pre_s < 0 or s0 + post_s >= n_tot:
                continue
            if e_prev == 0 and e_curr == 0 and e_next == 0:
                st = 0
            elif e_prev == 0 and e_curr == 1 and e_next == 0:
                st = 1
            elif e_prev == 0 and e_curr == 1 and e_next == 1:
                st = 2
            elif e_prev == 1 and e_curr == 1 and e_next == 1:
                st = 3
            else:
                continue
            seg = data_c[:, s0 - pre_s : s0 + post_s]
            if np.any(np.ptp(seg, axis=-1) > 150.0):
                continue
            ep_raw_l.append(seg)
            ep_th_l.append(th_c[:, s0 - pre_s : s0 + post_s])
            ep_al_l.append(al_c[:, s0 - pre_s : s0 + post_s])
            states.append(st)
            rts1.append(rt1)

        if len(ep_raw_l) < 30:
            return None
        ep_raw = np.stack(ep_raw_l, axis=0)
        ep_th = np.stack(ep_th_l, axis=0)
        ep_al = np.stack(ep_al_l, axis=0)
        st_arr = np.array(states)
        rt1_arr = np.array(rts1, dtype=float)

        times = np.arange(-pre_s, post_s) / sfreq
        bm = (times >= -0.400) & (times <= -0.200)
        ern_m = (times >= 0.000) & (times <= 0.100)
        pe_m = (times >= 0.200) & (times <= 0.400)
        th_m = (times >= 0.000) & (times <= 0.400)
        al_m = (times >= -0.400) & (times <= 0.000)

        ep_erp = ep_raw - ep_raw[:, :, bm].mean(axis=-1, keepdims=True)
        th_base = np.mean(ep_th[:, :, bm], axis=(0, 2)) + 1e-12
        al_base = np.mean(ep_al[:, :, bm], axis=(0, 2)) + 1e-12

        def get_m(code):
            m = st_arr == code
            n = int(np.sum(m))
            if n < 4:
                return n, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
            ern_fz = float(ep_erp[m, i_fz, :][:, ern_m].mean())
            pe_cpz = float(ep_erp[m, i_cpz, :][:, pe_m].mean())
            th_cz = float(10.0 * np.log10((float(ep_th[m, i_cz, :][:, th_m].mean()) + 1e-12) / th_base[i_cz]))
            th_fz = float(10.0 * np.log10((float(ep_th[m, i_fz, :][:, th_m].mean()) + 1e-12) / th_base[i_fz]))
            al_pz = float(10.0 * np.log10((float(ep_al[m, i_pz, :][:, al_m].mean()) + 1e-12) / al_base[i_pz]))
            rt1 = float(np.nanmean(rt1_arr[m]) * 1000.0)
            return n, ern_fz, pe_cpz, th_cz, th_fz, al_pz, rt1

        n1, e1, p1, tc1, tf1, a1, r1 = get_m(1)
        n2, e2, p2, tc2, tf2, a2, r2 = get_m(2)
        n3, e3, p3, tc3, tf3, a3, r3 = get_m(3)
        return {
            "subject": sub,
            "n_s1": n1, "n_s2": n2, "n_s3": n3,
            "ern_fz_s1": e1, "ern_fz_s2": e2, "ern_fz_s3": e3,
            "pe_cpz_s1": p1, "pe_cpz_s2": p2, "pe_cpz_s3": p3,
            "th_cz_s1": tc1, "th_cz_s2": tc2, "th_cz_s3": tc3,
            "th_fz_s1": tf1, "th_fz_s2": tf2, "th_fz_s3": tf3,
            "al_pz_s1": a1, "al_pz_s2": a2, "al_pz_s3": a3,
            "rt1_s1": r1, "rt1_s2": r2, "rt1_s3": r3,
        }


rows = []
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(proc, s) for s in subs]
    done = 0
    for f in concurrent.futures.as_completed(futs):
        done += 1
        try:
            r = f.result()
            if r is not None:
                rows.append(r)
        except Exception:
            pass
        if done % 15 == 0 or done == len(subs):
            print(f"3-Estados ds007139: {done}/{len(subs)} | validos={len(rows)} | {time.time()-t0:.0f}s", flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)

print("\n=== GRADIENTE DOS 3 ESTADOS (S1: Cor->Err->Cor | S2: Cor->Err->Err Onset | S3: Err->Err->Err Cascata) ===")
for name, pfx in [
    ("ERN Fz (0-100ms, uV)", "ern_fz"),
    ("Pe CPz (200-400ms, uV)", "pe_cpz"),
    ("FM-Theta Cz (4-8Hz, dB)", "th_cz"),
    ("FM-Theta Fz (4-8Hz, dB)", "th_fz"),
    ("Pre-Alpha Pz (-400..0ms)", "al_pz"),
    ("RT1 Prox tentativa (ms)", "rt1"),
]:
    c1, c2, c3 = f"{pfx}_s1", f"{pfx}_s2", f"{pfx}_s3"
    s12 = df.dropna(subset=[c1, c2])
    s13 = df.dropna(subset=[c1, c3])
    s23 = df.dropna(subset=[c2, c3])
    t12, p12 = stats.ttest_rel(s12[c1], s12[c2]) if len(s12) >= 5 else (np.nan, np.nan)
    d12 = (s12[c1] - s12[c2]).mean() / ((s12[c1] - s12[c2]).std(ddof=1) + 1e-12) if len(s12) >= 5 else np.nan
    t13, p13 = stats.ttest_rel(s13[c1], s13[c3]) if len(s13) >= 5 else (np.nan, np.nan)
    d13 = (s13[c1] - s13[c3]).mean() / ((s13[c1] - s13[c3]).std(ddof=1) + 1e-12) if len(s13) >= 5 else np.nan
    t23, p23 = stats.ttest_rel(s23[c2], s23[c3]) if len(s23) >= 5 else (np.nan, np.nan)
    print(f"\n[{name}]")
    print(f"  S1 vs S2 (Isolado vs ONSET, n={len(s12)}): S1={s12[c1].mean():+6.2f} | S2={s12[c2].mean():+6.2f} | d={d12:+5.2f} | t={t12:+5.2f} | p={p12:.3e}")
    print(f"  S1 vs S3 (Isolado vs CASCATA, n={len(s13)}): S1={s13[c1].mean():+6.2f} | S3={s13[c3].mean():+6.2f} | d={d13:+5.2f} | t={t13:+5.2f} | p={p13:.3e}")
    print(f"  S2 vs S3 (ONSET vs CASCATA, n={len(s23)}): S2={s23[c2].mean():+6.2f} | S3={s23[c3].mean():+6.2f} | t={t23:+5.2f} | p={p23:.3e}")
