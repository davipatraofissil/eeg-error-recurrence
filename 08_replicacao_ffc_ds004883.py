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
FFC_CSV = os.path.join(BASE_DIR, "ds004883_ffc_targets.csv")
OUT_CSV = os.path.join(BASE_DIR, "ds004883_ffc_eeg_replicacao.csv")

ffc_df = pd.read_csv(FFC_CSV).head(25).copy()
print(f"Teste de Ritmo Cadenciado ds004883 task-ffc (ITI=1.63s): {len(ffc_df)} humanos independentes")


def curl_dl(url, dst, timeout_s=120):
    for _ in range(2):
        r = subprocess.run(["curl", "-fsSL", "--max-time", str(timeout_s), url, "-o", dst],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 100:
            return True
        time.sleep(1.5)
    return False


def cont_pow(data_2d, sfreq, fmin, fmax):
    sos = signal.butter(4, [fmin, fmax], btype="bandpass", fs=sfreq, output="sos")
    filt = signal.sosfiltfilt(sos, data_2d, axis=-1)
    n_t = filt.shape[-1]
    an = signal.hilbert(filt, N=sp_fft.next_fast_len(n_t), axis=-1)[..., :n_t]
    return np.abs(an) ** 2


def proc_run(row):
    sub = row["subject"]
    ev_key = row["key"]
    set_key = ev_key.replace("_events.tsv", "_eeg.set")
    fdt_key = ev_key.replace("_events.tsv", "_eeg.fdt")
    base = "https://s3.amazonaws.com/openneuro.org/"

    with tempfile.TemporaryDirectory() as tmpd:
        ev_p = os.path.join(tmpd, os.path.basename(ev_key))
        set_p = os.path.join(tmpd, os.path.basename(set_key))
        fdt_p = os.path.join(tmpd, os.path.basename(fdt_key))
        if not curl_dl(base + ev_key, ev_p, 20) or not curl_dl(base + set_key, set_p, 35) or not curl_dl(base + fdt_key, fdt_p, 130):
            return None
        try:
            ev_df = pd.read_csv(ev_p, sep="\t")
            raw = mne.io.read_raw_eeglab(set_p, preload=True, verbose="ERROR")
        except Exception:
            return None

        sfreq = float(raw.info["sfreq"])
        chs = raw.ch_names
        if not all(c in chs for c in ["E11", "E6", "E129", "E55", "E62"]):
            return None
        if "E57" in chs and "E100" in chs:
            raw.set_eeg_reference(["E57", "E100"], verbose="ERROR")
        else:
            raw.set_eeg_reference("average", verbose="ERROR")

        raw.pick(["E11", "E6", "E129", "E55", "E62"])
        raw.filter(0.1, 30.0, verbose="ERROR")
        if abs(sfreq - 500.0) > 1.0:
            raw.resample(500.0, verbose="ERROR")
            sfreq = 500.0

        p_names = raw.ch_names
        data_c = raw.get_data() * 1e6
        th_c = cont_pow(data_c, sfreq, 4.0, 8.0)

        trials = []
        last_stim = None
        for _, r in ev_df.iterrows():
            tt = str(r["trial_type"]).strip().lower()
            try:
                on = float(r["onset"])
                samp = int(round(on * sfreq))
            except Exception:
                continue
            if tt in ("con", "inc"):
                last_stim = on
            elif tt in ("cor", "err"):
                rt = (on - last_stim) if last_stim is not None else np.nan
                if not np.isnan(rt) and (rt < 0.05 or rt > 2.0):
                    rt = np.nan
                trials.append((samp, rt, 1 if tt == "err" else 0))
                last_stim = None

        pre_s, post_s = int(round(0.4 * sfreq)), int(round(0.6 * sfreq))
        n_tot = raw.n_times
        i_fcz, i_cz, i_cpz, i_pz = p_names.index("E6"), p_names.index("E129"), p_names.index("E55"), p_names.index("E62")

        ep_r, ep_t, codes, st3, rts1 = [], [], [], [], []
        for i in range(1, len(trials) - 1):
            _, _, ep = trials[i - 1]
            s0, rt0, ec = trials[i]
            _, rt1, en = trials[i + 1]
            if s0 - pre_s < 0 or s0 + post_s >= n_tot:
                continue
            if ec == 0 and en == 0:
                c = 1
            elif ec == 1 and en == 0:
                c = 2
            elif ec == 1 and en == 1:
                c = 3
            else:
                continue
            s3 = 1 if (ep == 0 and ec == 1 and en == 0) else (2 if (ep == 0 and ec == 1 and en == 1) else (3 if (ep == 1 and ec == 1 and en == 1) else 0))
            seg = data_c[:, s0 - pre_s : s0 + post_s]
            if np.any(np.ptp(seg, axis=-1) > 150.0):
                continue
            ep_r.append(seg)
            ep_t.append(th_c[:, s0 - pre_s : s0 + post_s])
            codes.append(c)
            st3.append(s3)
            rts1.append(rt1)

        if len(ep_r) < 30:
            return None
        codes = np.array(codes)
        st3 = np.array(st3)
        rts1 = np.array(rts1, dtype=float)
        if np.sum(codes == 2) < 6 or np.sum(codes == 3) < 6:
            return None

        ep_raw = np.stack(ep_r, axis=0)
        ep_th = np.stack(ep_t, axis=0)
        times = np.arange(-pre_s, post_s) / sfreq
        bm = (times >= -0.400) & (times <= -0.200)
        ern_m = (times >= 0.000) & (times <= 0.100)
        pe_m = (times >= 0.200) & (times <= 0.400)
        th_m = (times >= 0.000) & (times <= 0.400)

        ep_erp = ep_raw - ep_raw[:, :, bm].mean(axis=-1, keepdims=True)
        th_base = np.mean(ep_th[:, :, bm], axis=(0, 2)) + 1e-12

        def m_erp(mask, ch, tm):
            return float(ep_erp[mask, ch, :][:, tm].mean()) if np.sum(mask) >= 4 else np.nan

        def m_th(mask, ch):
            return float(10.0 * np.log10((float(ep_th[mask, ch, :][:, th_m].mean()) + 1e-12) / th_base[ch])) if np.sum(mask) >= 4 else np.nan

        mec, mer = (codes == 2), (codes == 3)
        ms1, ms2, ms3 = (st3 == 1), (st3 == 2), (st3 == 3)
        return {
            "subject": sub,
            "n_ec": int(np.sum(mec)), "n_er": int(np.sum(mer)), "n_s3": int(np.sum(ms3)),
            "ern_fcz_ec": m_erp(mec, i_fcz, ern_m), "ern_fcz_er": m_erp(mer, i_fcz, ern_m),
            "pe_cpz_ec": m_erp(mec, i_cpz, pe_m), "pe_cpz_er": m_erp(mer, i_cpz, pe_m),
            "theta_fcz_ec": m_th(mec, i_fcz), "theta_fcz_er": m_th(mer, i_fcz),
            "theta_cz_ec": m_th(mec, i_cz), "theta_cz_er": m_th(mer, i_cz),
            "theta_cz_s1": m_th(ms1, i_cz), "theta_cz_s2": m_th(ms2, i_cz), "theta_cz_s3": m_th(ms3, i_cz),
            "pe_cpz_s1": m_erp(ms1, i_cpz, pe_m), "pe_cpz_s2": m_erp(ms2, i_cpz, pe_m), "pe_cpz_s3": m_erp(ms3, i_cpz, pe_m),
            "rt1_ec": float(np.nanmean(rts1[mec]) * 1000), "rt1_er": float(np.nanmean(rts1[mer]) * 1000),
        }


rows = []
t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    futs = [ex.submit(proc_run, r) for r in ffc_df.to_dict("records")]
    done = 0
    for f in concurrent.futures.as_completed(futs):
        done += 1
        try:
            r = f.result()
            if r is not None:
                rows.append(r)
        except Exception:
            pass
        if done % 5 == 0 or done == len(ffc_df):
            print(f"ds004883 task-ffc: {done}/{len(ffc_df)} | validos={len(rows)} | {time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)
print(f"\n=== RESULTADO ds004883 task-ffc (ITI=1.63s, n = {len(df)} humanos) ===")
for lbl, c1, c2 in [
    ("ERN FCz (uV)", "ern_fcz_ec", "ern_fcz_er"),
    ("Pe CPz (uV)", "pe_cpz_ec", "pe_cpz_er"),
    ("FM-Theta FCz (dB)", "theta_fcz_ec", "theta_fcz_er"),
    ("FM-Theta Cz  (dB)", "theta_cz_ec", "theta_cz_er"),
    ("S1 vs S3 Theta Cz (dB)", "theta_cz_s1", "theta_cz_s3"),
    ("S1 vs S3 Pe CPz (uV)", "pe_cpz_s1", "pe_cpz_s3"),
    ("RT1 Prox (ms)", "rt1_ec", "rt1_er"),
]:
    sub = df.dropna(subset=[c1, c2])
    if len(sub) < 4:
        continue
    diff = sub[c1] - sub[c2]
    d = diff.mean() / (diff.std(ddof=1) + 1e-12)
    t_s, p_v = stats.ttest_rel(sub[c1], sub[c2])
    print(f" {lbl:<24} | n={len(sub):>2} | C1={sub[c1].mean():+7.3f} | C2={sub[c2].mean():+7.3f} | d={d:+5.2f} | t={t_s:+6.2f} | p={p_v:.3e}")
