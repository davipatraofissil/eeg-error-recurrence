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
FAST_CSV = os.path.join(BASE_DIR, "ds004883_fast_targets.csv")
OUT_CSV = os.path.join(BASE_DIR, "ds004883_eeg_replicacao.csv")
OUT_NPZ = os.path.join(BASE_DIR, "ds004883_eeg_waveforms.npz")

fast_df = pd.read_csv(FAST_CSV).head(40).copy()
print(f"Replicacao Externa EEG ds004883 (compactos <145 MB, filtro continuo zero-borda): {len(fast_df)} humanos")


def curl_download(url, dst, timeout_s=95):
    for attempt in range(2):
        res = subprocess.run(
            ["curl", "-fsSL", "--max-time", str(timeout_s), url, "-o", dst],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 100:
            return True
        time.sleep(1.5)
    return False


def continuous_band_power(data_2d, sfreq, fmin, fmax):
    """Filter CONTINUOUS EEG before epoching -> zero epoch-edge artifacts (Cohen 2014)."""
    sos = signal.butter(4, [fmin, fmax], btype="bandpass", fs=sfreq, output="sos")
    filt = signal.sosfiltfilt(sos, data_2d, axis=-1)
    n_t = filt.shape[-1]
    n_fast = sp_fft.next_fast_len(n_t)
    analytic = signal.hilbert(filt, N=n_fast, axis=-1)[..., :n_t]
    return np.abs(analytic) ** 2, np.angle(analytic)


def process_run(row_dict):
    sub = row_dict["subject"]
    ev_key = row_dict["key"]
    set_key = ev_key.replace("_events.tsv", "_eeg.set")
    fdt_key = ev_key.replace("_events.tsv", "_eeg.fdt")
    base_url = "https://s3.amazonaws.com/openneuro.org/"

    with tempfile.TemporaryDirectory() as tmpd:
        ev_path = os.path.join(tmpd, os.path.basename(ev_key))
        set_path = os.path.join(tmpd, os.path.basename(set_key))
        fdt_path = os.path.join(tmpd, os.path.basename(fdt_key))

        if not curl_download(base_url + ev_key, ev_path, timeout_s=20):
            return None
        if not curl_download(base_url + set_key, set_path, timeout_s=30):
            return None
        if not curl_download(base_url + fdt_key, fdt_path, timeout_s=110):
            return None

        try:
            ev_df = pd.read_csv(ev_path, sep="\t")
            raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
        except Exception:
            return None

        sfreq = float(raw.info["sfreq"])
        ch_names = raw.ch_names

        # Exact verified 3D EGI 129-ch mapping:
        # E11=Fz, E6=FCz, E129=Cz, E55=CPz, E62=Pz, E24=F3, E124=F4, E57/E100=Mastoids
        needed = ["E11", "E6", "E129", "E55", "E62"]
        if not all(c in ch_names for c in needed):
            return None

        if "E57" in ch_names and "E100" in ch_names:
            raw.set_eeg_reference(["E57", "E100"], verbose="ERROR")
        else:
            raw.set_eeg_reference("average", verbose="ERROR")

        picks = [c for c in ["E11", "E6", "E129", "E55", "E62", "E24", "E124", "E75"] if c in ch_names]
        raw.pick(picks)
        raw.filter(0.1, 30.0, verbose="ERROR")
        if abs(sfreq - 500.0) > 1.0:
            raw.resample(500.0, verbose="ERROR")
            sfreq = 500.0

        p_names = raw.ch_names
        data_cont = raw.get_data() * 1e6  # (n_ch, n_times) in uV

        # Compute CONTINUOUS theta (4-8 Hz) and alpha (8-12 Hz) power & phase (ZERO edge artifacts!)
        th_pow_cont, th_ph_cont = continuous_band_power(data_cont, sfreq, 4.0, 8.0)
        al_pow_cont, _ = continuous_band_power(data_cont, sfreq, 8.0, 12.0)

        # Parse trial sequence
        trials = []
        last_stim = None
        last_inc = 0
        for _, r in ev_df.iterrows():
            tt = str(r["trial_type"]).strip().lower()
            try:
                on = float(r["onset"])
                samp = int(round(on * sfreq))
            except Exception:
                continue
            if tt in ("con", "inc"):
                last_stim = on
                last_inc = 1 if tt == "inc" else 0
            elif tt in ("cor", "err"):
                rt = (on - last_stim) if last_stim is not None else np.nan
                if not np.isnan(rt) and (rt < 0.05 or rt > 2.0):
                    rt = np.nan
                trials.append((samp, rt, 1 if tt == "err" else 0, last_inc))
                last_stim = None

        pre_s = int(round(0.400 * sfreq))
        post_s = int(round(0.600 * sfreq))
        n_total = raw.n_times

        idx_fz = p_names.index("E11")
        idx_fcz = p_names.index("E6")
        idx_cz = p_names.index("E129")
        idx_cpz = p_names.index("E55")
        idx_pz = p_names.index("E62")
        idx_f3 = p_names.index("E24") if "E24" in p_names else None
        idx_f4 = p_names.index("E124") if "E124" in p_names else None
        mid_check = [idx_fz, idx_fcz, idx_cz, idx_cpz, idx_pz]

        ep_raw_l, ep_th_l, ep_ph_l, ep_al_l, meta_l = [], [], [], [], []
        for i in range(len(trials) - 1):
            s0, rt0, e0, inc0 = trials[i]
            _, rt1, e1, inc1 = trials[i + 1]
            if s0 - pre_s < 0 or s0 + post_s >= n_total:
                continue
            if e0 == 0 and e1 == 0:
                code = 1
            elif e0 == 1 and e1 == 0:
                code = 2
            elif e0 == 1 and e1 == 1:
                code = 3
            else:
                continue
            seg = data_cont[:, s0 - pre_s : s0 + post_s]
            if np.any(np.ptp(seg[mid_check, :], axis=-1) > 150.0):
                continue
            ep_raw_l.append(seg)
            ep_th_l.append(th_pow_cont[:, s0 - pre_s : s0 + post_s])
            ep_ph_l.append(th_ph_cont[:, s0 - pre_s : s0 + post_s])
            ep_al_l.append(al_pow_cont[:, s0 - pre_s : s0 + post_s])
            meta_l.append({"code": code, "rt0": rt0, "rt1": rt1, "inc0": inc0, "inc1": inc1})

        if len(ep_raw_l) < 30:
            return None

        ep_raw = np.stack(ep_raw_l, axis=0)
        ep_th = np.stack(ep_th_l, axis=0)
        ep_ph = np.stack(ep_ph_l, axis=0)
        ep_al = np.stack(ep_al_l, axis=0)
        m_df = pd.DataFrame(meta_l)

        n_ec = int(np.sum(m_df["code"] == 2))
        n_er = int(np.sum(m_df["code"] == 3))
        if n_ec < 6 or n_er < 6:
            return None

        times = np.arange(-pre_s, post_s) / sfreq
        base_m = (times >= -0.400) & (times <= -0.200)
        ern_m = (times >= 0.000) & (times <= 0.100)
        pe_m = (times >= 0.200) & (times <= 0.400)
        th_m = (times >= 0.000) & (times <= 0.400)
        pre_al_m = (times >= -0.400) & (times <= 0.000)

        ep_erp = ep_raw - ep_raw[:, :, base_m].mean(axis=-1, keepdims=True)
        # Textbook Cohen (2014) dB normalization: average LINEAR power across trials first
        th_base = np.mean(ep_th[:, :, base_m], axis=(0, 2)) + 1e-12
        al_base = np.mean(ep_al[:, :, base_m], axis=(0, 2)) + 1e-12

        mc = (m_df["code"] == 1).values
        mec = (m_df["code"] == 2).values
        mer = (m_df["code"] == 3).values
        mec_ii = mec & (m_df["inc0"].values == 1) & (m_df["inc1"].values == 1)
        mer_ii = mer & (m_df["inc0"].values == 1) & (m_df["inc1"].values == 1)

        def ma(arr, mask, ch, tm):
            return float(arr[mask, ch, :][:, tm].mean()) if np.sum(mask) > 0 else np.nan

        def ma_db(ep_pow, base_vec, mask, ch, tm):
            if np.sum(mask) == 0:
                return np.nan
            return float(10.0 * np.log10((float(ep_pow[mask, ch, :][:, tm].mean()) + 1e-12) / base_vec[ch]))

        def tc_db(ep_pow, base_vec, mask, chs):
            lin_tc = ep_pow[mask][:, chs, :].mean(axis=0)
            return 10.0 * np.log10((lin_tc + 1e-12) / base_vec[chs, None])

        # Trial-count matched PLV between FCz (E6) and lateral PFC (E24/E124) in 0-400 ms
        def calc_plv(idxs, ch1, ch2):
            if ch1 is None or ch2 is None or len(idxs) < 6:
                return np.nan
            dphi = ep_ph[idxs, ch1, :][:, th_m] - ep_ph[idxs, ch2, :][:, th_m]
            return float(np.mean(np.abs(np.mean(np.exp(1j * dphi), axis=0))))

        rng = np.random.default_rng(42)
        ec_i, er_i = np.where(mec)[0], np.where(mer)[0]
        nm = min(len(ec_i), len(er_i))
        pec_b, per_b, ppar_ec_b, ppar_er_b = [], [], [], []
        for _ in range(20):
            s_ec = rng.choice(ec_i, size=nm, replace=False) if len(ec_i) > nm else ec_i
            s_er = rng.choice(er_i, size=nm, replace=False) if len(er_i) > nm else er_i
            pec_b.append(np.nanmean([calc_plv(s_ec, idx_fcz, idx_f3), calc_plv(s_ec, idx_fcz, idx_f4)]))
            per_b.append(np.nanmean([calc_plv(s_er, idx_fcz, idx_f3), calc_plv(s_er, idx_fcz, idx_f4)]))
            ppar_ec_b.append(calc_plv(s_ec, idx_fcz, idx_pz))
            ppar_er_b.append(calc_plv(s_er, idx_fcz, idx_pz))
        plv_ec = float(np.nanmean(pec_b))
        plv_er = float(np.nanmean(per_b))
        plv_par_ec = float(np.nanmean(ppar_ec_b))
        plv_par_er = float(np.nanmean(ppar_er_b))

        res = {
            "subject": sub,
            "task": row_dict["task"],
            "n_cor": int(np.sum(mc)),
            "n_err_cor": n_ec,
            "n_err_rep": n_er,
            "ern_fcz_cor": ma(ep_erp, mc, idx_fcz, ern_m),
            "ern_fcz_ec": ma(ep_erp, mec, idx_fcz, ern_m),
            "ern_fcz_er": ma(ep_erp, mer, idx_fcz, ern_m),
            "ern_cz_cor": ma(ep_erp, mc, idx_cz, ern_m),
            "ern_cz_ec": ma(ep_erp, mec, idx_cz, ern_m),
            "ern_cz_er": ma(ep_erp, mer, idx_cz, ern_m),
            "pe_cpz_cor": ma(ep_erp, mc, idx_cpz, pe_m),
            "pe_cpz_ec": ma(ep_erp, mec, idx_cpz, pe_m),
            "pe_cpz_er": ma(ep_erp, mer, idx_cpz, pe_m),
            "pe_pz_cor": ma(ep_erp, mc, idx_pz, pe_m),
            "pe_pz_ec": ma(ep_erp, mec, idx_pz, pe_m),
            "pe_pz_er": ma(ep_erp, mer, idx_pz, pe_m),
            "theta_fcz_cor": ma_db(ep_th, th_base, mc, idx_fcz, th_m),
            "theta_fcz_ec": ma_db(ep_th, th_base, mec, idx_fcz, th_m),
            "theta_fcz_er": ma_db(ep_th, th_base, mer, idx_fcz, th_m),
            "theta_cz_cor": ma_db(ep_th, th_base, mc, idx_cz, th_m),
            "theta_cz_ec": ma_db(ep_th, th_base, mec, idx_cz, th_m),
            "theta_cz_er": ma_db(ep_th, th_base, mer, idx_cz, th_m),
            "alpha_pz_ec": ma_db(ep_al, al_base, mec, idx_pz, pre_al_m),
            "alpha_pz_er": ma_db(ep_al, al_base, mer, idx_pz, pre_al_m),
            "plv_pfc_ec": float(plv_ec),
            "plv_pfc_er": float(plv_er),
            "plv_par_ec": float(plv_par_ec),
            "plv_par_er": float(plv_par_er),
            "ern_fcz_ec_ii": ma(ep_erp, mec_ii, idx_fcz, ern_m) if np.sum(mec_ii) >= 4 else np.nan,
            "ern_fcz_er_ii": ma(ep_erp, mer_ii, idx_fcz, ern_m) if np.sum(mer_ii) >= 4 else np.nan,
            "pe_cpz_ec_ii": ma(ep_erp, mec_ii, idx_cpz, pe_m) if np.sum(mec_ii) >= 4 else np.nan,
            "pe_cpz_er_ii": ma(ep_erp, mer_ii, idx_cpz, pe_m) if np.sum(mer_ii) >= 4 else np.nan,
            "theta_fcz_ec_ii": ma_db(ep_th, th_base, mec_ii, idx_fcz, th_m) if np.sum(mec_ii) >= 4 else np.nan,
            "theta_fcz_er_ii": ma_db(ep_th, th_base, mer_ii, idx_fcz, th_m) if np.sum(mer_ii) >= 4 else np.nan,
            "rt0_ec_ms": float(m_df.loc[mec, "rt0"].mean() * 1000),
            "rt0_er_ms": float(m_df.loc[mer, "rt0"].mean() * 1000),
            "rt1_ec_ms": float(m_df.loc[mec, "rt1"].mean() * 1000),
            "rt1_er_ms": float(m_df.loc[mer, "rt1"].mean() * 1000),
        }
        wf_c = ep_erp[mc][:, [idx_fz, idx_fcz, idx_cz, idx_cpz, idx_pz], :].mean(axis=0)
        wf_ec = ep_erp[mec][:, [idx_fz, idx_fcz, idx_cz, idx_cpz, idx_pz], :].mean(axis=0)
        wf_er = ep_erp[mer][:, [idx_fz, idx_fcz, idx_cz, idx_cpz, idx_pz], :].mean(axis=0)
        th_c = tc_db(ep_th, th_base, mc, [idx_fz, idx_fcz, idx_cz])
        th_ec = tc_db(ep_th, th_base, mec, [idx_fz, idx_fcz, idx_cz])
        th_er = tc_db(ep_th, th_base, mer, [idx_fz, idx_fcz, idx_cz])
        return res, times, wf_c, wf_ec, wf_er, th_c, th_ec, th_er


results = []
wfc, wfec, wfer = [], [], []
thc, thec, ther = [], [], []
times_ref = None
t0 = time.time()

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    futs = [ex.submit(process_run, r) for r in fast_df.to_dict("records")]
    done = 0
    for f in concurrent.futures.as_completed(futs):
        done += 1
        try:
            out = f.result()
        except Exception:
            out = None
        if out is not None:
            res, tm, wc, wec, wer, tc, tec, ter = out
            if times_ref is None:
                times_ref = tm
            if len(tm) == len(times_ref):
                results.append(res)
                wfc.append(wc)
                wfec.append(wec)
                wfer.append(wer)
                thc.append(tc)
                thec.append(tec)
                ther.append(ter)
        if done % 5 == 0 or done == len(fast_df):
            print(f"Replicacao ds004883: {done}/{len(fast_df)} | validos={len(results)} | {time.time()-t0:.0f}s", flush=True)
            pd.DataFrame(results).to_csv(OUT_CSV, index=False)

df_rep = pd.DataFrame(results)
df_rep.to_csv(OUT_CSV, index=False)
np.savez_compressed(
    OUT_NPZ,
    times=times_ref,
    wf_cor=np.stack(wfc, axis=0),
    wf_ec=np.stack(wfec, axis=0),
    wf_er=np.stack(wfer, axis=0),
    th_cor=np.stack(thc, axis=0),
    th_ec=np.stack(thec, axis=0),
    th_er=np.stack(ther, axis=0),
)

print(f"\n=== REPLICACAO EXTERNA EEG ds004883 (n = {len(df_rep)} humanos independentes) ===")
for lbl, c1, c2 in [
    ("ERN FCz/E6 (0-100ms, uV)", "ern_fcz_ec", "ern_fcz_er"),
    ("ERN Cz/E129 (0-100ms, uV)", "ern_cz_ec", "ern_cz_er"),
    ("Pe CPz/E55 (200-400ms, uV)", "pe_cpz_ec", "pe_cpz_er"),
    ("Pe Pz/E62  (200-400ms, uV)", "pe_pz_ec", "pe_pz_er"),
    ("FM-Theta FCz (4-8Hz, dB)", "theta_fcz_ec", "theta_fcz_er"),
    ("FM-Theta Cz  (4-8Hz, dB)", "theta_cz_ec", "theta_cz_er"),
    ("Pre-Alpha Pz (-400..0ms, dB)", "alpha_pz_ec", "alpha_pz_er"),
    ("Theta PLV FCz-dlPFC", "plv_pfc_ec", "plv_pfc_er"),
    ("Theta PLV FCz-Pz", "plv_par_ec", "plv_par_er"),
    ("CTRL Inc->Inc ERN FCz", "ern_fcz_ec_ii", "ern_fcz_er_ii"),
    ("CTRL Inc->Inc Pe CPz", "pe_cpz_ec_ii", "pe_cpz_er_ii"),
    ("CTRL Inc->Inc Theta FCz", "theta_fcz_ec_ii", "theta_fcz_er_ii"),
    ("RT0 Erro proprio (ms)", "rt0_ec_ms", "rt0_er_ms"),
    ("RT1 Tentativa seguinte (ms)", "rt1_ec_ms", "rt1_er_ms"),
]:
    sub = df_rep.dropna(subset=[c1, c2])
    m1, m2 = sub[c1].mean(), sub[c2].mean()
    diff = sub[c1] - sub[c2]
    d = diff.mean() / (diff.std(ddof=1) + 1e-12)
    t_s, p_v = stats.ttest_rel(sub[c1], sub[c2])
    print(f"{lbl:<28} | n={len(sub):>3} | Err->Cor={m1:+7.3f} | Err->Err={m2:+7.3f} | d={d:+5.2f} | t={t_s:+6.2f} | p={p_v:.3e}")
