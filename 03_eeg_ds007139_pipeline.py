import concurrent.futures
import json
import os
import tempfile
import time
import urllib.request
import warnings
import mne
import numpy as np
import pandas as pd
from scipy import signal, stats

warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BEH_CSV = os.path.join(BASE_DIR, "ds007139_comportamental_292.csv")
OUT_CSV = os.path.join(BASE_DIR, "ds007139_eeg_resultados.csv")
OUT_NPZ = os.path.join(BASE_DIR, "ds007139_eeg_waveforms.npz")

STIM_CODES = {"11", "12", "21", "22"}
INC_STIM = {"21", "22"}
COR_CODES = {"111", "121", "212", "222"}
ERR_CODES = {"112", "122", "211", "221"}

# Select top 100 subjects with >= 10 repeated errors and >= 10 corrected errors
beh_df = pd.read_csv(BEH_CSV)
elig = beh_df[(beh_df["err_repeated"] >= 10) & (beh_df["err_corrected"] >= 10)].copy()
target_subs = elig["subject"].tolist()[:100]
print(f"Alvo EEG ds007139: {len(target_subs)} humanos elegiveis (>=10 erros repetidos e >=10 corrigidos)")


def download_file(url, dst, retries=3):
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(url, dst)
            return True
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return False


def hilbert_band_power(data_3d, sfreq, fmin, fmax):
    """data_3d: (n_epochs, n_ch, n_times) -> power envelope (n_epochs, n_ch, n_times)"""
    sos = signal.butter(4, [fmin, fmax], btype="bandpass", fs=sfreq, output="sos")
    filt = signal.sosfiltfilt(sos, data_3d, axis=-1)
    analytic = signal.hilbert(filt, axis=-1)
    return np.abs(analytic) ** 2


def auc_mannwhitney(y_true, scores):
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) < 3 or len(neg) < 3:
        return np.nan
    u, _ = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg)))


def single_trial_cv_auc(X, y):
    """5-fold stratified CV logistic regression AUC inside subject (zero leakage)"""
    if np.sum(y == 1) < 6 or np.sum(y == 0) < 6:
        return np.nan
    rng = np.random.default_rng(42)
    i0 = np.where(y == 0)[0]
    i1 = np.where(y == 1)[0]
    rng.shuffle(i0)
    rng.shuffle(i1)
    f0 = np.array_split(i0, 5)
    f1 = np.array_split(i1, 5)
    oof = np.zeros(len(y))
    for k in range(5):
        va = np.concatenate([f0[k], f1[k]])
        tr = np.setdiff1d(np.arange(len(y)), va)
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0) + 1e-8
        Xtr = (X[tr] - mu) / sd
        Xva = (X[va] - mu) / sd
        # Class-weighted L2 logistic regression
        w = np.zeros(X.shape[1])
        b = 0.0
        ytr = y[tr]
        pos_w = len(ytr) / (2.0 * np.sum(ytr == 1) + 1e-6)
        neg_w = len(ytr) / (2.0 * np.sum(ytr == 0) + 1e-6)
        sw = np.where(ytr == 1, pos_w, neg_w)
        for _ in range(250):
            z = np.clip(Xtr @ w + b, -25, 25)
            p = 1.0 / (1.0 + np.exp(-z))
            err = (p - ytr) * sw
            w -= 0.15 * ((Xtr.T @ err) / len(ytr) + 2.0 * w / len(ytr))
            b -= 0.15 * np.mean(err)
        oof[va] = 1.0 / (1.0 + np.exp(-np.clip(Xva @ w + b, -25, 25)))
    return auc_mannwhitney(y, oof)


def process_subject(sub):
    with tempfile.TemporaryDirectory() as tmpd:
        set_path = os.path.join(tmpd, f"{sub}.set")
        ev_path = os.path.join(tmpd, f"{sub}_events.tsv")
        set_url = f"https://s3.amazonaws.com/openneuro.org/ds007139/{sub}/eeg/{sub}_task-Flanker_eeg.set"
        ev_url = f"https://s3.amazonaws.com/openneuro.org/ds007139/{sub}/eeg/{sub}_task-Flanker_events.tsv"
        if not download_file(ev_url, ev_path) or not download_file(set_url, set_path):
            return None

        try:
            ev_df = pd.read_csv(ev_path, sep="\t")
            raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
        except Exception:
            return None

        sfreq = float(raw.info["sfreq"])
        ch_names = raw.ch_names

        # Standard ERP CORE linked-mastoid reference (TP9 + TP10)
        eog_chs = [c for c in ch_names if "EOG" in c.upper()]
        eeg_chs = [c for c in ch_names if c not in eog_chs]
        if "TP9" in ch_names and "TP10" in ch_names:
            raw.set_eeg_reference(["TP9", "TP10"], verbose="ERROR")
        else:
            raw.set_eeg_reference("average", verbose="ERROR")

        # Band-pass filter 0.1 - 30 Hz (zero-phase FIR)
        raw.filter(0.1, 30.0, picks=eeg_chs, verbose="ERROR")

        # Check key midline electrodes
        req_chs = ["Fz", "Cz", "CPz", "Pz"]
        if not all(c in ch_names for c in req_chs):
            return None

        # Parse trial sequence from events.tsv
        trials = []  # (sample_idx, rt, is_err, is_inc)
        last_stim_on = None
        last_inc = 0
        for _, r in ev_df.iterrows():
            val = str(r["value"]).strip()
            try:
                on = float(r["onset"])
                samp = int(round(on * sfreq))
            except Exception:
                continue
            if val in STIM_CODES:
                last_stim_on = on
                last_inc = 1 if val in INC_STIM else 0
            elif val in COR_CODES or val in ERR_CODES:
                rt = (on - last_stim_on) if last_stim_on is not None else np.nan
                if not np.isnan(rt) and (rt < 0.05 or rt > 2.0):
                    rt = np.nan
                trials.append((samp, rt, 1 if val in ERR_CODES else 0, last_inc))
                last_stim_on = None

        # Build response-locked events array:
        # 1 = Cor (Cor->Cor), 2 = Err_Cor (Err->Cor), 3 = Err_Rep (Err->Err)
        # Also track per-trial metadata for congruency-controlled & single-trial ML analysis
        ev_list = []
        meta_list = []
        pre_s = int(round(0.400 * sfreq))
        post_s = int(round(0.600 * sfreq))
        n_total = raw.n_times

        for i in range(len(trials) - 1):
            samp0, rt0, e0, inc0 = trials[i]
            _, rt1, e1, inc1 = trials[i + 1]
            if samp0 - pre_s < 0 or samp0 + post_s >= n_total:
                continue
            if e0 == 0 and e1 == 0:
                code = 1
            elif e0 == 1 and e1 == 0:
                code = 2
            elif e0 == 1 and e1 == 1:
                code = 3
            else:
                continue
            ev_list.append([samp0, 0, code])
            meta_list.append({"code": code, "rt0": rt0, "rt1": rt1, "inc0": inc0, "inc1": inc1})

        if not ev_list:
            return None

        events = np.array(ev_list, dtype=int)
        meta_df = pd.DataFrame(meta_list)

        # Extract raw data directly into epochs (faster and exact control over rejection)
        # Pick 29 standard EEG channels (excluding EOG)
        data_all = raw.get_data(picks=eeg_chs) * 1e6  # convert V -> uV
        # Also check VEOG if present
        veog_data = raw.get_data(picks=[c for c in eog_chs if "VEOG" in c.upper()]) * 1e6 if any("VEOG" in c.upper() for c in eog_chs) else None

        n_win = pre_s + post_s
        times = np.arange(-pre_s, post_s) / sfreq  # -0.4 to +0.6 s
        base_mask = (times >= -0.400) & (times <= -0.200)
        ern_mask = (times >= 0.000) & (times <= 0.100)
        pe_mask = (times >= 0.200) & (times <= 0.400)
        theta_mask = (times >= 0.000) & (times <= 0.400)
        pre_alpha_mask = (times >= -0.400) & (times <= 0.000)

        idx_fz = eeg_chs.index("Fz")
        idx_cz = eeg_chs.index("Cz")
        idx_cpz = eeg_chs.index("CPz")
        idx_pz = eeg_chs.index("Pz")
        idx_oz = eeg_chs.index("Oz") if "Oz" in eeg_chs else idx_pz
        rej_idxs = [eeg_chs.index(c) for c in ["Fz", "Cz", "CPz", "Pz", "FP1", "FP2"] if c in eeg_chs]

        epochs_list = []
        keep_rows = []
        for idx_ev, row_m in meta_df.iterrows():
            s0 = events[idx_ev, 0]
            seg = data_all[:, s0 - pre_s : s0 + post_s]
            # Artifact rejection: peak-to-peak > 150 uV on frontal/midline channels
            ptp = np.ptp(seg[rej_idxs, :], axis=-1)
            if np.any(ptp > 150.0):
                continue
            if veog_data is not None:
                vseg = veog_data[:, s0 - pre_s : s0 + post_s]
                if np.any(np.ptp(vseg, axis=-1) > 250.0):
                    continue
            epochs_list.append(seg)
            keep_rows.append(row_m)

        if len(epochs_list) < 30:
            return None

        ep_raw = np.stack(epochs_list, axis=0)  # (n_ep, n_ch, n_times)
        m_clean = pd.DataFrame(keep_rows).reset_index(drop=True)

        n_cor = int(np.sum(m_clean["code"] == 1))
        n_ec = int(np.sum(m_clean["code"] == 2))
        n_er = int(np.sum(m_clean["code"] == 3))
        if n_ec < 6 or n_er < 6:
            return None

        # Baseline-corrected ERP epochs
        base_vals = ep_raw[:, :, base_mask].mean(axis=-1, keepdims=True)
        ep_erp = ep_raw - base_vals

        # Theta (4-8 Hz) & Alpha (8-12 Hz) power via Hilbert on midline channels
        mid_idxs = [idx_fz, idx_cz, idx_cpz, idx_pz, idx_oz]
        mid_raw = ep_raw[:, mid_idxs, :]
        theta_pow = hilbert_band_power(mid_raw, sfreq, 4.0, 8.0)
        alpha_pow = hilbert_band_power(mid_raw, sfreq, 8.0, 12.0)

        # Convert theta to dB relative to subject's baseline across all trials (-400 to -200 ms)
        theta_base = np.mean(theta_pow[:, :, base_mask], axis=(0, 2), keepdims=True) + 1e-12
        theta_db = 10.0 * np.log10((theta_pow + 1e-12) / theta_base)

        alpha_base = np.mean(alpha_pow[:, :, base_mask], axis=(0, 2), keepdims=True) + 1e-12
        alpha_db = 10.0 * np.log10((alpha_pow + 1e-12) / alpha_base)

        mask_cor = (m_clean["code"] == 1).values
        mask_ec = (m_clean["code"] == 2).values
        mask_er = (m_clean["code"] == 3).values

        # Confounder-controlled masks: Incompatible trial t AND Incompatible trial t+1
        mask_ec_ii = mask_ec & (m_clean["inc0"].values == 1) & (m_clean["inc1"].values == 1)
        mask_er_ii = mask_er & (m_clean["inc0"].values == 1) & (m_clean["inc1"].values == 1)

        def mean_amp(ep, mask, ch_i, t_mask):
            if np.sum(mask) == 0:
                return np.nan
            return float(ep[mask, ch_i, :][:, t_mask].mean())

        # Single-trial features on ALL error trials (Err_Cor=0 vs Err_Rep=1)
        err_mask = mask_ec | mask_er
        y_err = (m_clean.loc[err_mask, "code"].values == 3).astype(int)
        st_ern_cz = ep_erp[err_mask, idx_cz, :][:, ern_mask].mean(axis=1)
        st_ern_fz = ep_erp[err_mask, idx_fz, :][:, ern_mask].mean(axis=1)
        st_pe_cpz = ep_erp[err_mask, idx_cpz, :][:, pe_mask].mean(axis=1)
        st_pe_pz = ep_erp[err_mask, idx_pz, :][:, pe_mask].mean(axis=1)
        st_theta_cz = theta_db[err_mask, 1, :][:, theta_mask].mean(axis=1)
        st_theta_fz = theta_db[err_mask, 0, :][:, theta_mask].mean(axis=1)
        st_alpha_pz = alpha_db[err_mask, 3, :][:, pre_alpha_mask].mean(axis=1)
        st_rt0 = m_clean.loc[err_mask, "rt0"].fillna(m_clean.loc[err_mask, "rt0"].median()).values

        X_eeg_only = np.column_stack([st_ern_cz, st_ern_fz, st_pe_cpz, st_pe_pz, st_theta_cz, st_theta_fz, st_alpha_pz])
        X_eeg_rt = np.column_stack([X_eeg_only, st_rt0])
        auc_eeg = single_trial_cv_auc(X_eeg_only, y_err)
        auc_eeg_rt = single_trial_cv_auc(X_eeg_rt, y_err)

        # Save summary metrics
        res = {
            "subject": sub,
            "n_cor": n_cor,
            "n_err_cor": n_ec,
            "n_err_rep": n_er,
            "n_err_cor_ii": int(np.sum(mask_ec_ii)),
            "n_err_rep_ii": int(np.sum(mask_er_ii)),
            # ERN (0-100ms) at Cz and Fz
            "ern_cz_cor": mean_amp(ep_erp, mask_cor, idx_cz, ern_mask),
            "ern_cz_ec": mean_amp(ep_erp, mask_ec, idx_cz, ern_mask),
            "ern_cz_er": mean_amp(ep_erp, mask_er, idx_cz, ern_mask),
            "ern_fz_cor": mean_amp(ep_erp, mask_cor, idx_fz, ern_mask),
            "ern_fz_ec": mean_amp(ep_erp, mask_ec, idx_fz, ern_mask),
            "ern_fz_er": mean_amp(ep_erp, mask_er, idx_fz, ern_mask),
            # Pe (200-400ms) at CPz, Pz, Cz
            "pe_cpz_cor": mean_amp(ep_erp, mask_cor, idx_cpz, pe_mask),
            "pe_cpz_ec": mean_amp(ep_erp, mask_ec, idx_cpz, pe_mask),
            "pe_cpz_er": mean_amp(ep_erp, mask_er, idx_cpz, pe_mask),
            "pe_pz_cor": mean_amp(ep_erp, mask_cor, idx_pz, pe_mask),
            "pe_pz_ec": mean_amp(ep_erp, mask_ec, idx_pz, pe_mask),
            "pe_pz_er": mean_amp(ep_erp, mask_er, idx_pz, pe_mask),
            "pe_cz_ec": mean_amp(ep_erp, mask_ec, idx_cz, pe_mask),
            "pe_cz_er": mean_amp(ep_erp, mask_er, idx_cz, pe_mask),
            # FM-Theta (4-8 Hz, 0-400 ms, dB) at Fz (0) and Cz (1)
            "theta_fz_cor": mean_amp(theta_db, mask_cor, 0, theta_mask),
            "theta_fz_ec": mean_amp(theta_db, mask_ec, 0, theta_mask),
            "theta_fz_er": mean_amp(theta_db, mask_er, 0, theta_mask),
            "theta_cz_cor": mean_amp(theta_db, mask_cor, 1, theta_mask),
            "theta_cz_ec": mean_amp(theta_db, mask_ec, 1, theta_mask),
            "theta_cz_er": mean_amp(theta_db, mask_er, 1, theta_mask),
            # Pre-error Alpha (8-12 Hz, -400..0 ms, dB) at Pz (3) and Oz (4)
            "alpha_pz_ec": mean_amp(alpha_db, mask_ec, 3, pre_alpha_mask),
            "alpha_pz_er": mean_amp(alpha_db, mask_er, 3, pre_alpha_mask),
            "alpha_oz_ec": mean_amp(alpha_db, mask_ec, 4, pre_alpha_mask),
            "alpha_oz_er": mean_amp(alpha_db, mask_er, 4, pre_alpha_mask),
            # Confounder-controlled (Inc -> Inc) ERN, Pe, Theta
            "ern_cz_ec_ii": mean_amp(ep_erp, mask_ec_ii, idx_cz, ern_mask) if np.sum(mask_ec_ii) >= 4 else np.nan,
            "ern_cz_er_ii": mean_amp(ep_erp, mask_er_ii, idx_cz, ern_mask) if np.sum(mask_er_ii) >= 4 else np.nan,
            "pe_cpz_ec_ii": mean_amp(ep_erp, mask_ec_ii, idx_cpz, pe_mask) if np.sum(mask_ec_ii) >= 4 else np.nan,
            "pe_cpz_er_ii": mean_amp(ep_erp, mask_er_ii, idx_cpz, pe_mask) if np.sum(mask_er_ii) >= 4 else np.nan,
            "theta_fz_ec_ii": mean_amp(theta_db, mask_ec_ii, 0, theta_mask) if np.sum(mask_ec_ii) >= 4 else np.nan,
            "theta_fz_er_ii": mean_amp(theta_db, mask_er_ii, 0, theta_mask) if np.sum(mask_er_ii) >= 4 else np.nan,
            # RT on trial t (the error itself) & trial t+1
            "rt0_ec_ms": float(m_clean.loc[mask_ec, "rt0"].mean() * 1000),
            "rt0_er_ms": float(m_clean.loc[mask_er, "rt0"].mean() * 1000),
            "rt1_ec_ms": float(m_clean.loc[mask_ec, "rt1"].mean() * 1000),
            "rt1_er_ms": float(m_clean.loc[mask_er, "rt1"].mean() * 1000),
            # Single-trial CV AUC
            "st_auc_eeg": round(float(auc_eeg), 4) if not np.isnan(auc_eeg) else np.nan,
            "st_auc_eeg_rt": round(float(auc_eeg_rt), 4) if not np.isnan(auc_eeg_rt) else np.nan,
        }

        # Subject-level waveforms at Fz, Cz, CPz, Pz (4 x 500) + Theta timecourse at Fz/Cz (2 x 500)
        wf_cor = ep_erp[mask_cor][:, [idx_fz, idx_cz, idx_cpz, idx_pz], :].mean(axis=0)
        wf_ec = ep_erp[mask_ec][:, [idx_fz, idx_cz, idx_cpz, idx_pz], :].mean(axis=0)
        wf_er = ep_erp[mask_er][:, [idx_fz, idx_cz, idx_cpz, idx_pz], :].mean(axis=0)
        th_cor = theta_db[mask_cor][:, [0, 1], :].mean(axis=0)
        th_ec = theta_db[mask_ec][:, [0, 1], :].mean(axis=0)
        th_er = theta_db[mask_er][:, [0, 1], :].mean(axis=0)

        # 29-channel scalp topographies for ERN (0-100ms) & Pe (200-400ms) if standard 29 chs
        topo = None
        if len(eeg_chs) == 29:
            topo = {
                "chs": eeg_chs,
                "ern_ec": ep_erp[mask_ec][:, :, ern_mask].mean(axis=(0, 2)),
                "ern_er": ep_erp[mask_er][:, :, ern_mask].mean(axis=(0, 2)),
                "pe_ec": ep_erp[mask_ec][:, :, pe_mask].mean(axis=(0, 2)),
                "pe_er": ep_erp[mask_er][:, :, pe_mask].mean(axis=(0, 2)),
            }

        return res, times, wf_cor, wf_ec, wf_er, th_cor, th_ec, th_er, topo


results = []
wfs_cor, wfs_ec, wfs_er = [], [], []
ths_cor, ths_ec, ths_er = [], [], []
topos_ern_ec, topos_ern_er, topos_pe_ec, topos_pe_er = [], [], [], []
topo_chs = None
times_ref = None

t_start = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    fut_map = {ex.submit(process_subject, s): s for s in target_subs}
    done_cnt = 0
    for fut in concurrent.futures.as_completed(fut_map):
        done_cnt += 1
        out = fut.result()
        if out is None:
            continue
        res, times, w_c, w_ec, w_er, t_c, t_ec, t_er, topo = out
        if times_ref is None:
            times_ref = times
        if len(times) == len(times_ref):
            results.append(res)
            wfs_cor.append(w_c)
            wfs_ec.append(w_ec)
            wfs_er.append(w_er)
            ths_cor.append(t_c)
            ths_ec.append(t_ec)
            ths_er.append(t_er)
            if topo is not None:
                if topo_chs is None:
                    topo_chs = topo["chs"]
                if topo["chs"] == topo_chs:
                    topos_ern_ec.append(topo["ern_ec"])
                    topos_ern_er.append(topo["ern_er"])
                    topos_pe_ec.append(topo["pe_ec"])
                    topos_pe_er.append(topo["pe_er"])
        if done_cnt % 15 == 0 or done_cnt == len(target_subs):
            print(f"Progresso: {done_cnt}/{len(target_subs)} baixados | validos={len(results)} | {time.time()-t_start:.0f}s", flush=True)
            pd.DataFrame(results).to_csv(OUT_CSV, index=False)

df_res = pd.DataFrame(results)
df_res.to_csv(OUT_CSV, index=False)
np.savez_compressed(
    OUT_NPZ,
    times=times_ref,
    wf_cor=np.stack(wfs_cor, axis=0),
    wf_ec=np.stack(wfs_ec, axis=0),
    wf_er=np.stack(wfs_er, axis=0),
    th_cor=np.stack(ths_cor, axis=0),
    th_ec=np.stack(ths_ec, axis=0),
    th_er=np.stack(ths_er, axis=0),
    topo_chs=np.array(topo_chs) if topo_chs else np.array([]),
    topo_ern_ec=np.stack(topos_ern_ec, axis=0) if topos_ern_ec else np.array([]),
    topo_ern_er=np.stack(topos_ern_er, axis=0) if topos_ern_er else np.array([]),
    topo_pe_ec=np.stack(topos_pe_ec, axis=0) if topos_pe_ec else np.array([]),
    topo_pe_er=np.stack(topos_pe_er, axis=0) if topos_pe_er else np.array([]),
)

print(f"\n=== RESULTADOS EEG FINAIS ds007139 (n = {len(df_res)} humanos validos) ===")
pairs = [
    ("ERN Cz (0-100ms, uV)", "ern_cz_ec", "ern_cz_er"),
    ("ERN Fz (0-100ms, uV)", "ern_fz_ec", "ern_fz_er"),
    ("Pe CPz (200-400ms, uV)", "pe_cpz_ec", "pe_cpz_er"),
    ("Pe Pz  (200-400ms, uV)", "pe_pz_ec", "pe_pz_er"),
    ("Pe Cz  (200-400ms, uV)", "pe_cz_ec", "pe_cz_er"),
    ("FM-Theta Fz (4-8Hz, dB)", "theta_fz_ec", "theta_fz_er"),
    ("FM-Theta Cz (4-8Hz, dB)", "theta_cz_ec", "theta_cz_er"),
    ("Pre-Alpha Pz (-400..0ms, dB)", "alpha_pz_ec", "alpha_pz_er"),
    ("Pre-Alpha Oz (-400..0ms, dB)", "alpha_oz_ec", "alpha_oz_er"),
    ("CTRL Inc->Inc ERN Cz (uV)", "ern_cz_ec_ii", "ern_cz_er_ii"),
    ("CTRL Inc->Inc Pe CPz (uV)", "pe_cpz_ec_ii", "pe_cpz_er_ii"),
    ("CTRL Inc->Inc Theta Fz (dB)", "theta_fz_ec_ii", "theta_fz_er_ii"),
    ("RT0 Erro proprio (ms)", "rt0_ec_ms", "rt0_er_ms"),
    ("RT1 Tentativa seguinte (ms)", "rt1_ec_ms", "rt1_er_ms"),
]
for label, c1, c2 in pairs:
    sub = df_res.dropna(subset=[c1, c2])
    m1, m2 = sub[c1].mean(), sub[c2].mean()
    diff = sub[c1] - sub[c2]
    d = diff.mean() / (diff.std(ddof=1) + 1e-12)
    t_s, p_v = stats.ttest_rel(sub[c1], sub[c2])
    print(f"{label:<28} | n={len(sub):>3} | Err->Cor={m1:+7.3f} | Err->Err={m2:+7.3f} | d={d:+5.2f} | t={t_s:+6.2f} | p={p_v:.3e}")

st_eeg = df_res["st_auc_eeg"].dropna()
st_all = df_res["st_auc_eeg_rt"].dropna()
t_ml, p_ml = stats.ttest_1samp(st_eeg, 0.5)
t_ml2, p_ml2 = stats.ttest_1samp(st_all, 0.5)
print(f"\nPredicao Single-Trial (5-Fold CV AUC vs chance 0.50):")
print(f" - EEG apenas (n={len(st_eeg)}):    AUC medio = {st_eeg.mean():.4f} (t={t_ml:.2f}, p={p_ml:.3e})")
print(f" - EEG + RT0  (n={len(st_all)}):    AUC medio = {st_all.mean():.4f} (t={t_ml2:.2f}, p={p_ml2:.3e})")
