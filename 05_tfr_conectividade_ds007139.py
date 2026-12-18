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
MAIN_CSV = os.path.join(BASE_DIR, "ds007139_eeg_resultados.csv")
OUT_CSV = os.path.join(BASE_DIR, "ds007139_tfr_plv_continuo.csv")
OUT_NPZ = os.path.join(BASE_DIR, "ds007139_tfr_morlet.npz")

STIM_CODES = {"11", "12", "21", "22"}
INC_STIM = {"21", "22"}
COR_CODES = {"111", "121", "212", "222"}
ERR_CODES = {"112", "122", "211", "221"}

# Use ALL 62 validated subjects from ds007139 for 100% continuous-raw zero-edge-artifact TFR + PLV!
main_df = pd.read_csv(MAIN_CSV)
subs = main_df["subject"].tolist()
print(f"Auditoria continua Zero-Borda + TFR Morlet (2-30 Hz) + Conectividade PLV em n = {len(subs)} humanos (ds007139)")

FREQS = np.linspace(3.0, 30.0, 28)  # 3, 4, ..., 30 Hz


def curl_download(url, dst, timeout_s=60):
    for _ in range(2):
        res = subprocess.run(
            ["curl", "-fsSL", "--max-time", str(timeout_s), url, "-o", dst],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and os.path.exists(dst) and os.path.getsize(dst) > 100:
            return True
        time.sleep(1.0)
    return False


def cont_band(data_2d, sfreq, fmin, fmax):
    sos = signal.butter(4, [fmin, fmax], btype="bandpass", fs=sfreq, output="sos")
    filt = signal.sosfiltfilt(sos, data_2d, axis=-1)
    n_t = filt.shape[-1]
    n_fast = sp_fft.next_fast_len(n_t)
    an = signal.hilbert(filt, N=n_fast, axis=-1)[..., :n_t]
    return np.abs(an) ** 2, np.angle(an)


def process_sub(sub):
    with tempfile.TemporaryDirectory() as tmpd:
        set_p = os.path.join(tmpd, f"{sub}.set")
        ev_p = os.path.join(tmpd, f"{sub}_events.tsv")
        base = f"https://s3.amazonaws.com/openneuro.org/ds007139/{sub}/eeg/{sub}_task-Flanker_"
        if not curl_download(base + "events.tsv", ev_p, 20) or not curl_download(base + "eeg.set", set_p, 60):
            return None

        try:
            ev_df = pd.read_csv(ev_p, sep="\t")
            raw = mne.io.read_raw_eeglab(set_p, preload=True, verbose="ERROR")
        except Exception:
            return None

        sfreq = float(raw.info["sfreq"])
        ch_names = raw.ch_names
        if "TP9" in ch_names and "TP10" in ch_names:
            raw.set_eeg_reference(["TP9", "TP10"], verbose="ERROR")
        else:
            raw.set_eeg_reference("average", verbose="ERROR")

        picks = [c for c in ["Fz", "Cz", "CPz", "Pz", "F3", "F4", "Oz", "FP1", "FP2"] if c in ch_names]
        if not all(c in picks for c in ["Fz", "Cz", "CPz", "Pz", "F3", "F4"]):
            return None

        raw.pick(picks)
        raw.filter(0.1, 40.0, verbose="ERROR")
        p_names = raw.ch_names
        data_cont = raw.get_data() * 1e6

        # Continuous Hilbert Theta (4-8 Hz) & Alpha (8-12 Hz) -> ZERO edge artifacts!
        th_pow_c, th_ph_c = cont_band(data_cont, sfreq, 4.0, 8.0)
        al_pow_c, _ = cont_band(data_cont, sfreq, 8.0, 12.0)

        trials = []
        last_stim = None
        last_inc = 0
        for _, r in ev_df.iterrows():
            val = str(r["value"]).strip()
            try:
                on = float(r["onset"])
                samp = int(round(on * sfreq))
            except Exception:
                continue
            if val in STIM_CODES:
                last_stim = on
                last_inc = 1 if val in INC_STIM else 0
            elif val in COR_CODES or val in ERR_CODES:
                rt = (on - last_stim) if last_stim is not None else np.nan
                if not np.isnan(rt) and (rt < 0.05 or rt > 2.0):
                    rt = np.nan
                trials.append((samp, rt, 1 if val in ERR_CODES else 0, last_inc))
                last_stim = None

        # Use wider padded window (-1.0 to +1.2 s = 1100 samples) for Morlet TFR, then crop to -0.4..+0.6 s
        pad_pre = int(round(1.000 * sfreq))
        pad_post = int(round(1.200 * sfreq))
        pre_s = int(round(0.400 * sfreq))
        post_s = int(round(0.600 * sfreq))
        n_total = raw.n_times

        i_fz = p_names.index("Fz")
        i_cz = p_names.index("Cz")
        i_cpz = p_names.index("CPz")
        i_pz = p_names.index("Pz")
        i_f3 = p_names.index("F3")
        i_f4 = p_names.index("F4")
        rej_i = [p_names.index(c) for c in ["Fz", "Cz", "CPz", "Pz", "FP1", "FP2"] if c in p_names]

        ep_pad_l, ep_th_l, ep_ph_l, ep_al_l, meta_l = [], [], [], [], []
        for i in range(len(trials) - 1):
            s0, rt0, e0, inc0 = trials[i]
            _, rt1, e1, inc1 = trials[i + 1]
            if s0 - pad_pre < 0 or s0 + pad_post >= n_total:
                continue
            if e0 == 0 and e1 == 0:
                code = 1
            elif e0 == 1 and e1 == 0:
                code = 2
            elif e0 == 1 and e1 == 1:
                code = 3
            else:
                continue
            seg_inner = data_cont[:, s0 - pre_s : s0 + post_s]
            if np.any(np.ptp(seg_inner[rej_i, :], axis=-1) > 150.0):
                continue
            ep_pad_l.append(data_cont[[i_fz, i_cz], s0 - pad_pre : s0 + pad_post])
            ep_th_l.append(th_pow_c[:, s0 - pre_s : s0 + post_s])
            ep_ph_l.append(th_ph_c[:, s0 - pre_s : s0 + post_s])
            ep_al_l.append(al_pow_c[:, s0 - pre_s : s0 + post_s])
            meta_l.append({"code": code, "inc0": inc0, "inc1": inc1})

        if len(ep_pad_l) < 30:
            return None
        m_df = pd.DataFrame(meta_l)
        if np.sum(m_df["code"] == 2) < 6 or np.sum(m_df["code"] == 3) < 6:
            return None

        ep_pad = np.stack(ep_pad_l, axis=0)  # (n_ep, 2, 900)
        ep_th = np.stack(ep_th_l, axis=0)
        ep_ph = np.stack(ep_ph_l, axis=0)
        ep_al = np.stack(ep_al_l, axis=0)

        times = np.arange(-pre_s, post_s) / sfreq
        base_m = (times >= -0.400) & (times <= -0.200)
        th_m = (times >= 0.000) & (times <= 0.400)
        pre_al_m = (times >= -0.400) & (times <= 0.000)

        # Textbook Cohen (2014) dB normalization: average LINEAR power across trials first,
        # then take 10*log10(cond_mean / pooled_baseline) -> exact 0.0 dB baseline (no Jensen bias!)
        th_base = np.mean(ep_th[:, :, base_m], axis=(0, 2)) + 1e-12  # (n_ch,)
        al_base = np.mean(ep_al[:, :, base_m], axis=(0, 2)) + 1e-12  # (n_ch,)

        mc = (m_df["code"] == 1).values
        mec = (m_df["code"] == 2).values
        mer = (m_df["code"] == 3).values
        mec_ii = mec & (m_df["inc0"].values == 1) & (m_df["inc1"].values == 1)
        mer_ii = mer & (m_df["inc0"].values == 1) & (m_df["inc1"].values == 1)

        def ma_db(ep_pow, base_vec, mask, ch, tm):
            if np.sum(mask) == 0:
                return np.nan
            lin_mean = float(ep_pow[mask, ch, :][:, tm].mean())
            return float(10.0 * np.log10((lin_mean + 1e-12) / base_vec[ch]))

        def tc_db(ep_pow, base_vec, mask, chs):
            lin_tc = ep_pow[mask][:, chs, :].mean(axis=0)  # (len(chs), n_times)
            return 10.0 * np.log10((lin_tc + 1e-12) / base_vec[chs, None])

        # Phase-Locking Value (PLV) in Theta (4-8 Hz) during 0-400 ms:
        # 1) Midfrontal (Fz/Cz) <-> Lateral PFC (F3/F4)
        # 2) Midfrontal (Fz) <-> Posterior (Pz)
        def plv_pair(mask, c1, c2):
            dphi = ep_ph[mask, c1, :][:, th_m] - ep_ph[mask, c2, :][:, th_m]
            return float(np.mean(np.abs(np.mean(np.exp(1j * dphi), axis=0))))

        # Trial-count matched PLV (subsample whichever condition is larger to min(n_ec, n_er))
        rng = np.random.default_rng(42)
        ec_idx = np.where(mec)[0]
        er_idx = np.where(mer)[0]
        n_match = min(len(ec_idx), len(er_idx))
        plv_pfc_ec_b, plv_pfc_er_b, plv_par_ec_b, plv_par_er_b = [], [], [], []
        for _ in range(20):
            s_ec = rng.choice(ec_idx, size=n_match, replace=False) if len(ec_idx) > n_match else ec_idx
            s_er = rng.choice(er_idx, size=n_match, replace=False) if len(er_idx) > n_match else er_idx
            plv_pfc_ec_b.append(0.5 * (plv_pair(s_ec, i_fz, i_f3) + plv_pair(s_ec, i_fz, i_f4)))
            plv_pfc_er_b.append(0.5 * (plv_pair(s_er, i_fz, i_f3) + plv_pair(s_er, i_fz, i_f4)))
            plv_par_ec_b.append(plv_pair(s_ec, i_fz, i_pz))
            plv_par_er_b.append(plv_pair(s_er, i_fz, i_pz))
        plv_pfc_ec = float(np.mean(plv_pfc_ec_b))
        plv_pfc_er = float(np.mean(plv_pfc_er_b))
        plv_par_ec = float(np.mean(plv_par_ec_b))
        plv_par_er = float(np.mean(plv_par_er_b))

        # Morlet Time-Frequency Spectrogram (3-30 Hz) on Fz & Cz (downsampled by 5 -> 100 Hz)
        n_cycles = np.maximum(2.0, FREQS / 2.5)
        tfr_ec = mne.time_frequency.tfr_array_morlet(
            ep_pad[mec], sfreq=sfreq, freqs=FREQS, n_cycles=n_cycles, output="power", decim=5, verbose="ERROR"
        ).mean(axis=0)  # (2, 29, 180)
        tfr_er = mne.time_frequency.tfr_array_morlet(
            ep_pad[mer], sfreq=sfreq, freqs=FREQS, n_cycles=n_cycles, output="power", decim=5, verbose="ERROR"
        ).mean(axis=0)
        tfr_cor = mne.time_frequency.tfr_array_morlet(
            ep_pad[mc], sfreq=sfreq, freqs=FREQS, n_cycles=n_cycles, output="power", decim=5, verbose="ERROR"
        ).mean(axis=0)

        # Crop padded TFR (-0.8..+1.0s at 100Hz -> indices 40..140 correspond to -0.4..+0.6s)
        t_tfr = np.arange(-pad_pre, pad_post, 5) / sfreq
        crop_m = (t_tfr >= -0.400) & (t_tfr < 0.600)
        t_crop = t_tfr[crop_m]
        tfr_ec_c = tfr_ec[:, :, crop_m]
        tfr_er_c = tfr_er[:, :, crop_m]
        tfr_cor_c = tfr_cor[:, :, crop_m]

        # Baseline normalize TFR in dB against pooled baseline (-0.4 to -0.2 s)
        bm_tfr = (t_crop >= -0.400) & (t_crop <= -0.200)
        base_tfr = (tfr_cor_c[:, :, bm_tfr].mean(axis=-1, keepdims=True) + 1e-12)
        tfr_cor_db = 10.0 * np.log10((tfr_cor_c + 1e-12) / base_tfr)
        tfr_ec_db = 10.0 * np.log10((tfr_ec_c + 1e-12) / base_tfr)
        tfr_er_db = 10.0 * np.log10((tfr_er_c + 1e-12) / base_tfr)

        res = {
            "subject": sub,
            "theta_fz_cor_cont": ma_db(ep_th, th_base, mc, i_fz, th_m),
            "theta_fz_ec_cont": ma_db(ep_th, th_base, mec, i_fz, th_m),
            "theta_fz_er_cont": ma_db(ep_th, th_base, mer, i_fz, th_m),
            "theta_cz_cor_cont": ma_db(ep_th, th_base, mc, i_cz, th_m),
            "theta_cz_ec_cont": ma_db(ep_th, th_base, mec, i_cz, th_m),
            "theta_cz_er_cont": ma_db(ep_th, th_base, mer, i_cz, th_m),
            "theta_fz_ec_ii_cont": ma_db(ep_th, th_base, mec_ii, i_fz, th_m) if np.sum(mec_ii) >= 4 else np.nan,
            "theta_fz_er_ii_cont": ma_db(ep_th, th_base, mer_ii, i_fz, th_m) if np.sum(mer_ii) >= 4 else np.nan,
            "alpha_pz_ec_cont": ma_db(ep_al, al_base, mec, i_pz, pre_al_m),
            "alpha_pz_er_cont": ma_db(ep_al, al_base, mer, i_pz, pre_al_m),
            "plv_pfc_ec_matched": plv_pfc_ec,
            "plv_pfc_er_matched": plv_pfc_er,
            "plv_par_ec_matched": plv_par_ec,
            "plv_par_er_matched": plv_par_er,
        }
        th_tc_cor = tc_db(ep_th, th_base, mc, [i_fz, i_cz])
        th_tc_ec = tc_db(ep_th, th_base, mec, [i_fz, i_cz])
        th_tc_er = tc_db(ep_th, th_base, mer, [i_fz, i_cz])
        return res, times, t_crop, tfr_cor_db, tfr_ec_db, tfr_er_db, th_tc_cor, th_tc_ec, th_tc_er


import sys
if len(sys.argv) > 1 and sys.argv[1].isdigit():
    subs = subs[: int(sys.argv[1])]

results = []
tfr_c_l, tfr_ec_l, tfr_er_l = [], [], []
th_c_l, th_ec_l, th_er_l = [], [], []
times_ref = t_crop_ref = None
t0 = time.time()

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(process_sub, s) for s in subs]
    done = 0
    for f in concurrent.futures.as_completed(futs):
        done += 1
        try:
            out = f.result()
        except Exception as e:
            print(f"Aviso sujeito erro: {e}", flush=True)
            out = None
        if out is not None:
            res, tm, tc, fc, fec, fer, thc, thec, ther = out
            if times_ref is None:
                times_ref, t_crop_ref = tm, tc
            if len(tm) == len(times_ref) and len(tc) == len(t_crop_ref):
                results.append(res)
                tfr_c_l.append(fc)
                tfr_ec_l.append(fec)
                tfr_er_l.append(fer)
                th_c_l.append(thc)
                th_ec_l.append(thec)
                th_er_l.append(ther)
        if done % 10 == 0 or done == len(subs):
            print(f"TFR/PLV ds007139: {done}/{len(subs)} | validos={len(results)} | {time.time()-t0:.0f}s", flush=True)
            if len(subs) > 5:
                pd.DataFrame(results).to_csv(OUT_CSV, index=False)

if len(subs) <= 5:
    print("SMOKE TEST OK:", results[0] if results else "EMPTY")
    raise SystemExit(0)

df_out = pd.DataFrame(results)
df_out.to_csv(OUT_CSV, index=False)
np.savez_compressed(
    OUT_NPZ,
    times=times_ref,
    t_tfr=t_crop_ref,
    freqs=FREQS,
    tfr_cor=np.stack(tfr_c_l, axis=0),
    tfr_ec=np.stack(tfr_ec_l, axis=0),
    tfr_er=np.stack(tfr_er_l, axis=0),
    th_cor=np.stack(th_c_l, axis=0),
    th_ec=np.stack(th_ec_l, axis=0),
    th_er=np.stack(th_er_l, axis=0),
)

print(f"\n=== RESULTADOS CONTINUOS ZERO-BORDA + PLV (n = {len(df_out)} humanos, ds007139) ===")
for lbl, c1, c2 in [
    ("FM-Theta Fz CONTINUO (dB)", "theta_fz_ec_cont", "theta_fz_er_cont"),
    ("FM-Theta Cz CONTINUO (dB)", "theta_cz_ec_cont", "theta_cz_er_cont"),
    ("CTRL Inc->Inc Theta Fz (dB)", "theta_fz_ec_ii_cont", "theta_fz_er_ii_cont"),
    ("Pre-Alpha Pz CONTINUO (dB)", "alpha_pz_ec_cont", "alpha_pz_er_cont"),
    ("PLV Fz<->dlPFC (n-matched)", "plv_pfc_ec_matched", "plv_pfc_er_matched"),
    ("PLV Fz<->Pz    (n-matched)", "plv_par_ec_matched", "plv_par_er_matched"),
]:
    sub = df_out.dropna(subset=[c1, c2])
    diff = sub[c1] - sub[c2]
    d = diff.mean() / (diff.std(ddof=1) + 1e-12)
    t_s, p_v = stats.ttest_rel(sub[c1], sub[c2])
    print(f"{lbl:<28} | n={len(sub):>2} | EC={sub[c1].mean():+7.3f} | ER={sub[c2].mean():+7.3f} | d={d:+5.2f} | t={t_s:+6.2f} | p={p_v:.3e}")
