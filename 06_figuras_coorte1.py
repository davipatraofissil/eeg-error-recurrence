import os
import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

COL_COR = "#6C7A89"
COL_EC = "#1B4F72"   # Deep Navy: Corrected Error (Err -> Cor)
COL_ER = "#922B21"   # Crimson: Repeated Error (Err -> Err)

# ==============================================================================
# FIGURE 1: BEHAVIORAL REPLICATION ACROSS 460 HUMANS (399,536 TRIALS)
# ==============================================================================
b1 = pd.read_csv(os.path.join(BASE, "ds007139_comportamental_292.csv")).dropna(subset=["rt_post_cor_ms", "rt_post_err_cor_ms", "rt_post_err_rep_ms"])
b2 = pd.read_csv(os.path.join(BASE, "ds004883_comportamental_172.csv")).dropna(subset=["rt_post_cor_ms", "rt_post_err_cor_ms", "rt_post_err_rep_ms"])

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

for idx, (df_b, title, sub_lbl) in enumerate([
    (b1, f"A. Coorte 1: OpenNeuro ds007139\n(n = {len(b1)} humanos pareados; 123.704 tentativas)", "p = 5,61e-13"),
    (b2, f"B. Coorte 2 (Externa): OpenNeuro ds004883\n(n = {len(b2)} humanos pareados; 275.832 tentativas)", "p = 1,02e-36"),
]):
    ax = axes[idx]
    means = [df_b["rt_post_cor_ms"].mean(), df_b["rt_post_err_cor_ms"].mean(), df_b["rt_post_err_rep_ms"].mean()]
    sems = [df_b[c].std() / np.sqrt(len(df_b)) for c in ["rt_post_cor_ms", "rt_post_err_cor_ms", "rt_post_err_rep_ms"]]
    xs = [0, 1, 2]
    bars = ax.bar(xs, means, yerr=[1.96 * s for s in sems], width=0.58,
                  color=[COL_COR, COL_EC, COL_ER], alpha=0.88, capsize=5, edgecolor="black", lw=0.8)
    for x, m_v, s_v in zip(xs, means, sems):
        ax.text(x, m_v + 1.96 * s_v + 4.5, f"{m_v:.1f} ms", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    # Significance bracket between EC and ER
    y_top = max(means) + 28
    ax.plot([1, 1, 2, 2], [y_top - 4, y_top, y_top, y_top - 4], color="black", lw=1.2)
    delta = means[2] - means[1]
    ax.text(1.5, y_top + 2.5, f"{delta:.1f} ms ({sub_lbl})", ha="center", va="bottom", fontsize=9, fontweight="bold", color=COL_ER)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Após Acerto\n(Referência)", "Erro -> Acerto\n(Corrigiu / Freou)", "Erro -> Erro\n(Repetiu / Acelerou)"], fontsize=9)
    ax.set_ylim(280, y_top + 24)
    ax.set_ylabel("Tempo de Reação na Tentativa Seguinte (ms)")
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25)

# Panel C: Distribution of Braking Failure (RT_ErrCor - RT_ErrRep) in both cohorts
ax = axes[2]
d1 = b1["rt_post_err_cor_ms"] - b1["rt_post_err_rep_ms"]
d2 = b2["rt_post_err_cor_ms"] - b2["rt_post_err_rep_ms"]
ax.hist(d1, bins=26, range=(-100, 220), density=True, alpha=0.55, color=COL_EC, label=f"ds007139 (med={d1.median():+.1f} ms)")
ax.hist(d2, bins=26, range=(-100, 220), density=True, alpha=0.55, color=COL_ER, label=f"ds004883 (med={d2.median():+.1f} ms)")
ax.axvline(0, color="black", ls="--", lw=1.3, label="Sem diferença (0 ms)")
pct1 = (d1 > 0).mean() * 100
pct2 = (d2 > 0).mean() * 100
ax.set_title(f"C. Perda do Freio Pós-Erro por Indivíduo\n({pct1:.0f}% em ds007139 | {pct2:.0f}% em ds004883 aceleram)", fontsize=10.5, fontweight="bold", pad=10)
ax.set_xlabel("Diferença de RT: (Corrigiu − Repetiu) [ms]")
ax.set_ylabel("Densidade de Participantes")
ax.legend(fontsize=8.5, frameon=False)
ax.grid(alpha=0.25)

plt.tight_layout()
fig1_path = os.path.join(BASE, "Fig1_Comportamental_460_Humanos.png")
plt.savefig(fig1_path, dpi=300)
plt.close()
print("Salva:", fig1_path)

# ==============================================================================
# FIGURE 2: ERP DISSOCIATION (ERN INTACT vs Pe COLLAPSE) + SCALP TOPO + SCATTER
# ==============================================================================
wf_npz = np.load(os.path.join(BASE, "ds007139_eeg_waveforms.npz"), allow_pickle=True)
times_ms = wf_npz["times"] * 1000.0
wf_cor = wf_npz["wf_cor"]  # (n, 4 [Fz,Cz,CPz,Pz], 500)
wf_ec = wf_npz["wf_ec"]
wf_er = wf_npz["wf_er"]
n_wf = wf_ec.shape[0]

df_eeg = pd.read_csv(os.path.join(BASE, "ds007139_eeg_resultados.csv"))
beh1 = pd.read_csv(os.path.join(BASE, "ds007139_comportamental_292.csv"))
df_m = df_eeg.merge(beh1[["subject", "err_repeated", "err_corrected"]], on="subject", how="left")
df_m["rep_prob"] = df_m["err_repeated"] / (df_m["err_repeated"] + df_m["err_corrected"]) * 100.0

fig = plt.figure(figsize=(15.5, 9.2))
gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.25, 1.0], height_ratios=[1.05, 1.0], hspace=0.36, wspace=0.28)

def plot_erp(ax, ch_i, title, win_lo, win_hi, win_lbl, stat_txt, invert_y=False):
    for arr, col, lbl, ls in [
        (wf_cor[:, ch_i, :], COL_COR, "Acerto (Cor -> Cor)", ":"),
        (wf_ec[:, ch_i, :], COL_EC, "Erro Corrigido (Err -> Cor)", "-"),
        (wf_er[:, ch_i, :], COL_ER, "Erro Repetido (Err -> Err)", "-"),
    ]:
        mu = arr.mean(axis=0)
        ci = 1.96 * arr.std(axis=0) / np.sqrt(arr.shape[0])
        ax.plot(times_ms, mu, color=col, lw=2.2, ls=ls, label=lbl)
        ax.fill_between(times_ms, mu - ci, mu + ci, color=col, alpha=0.14)
    ax.axvspan(win_lo, win_hi, color="#F4D03F", alpha=0.22, label=win_lbl)
    ax.axvline(0, color="black", ls="--", lw=1.0)
    ax.axhline(0, color="gray", lw=0.7)
    ax.set_xlim(-250, 550)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 2.8)
    if invert_y:
        ax.invert_yaxis()
    ax.set_xlabel("Tempo após Resposta (ms)")
    ax.set_ylabel("Amplitude (µV)")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.text(0.03, 0.05, stat_txt, transform=ax.transAxes, fontsize=8.8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.94))
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", ncol=2, loc="upper left")
    ax.grid(alpha=0.22)

ax_a = fig.add_subplot(gs[0, 0])
plot_erp(ax_a, 0, f"A. Alarme Automático ERN em Fz (n = {n_wf})", 0, 100, "Janela ERN (0–100 ms)",
         "Err->Cor vs Err->Err:\nd = -0,16 | p = 0,209 (n.s.)")

ax_b = fig.add_subplot(gs[0, 1])
plot_erp(ax_b, 2, f"B. Consciência do Erro Pe em CPz (n = {n_wf})", 200, 400, "Janela Pe (200–400 ms)",
         "Queda na Reincidência:\n−2,17 µV | d = 0,40 | p = 0,0026")

# Topomaps in column 2 (top: ERN diff, bottom: Pe diff)
topo_chs = [str(c) for c in wf_npz["topo_chs"]]
if len(topo_chs) == 29:
    # Map standard 10-20 capitalization for MNE montage
    rename = {"FP1": "Fp1", "FP2": "Fp2"}
    std_chs = [rename.get(c, c) for c in topo_chs]
    info_t = mne.create_info(std_chs, sfreq=500.0, ch_types="eeg")
    montage = mne.channels.make_standard_montage("standard_1020")
    info_t.set_montage(montage, on_missing="ignore")

    diff_ern = (wf_npz["topo_ern_ec"] - wf_npz["topo_ern_er"]).mean(axis=0)
    diff_pe = (wf_npz["topo_pe_ec"] - wf_npz["topo_pe_er"]).mean(axis=0)

    ax_t1 = fig.add_subplot(gs[0, 2])
    im1, _ = mne.viz.plot_topomap(diff_ern, info_t, axes=ax_t1, show=False, vlim=(-2.5, 2.5), cmap="RdBu_r", contours=4)
    ax_t1.set_title("C. Topografia Δ ERN (0–100 ms)\n(Corrigido − Repetido, µV)", fontsize=10, fontweight="bold")
    plt.colorbar(im1, ax=ax_t1, fraction=0.046, pad=0.04)

    ax_t2 = fig.add_subplot(gs[1, 2])
    im2, _ = mne.viz.plot_topomap(diff_pe, info_t, axes=ax_t2, show=False, vlim=(-2.5, 2.5), cmap="RdBu_r", contours=4)
    ax_t2.set_title("F. Topografia Δ Pe (200–400 ms)\n(Corrigido − Repetido, µV)", fontsize=10, fontweight="bold")
    plt.colorbar(im2, ax=ax_t2, fraction=0.046, pad=0.04)

# Bottom Row: Paired individual Pe drop (D) + Brain-Behavior scatter (E)
ax_d = fig.add_subplot(gs[1, 0])
for _, row in df_m.iterrows():
    ax_d.plot([0, 1], [row["pe_cpz_ec"], row["pe_cpz_er"]], color="gray", alpha=0.25, lw=0.9)
ax_d.scatter(np.zeros(len(df_m)), df_m["pe_cpz_ec"], color=COL_EC, s=26, alpha=0.75, zorder=3)
ax_d.scatter(np.ones(len(df_m)), df_m["pe_cpz_er"], color=COL_ER, s=26, alpha=0.75, zorder=3)
ax_d.plot([0, 1], [df_m["pe_cpz_ec"].mean(), df_m["pe_cpz_er"].mean()], color="black", lw=2.8, marker="D", ms=7, zorder=4)
ax_d.set_xticks([0, 1])
ax_d.set_xticklabels(["Erro Corrigido\n(Err -> Cor)", "Erro Repetido\n(Err -> Err)"])
ax_d.set_xlim(-0.35, 1.35)
ax_d.set_ylabel("Amplitude Pe em CPz (µV)")
ax_d.set_title("D. Redução Pareada de Pe por Participante (n = 62)", fontsize=10.5, fontweight="bold")
ax_d.grid(axis="y", alpha=0.25)

ax_e = fig.add_subplot(gs[1, 1])
x_sc = df_m["pe_cpz_er"].values
y_sc = df_m["rep_prob"].values
r_pe, p_pe = stats.pearsonr(x_sc, y_sc)
slope, intercept = np.polyfit(x_sc, y_sc, 1)
x_line = np.linspace(x_sc.min(), x_sc.max(), 100)
ax_e.scatter(x_sc, y_sc, color=COL_ER, alpha=0.75, s=36, edgecolor="white", lw=0.5)
ax_e.plot(x_line, slope * x_line + intercept, color="black", lw=2.0)
ax_e.set_xlabel("Amplitude Pe em CPz durante Erros (µV)")
ax_e.set_ylabel("Taxa Individual de Reincidência (%)")
ax_e.set_title("E. Menor Pe Prediz Maior Reincidência Individual", fontsize=10.5, fontweight="bold")
ax_e.text(0.54, 0.80, f"Pe CPz: r = {r_pe:.3f} (p = {p_pe:.4f})\nERN Fz: r = -0,008 (p = 0,95)",
          transform=ax_e.transAxes, fontsize=8.8, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC"))
ax_e.grid(alpha=0.25)

fig2_path = os.path.join(BASE, "Fig2_ERP_ERN_Pe_Dissociacao.png")
plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
plt.close()
print("Salva:", fig2_path)

# ==============================================================================
# FIGURE 3: MORLET TIME-FREQUENCY + FM-THETA TIMECOURSE + PLV + CONFOUNDER CHECK
# ==============================================================================
tfr_npz = np.load(os.path.join(BASE, "ds007139_tfr_morlet.npz"))
t_tfr_ms = tfr_npz["t_tfr"] * 1000.0
freqs = tfr_npz["freqs"]
# Channel index 1 = Cz (index 0 = Fz)
tfr_diff = (tfr_npz["tfr_ec"][:, 1, :, :] - tfr_npz["tfr_er"][:, 1, :, :]).mean(axis=0)  # (28, 100)

th_times_ms = tfr_npz["times"] * 1000.0
th_cor = tfr_npz["th_cor"][:, 1, :]  # Cz
th_ec = tfr_npz["th_ec"][:, 1, :]
th_er = tfr_npz["th_er"][:, 1, :]

tab = pd.read_csv(os.path.join(BASE, "ds007139_tabela_estatistica_completa.csv"))
df_plv = pd.read_csv(os.path.join(BASE, "ds007139_tfr_plv_continuo.csv"))

fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))

# Panel A: Morlet Time-Frequency Difference Heatmap (Err->Cor minus Err->Err at Cz)
ax = axes[0, 0]
im = ax.pcolormesh(t_tfr_ms, freqs, tfr_diff, shading="gouraud", cmap="RdBu_r", vmin=-1.3, vmax=1.3)
ax.axvline(0, color="black", ls="--", lw=1.2)
ax.add_patch(plt.Rectangle((0, 4), 400, 4, fill=False, edgecolor="black", lw=2.0, ls="-"))
ax.text(200, 8.6, "FM-Theta (4–8 Hz)\np = 2,49e-7", ha="center", va="bottom", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.88))
ax.set_xlim(-350, 550)
ax.set_ylim(3, 30)
ax.set_xlabel("Tempo após Resposta (ms)")
ax.set_ylabel("Frequência (Hz)")
ax.set_title(f"A. Espectrograma Morlet Δ (Corrigido − Repetido) em Cz (n = {th_ec.shape[0]})", fontsize=10.5, fontweight="bold")
cb = plt.colorbar(im, ax=ax)
cb.set_label("Diferença de Potência (dB)")

# Panel B: FM-Theta (4-8 Hz) Continuous Timecourse at Cz
ax = axes[0, 1]
for arr, col, lbl, ls in [
    (th_cor, COL_COR, "Acerto (Cor -> Cor)", ":"),
    (th_ec, COL_EC, "Erro Corrigido (+1,22 dB)", "-"),
    (th_er, COL_ER, "Erro Repetido (+0,29 dB)", "-"),
]:
    mu = arr.mean(axis=0)
    ci = 1.96 * arr.std(axis=0) / np.sqrt(arr.shape[0])
    ax.plot(th_times_ms, mu, color=col, lw=2.3, ls=ls, label=lbl)
    ax.fill_between(th_times_ms, mu - ci, mu + ci, color=col, alpha=0.16)
ax.axvspan(0, 400, color="#F4D03F", alpha=0.20, label="Janela 0–400 ms")
ax.axvline(0, color="black", ls="--", lw=1.0)
ax.axhline(0, color="gray", lw=0.7)
ax.set_xlim(-350, 550)
ax.set_xlabel("Tempo após Resposta (ms)")
ax.set_ylabel("Potência Theta 4–8 Hz (dB vs. Linha de Base)")
ax.set_title("B. Colapso de 76% no Surto FM-Theta antes da Reincidência", fontsize=10.5, fontweight="bold")
ax.text(0.03, 0.06, "t = 5,85 | Cohen's d = 0,77\np = 2,49e-7 | FDR = 4,0e-6", transform=ax.transAxes,
        fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC"))
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
ax.grid(alpha=0.25)

# Panel C: Fronto-Parietal Theta Phase-Locking (PLV Fz <-> Pz, n-matched)
ax = axes[1, 0]
for _, r in df_plv.iterrows():
    ax.plot([0, 1], [r["plv_par_ec_matched"], r["plv_par_er_matched"]], color="gray", alpha=0.25, lw=0.9)
ax.scatter(np.zeros(len(df_plv)), df_plv["plv_par_ec_matched"], color=COL_EC, s=28, alpha=0.75, zorder=3)
ax.scatter(np.ones(len(df_plv)), df_plv["plv_par_er_matched"], color=COL_ER, s=28, alpha=0.75, zorder=3)
m_ec, m_er = df_plv["plv_par_ec_matched"].mean(), df_plv["plv_par_er_matched"].mean()
ax.plot([0, 1], [m_ec, m_er], color="black", lw=2.8, marker="D", ms=7, zorder=4)
ax.set_xticks([0, 1])
ax.set_xticklabels([f"Erro Corrigido\n(média = {m_ec:.3f})", f"Erro Repetido\n(média = {m_er:.3f})"])
ax.set_xlim(-0.35, 1.35)
ax.set_ylabel("Conectividade de Fase Theta (PLV Fz–Pz)")
ax.set_title("C. Desacoplamento Fronto-Parietal (Balanceado por Nº Tentativas)", fontsize=10.5, fontweight="bold")
ax.text(0.04, 0.06, "t = 2,94 | d = 0,39\np = 0,0047 | FDR = 0,0089", transform=ax.transAxes,
        fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC"))
ax.grid(axis="y", alpha=0.25)

# Panel D: Effect-Size Summary (Cohen's d) showing Dissociation + Inc->Inc Confounder Control
ax = axes[1, 1]
sel_metrics = [
    ("FM_Theta_Cz (4-8Hz, dB)", "FM-Theta Cz (0–400 ms)"),
    ("FM_Theta_Fz (4-8Hz, dB)", "FM-Theta Fz (0–400 ms)"),
    ("CTRL_IncInc_Theta_Fz (dB)", "Controle Inc→Inc: Theta Fz"),
    ("Pre_Alpha_Pz (-400..0ms, dB)", "Alfa Pré-Erro Pz (−400..0 ms)"),
    ("CTRL_IncInc_Pe_CPz (uV)", "Controle Inc→Inc: Pe CPz"),
    ("Pe_CPz (200-400ms, uV)", "Pe CPz (200–400 ms)"),
    ("PLV_Fz_Pz (4-8Hz, n-match)", "Conectividade PLV Fz–Pz"),
    ("ERN_Cz (0-100ms, uV)", "ERN Cz (0–100 ms, n.s.)"),
    ("ERN_Fz (0-100ms, uV)", "ERN Fz (0–100 ms, n.s.)"),
]
labels_d, ds, colors_d, fdrs = [], [], [], []
for key, nice in sel_metrics:
    row = tab[tab["Metrica"] == key].iloc[0]
    labels_d.append(nice)
    val_d = float(row["Cohen_d"])
    # For ERN_Fz, negative ERN means stronger negative deflection in EC -> keep signed
    ds.append(abs(val_d) if row["FDR_BH"] < 0.05 else val_d)
    fdrs.append(float(row["FDR_BH"]))
    colors_d.append(COL_EC if row["FDR_BH"] < 0.05 else "#95A5A6")

y_pos = np.arange(len(labels_d))[::-1]
ax.barh(y_pos, ds, color=colors_d, alpha=0.88, edgecolor="black", lw=0.7, height=0.62)
ax.axvline(0, color="black", lw=1.0)
for yp, dv, fv in zip(y_pos, ds, fdrs):
    tag = f"d={dv:+.2f} (FDR={fv:.1e})" if fv < 0.001 else (f"d={dv:+.2f} (FDR={fv:.3f})" if fv < 0.05 else f"d={dv:+.2f} (n.s.)")
    xpos = max(dv, 0) + 0.02
    ax.text(xpos, yp, tag, va="center", ha="left", fontsize=8.3, fontweight="bold" if fv < 0.05 else "normal")
ax.set_yticks(y_pos)
ax.set_yticklabels(labels_d, fontsize=8.8)
ax.set_xlim(-0.25, 1.25)
ax.set_xlabel("Tamanho de Efeito (Cohen's d: Corrigido vs. Repetido)")
ax.set_title("D. Resumo da Dissociação + Controle de Dificuldade (FDR)", fontsize=10.5, fontweight="bold")
ax.grid(axis="x", alpha=0.25)

plt.tight_layout()
fig3_path = os.path.join(BASE, "Fig3_TFR_Theta_Conectividade.png")
plt.savefig(fig3_path, dpi=300, bbox_inches="tight")
plt.close()
print("Salva:", fig3_path)
