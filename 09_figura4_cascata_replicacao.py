import os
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

COL_S1 = "#1B4F72"  # Isolated Corrected Error (Cor->Err->Cor)
COL_S2 = "#D68910"  # Onset of Repetition (Cor->Err->Err)
COL_S3 = "#922B21"  # Sustained Cascade (Err->Err->Err)

df_3st = pd.read_csv(os.path.join(BASE, "ds007139_tres_estados_cascata.csv"))
df_ffc = pd.read_csv(os.path.join(BASE, "ds004883_ffc_eeg_replicacao.csv"))
df_ffb = pd.read_csv(os.path.join(BASE, "ds004883_eeg_replicacao.csv"))

fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))

# ------------------------------------------------------------------
# Panel A: 3-State Dose-Response Collapse of FM-Theta Cz (ds007139)
# ------------------------------------------------------------------
ax = axes[0, 0]
s1_v = df_3st["th_cz_s1"].dropna()
s2_v = df_3st["th_cz_s2"].dropna()
s3_v = df_3st["th_cz_s3"].dropna()
means = [s1_v.mean(), s2_v.mean(), s3_v.mean()]
cis = [1.96 * v.std() / np.sqrt(len(v)) for v in [s1_v, s2_v, s3_v]]
xs = [0, 1, 2]
ax.bar(xs, means, yerr=cis, width=0.56, color=[COL_S1, COL_S2, COL_S3], alpha=0.88, capsize=5, edgecolor="black", lw=0.8)
ax.axhline(0, color="black", lw=1.0)
for x, m, c in zip(xs, means, cis):
    y_txt = m + c + 0.08 if m >= 0 else m - c - 0.10
    ax.text(x, y_txt, f"{m:+.2f} dB", ha="center", va="bottom" if m >= 0 else "top", fontweight="bold", fontsize=9.2)

# Brackets
ax.plot([0, 0, 1, 1], [2.25, 2.38, 2.38, 2.25], color="black", lw=1.1)
ax.text(0.5, 2.43, "d = 0,56 (p = 1,30e-4)", ha="center", fontsize=8.5, fontweight="bold")
ax.plot([0, 0, 2, 2], [2.78, 2.91, 2.91, 2.78], color=COL_S3, lw=1.3)
ax.text(1.0, 2.96, "Colapso em Cascata: d = 1,23 (p = 1,54e-5)", ha="center", fontsize=9, fontweight="bold", color=COL_S3)

ax.set_xticks(xs)
ax.set_xticklabels([f"S1: Isolado\n(Cor→Err→Cor)\nn={len(s1_v)}", f"S2: Início (Onset)\n(Cor→Err→Err)\nn={len(s2_v)}", f"S3: Cascata\n(Err→Err→Err)\nn={len(s3_v)}"], fontsize=8.8)
ax.set_ylim(-2.35, 3.40)
ax.set_ylabel("Potência FM-Theta Cz 4–8 Hz (dB)")
ax.set_title("A. Degradação em Degraus de FM-Theta (Coorte 1: ds007139)", fontsize=10.5, fontweight="bold")
ax.grid(axis="y", alpha=0.25)

# ------------------------------------------------------------------
# Panel B: 3-State Dissociation of Pe (CPz) vs ERN (Fz) in ds007139
# ------------------------------------------------------------------
ax = axes[0, 1]
pe_m = [df_3st["pe_cpz_s1"].dropna().mean(), df_3st["pe_cpz_s2"].dropna().mean(), df_3st["pe_cpz_s3"].dropna().mean()]
pe_ci = [1.96 * df_3st[c].dropna().std() / np.sqrt(df_3st[c].dropna().shape[0]) for c in ["pe_cpz_s1", "pe_cpz_s2", "pe_cpz_s3"]]
ern_m = [-df_3st["ern_fz_s1"].dropna().mean(), -df_3st["ern_fz_s2"].dropna().mean(), -df_3st["ern_fz_s3"].dropna().mean()]
ern_ci = [1.96 * df_3st[c].dropna().std() / np.sqrt(df_3st[c].dropna().shape[0]) for c in ["ern_fz_s1", "ern_fz_s2", "ern_fz_s3"]]

ax.errorbar(xs, pe_m, yerr=pe_ci, fmt="o-", color=COL_S1, lw=2.5, ms=8, capsize=5, label="Pe em CPz (200–400 ms, µV)")
ax.errorbar(xs, ern_m, yerr=ern_ci, fmt="s--", color="#7D3C98", lw=2.3, ms=7.5, capsize=5, label="|ERN| em Fz (0–100 ms, −µV)")
ax.annotate("Pe cai já no Início\np = 4,84e-4 (d = 0,51)", xy=(1, pe_m[1]), xytext=(1.12, pe_m[1] + 2.6),
            arrowprops=dict(arrowstyle="->", color=COL_S1, lw=1.2), fontsize=8.5, fontweight="bold", color=COL_S1)
ax.annotate("ERN intacto no Início\np = 0,438 (n.s.)", xy=(1, ern_m[1]), xytext=(0.15, ern_m[1] - 2.6),
            arrowprops=dict(arrowstyle="->", color="#7D3C98", lw=1.2), fontsize=8.5, fontweight="bold", color="#7D3C98")
ax.annotate("S1 vs S3 pareado (n=21):\nERN cede (p = 0,025)", xy=(2, ern_m[2]), xytext=(1.18, 0.2),
            arrowprops=dict(arrowstyle="->", color="#7D3C98", lw=1.1), fontsize=8.0, color="#7D3C98")

ax.set_xticks(xs)
ax.set_xticklabels(["S1: Isolado\n(Cor→Err→Cor)", "S2: Início\n(Cor→Err→Err)", "S3: Cascata\n(Err→Err→Err)"], fontsize=9)
ax.set_ylim(-0.5, 14.5)
ax.set_ylabel("Magnitude do Potencial Cortical (µV)")
ax.set_title("B. Dissociação Temporal: Consciência (Pe) Cai Antes do Alarme (ERN)", fontsize=10.5, fontweight="bold")
ax.legend(fontsize=8.5, frameon=False, loc="upper right")
ax.grid(alpha=0.25)

# ------------------------------------------------------------------
# Panel C: External Replication (ds004883 task-ffc, 129-ch EGI, n=16)
# ------------------------------------------------------------------
ax = axes[1, 0]
sub_ffc = df_ffc.dropna(subset=["theta_cz_s1", "theta_cz_s3"]).copy()
for _, r in sub_ffc.iterrows():
    ax.plot([0, 1], [r["theta_cz_s1"], r["theta_cz_s3"]], color="gray", alpha=0.4, lw=1.1)
ax.scatter(np.zeros(len(sub_ffc)), sub_ffc["theta_cz_s1"], color=COL_S1, s=42, zorder=3)
ax.scatter(np.ones(len(sub_ffc)), sub_ffc["theta_cz_s3"], color=COL_S3, s=42, zorder=3)
m1_f, m3_f = sub_ffc["theta_cz_s1"].mean(), sub_ffc["theta_cz_s3"].mean()
ax.plot([0, 1], [m1_f, m3_f], color="black", lw=3.0, marker="D", ms=8, zorder=4)
ax.axhline(0, color="gray", ls="--", lw=0.9)
ax.set_xticks([0, 1])
ax.set_xticklabels([f"S1: Erro Corrigido\n(média = {m1_f:+.2f} dB)", f"S3: Cascata de Erros\n(média = {m3_f:+.2f} dB)"], fontsize=9.2)
ax.set_xlim(-0.35, 1.35)
ax.set_ylabel("Potência FM-Theta Cz (E129, 4–8 Hz, dB)")
ax.set_title(f"C. Replicação Externa Independente (ds004883 task-ffc, EGI 129-ch, n = {len(sub_ffc)})", fontsize=10.2, fontweight="bold")
ax.text(0.04, 0.06, "t = 3,28 | Cohen's d = +0,82\np = 0,0051 (Hardware e Lab distintos)",
        transform=ax.transAxes, fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC"))
ax.grid(axis="y", alpha=0.25)

# ------------------------------------------------------------------
# Panel D: Cross-Paradigm Synthesis (Two Pathways to Repeated Error)
# ------------------------------------------------------------------
ax = axes[1, 1]
paradigms = [
    "ds007139\n(Cadenciado, ITI=1,49s)\n32-ch BrainProducts",
    "ds004883 task-ffc\n(Cadenciado, ITI=1,63s)\n129-ch EGI",
    "ds004883 task-ffb\n(Pressão Extrema, ITI=1,12s)\n129-ch EGI",
]
# Cohen's d for FM-Theta Cz (S1 vs S3 in ds007139 & ffc; EC vs ER in ffb)
d_theta = [1.23, 0.82, 0.23]
# Behavioral RT1 acceleration effect (Cohen's d on EEG subsamples)
d_rt1 = [0.46, 0.27, 1.32]

xp = np.arange(3)
w = 0.34
b1 = ax.bar(xp - w/2, d_theta, w, color=COL_S1, alpha=0.88, edgecolor="black", lw=0.8, label="Colapso FM-Theta Cz (Cohen's d)")
b2 = ax.bar(xp + w/2, d_rt1, w, color=COL_S3, alpha=0.88, edgecolor="black", lw=0.8, label="Aceleração Motora RT1 (Cohen's d)")

tags_th = ["d=1,23***", "d=0,82**", "d=0,23 n.s."]
tags_rt = ["d=0,46***", "d=0,27 n.s.", "d=1,32***"]
for xi, v, tg in zip(xp - w/2, d_theta, tags_th):
    ax.text(xi, v + 0.04, tg, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=COL_S1)
for xi, v, tg in zip(xp + w/2, d_rt1, tags_rt):
    ax.text(xi, v + 0.04, tg, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=COL_S3)

ax.set_xticks(xp)
ax.set_xticklabels(paradigms, fontsize=8.5)
ax.set_ylim(0, 1.55)
ax.set_ylabel("Tamanho de Efeito (Cohen's d)")
ax.set_title("D. Dois Caminhos para Reincidência: Falha Neural vs. Pressão de Tempo", fontsize=10.2, fontweight="bold")
ax.legend(fontsize=8.5, frameon=False, loc="upper center")
ax.grid(axis="y", alpha=0.25)

plt.tight_layout()
out_png = os.path.join(BASE, "Fig4_Cascata_3_Estados_e_Replicacao.png")
plt.savefig(out_png, dpi=300, bbox_inches="tight")
plt.close()
print("Salva:", out_png)
