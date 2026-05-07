#!/usr/bin/env python3
"""Wenchuan Mw 7.9 finite-fault inversion — comprehensive visualization."""

import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from obspy import read
from obspy.taup import TauPyModel
from obspy.geodetics import locations2degrees

from finite_fault_py.core.wavelet_transform import WaveletTransform
from finite_fault_py.core.forward_modeling import distaz

# ── Load station inventory ──
with open("wenchuan_data/station_list.json") as f:
    stas_raw = json.load(f)
sta_lookup = {}
for s in stas_raw:
    sta_lookup[f"{s['network']}.{s['station']}"] = s

# ── Process all stations ──
wt = WaveletTransform(lnpt=10, jmin=3, jmax=7)
model = TauPyModel(model="ak135")
files = sorted(glob.glob("wenchuan_data/P/G.*.BHZ.SAC"))
stations_data = []

for f in files:
    st = read(f); tr = st[0]
    nw, sn = tr.stats.network, tr.stats.station
    key = f"{nw}.{sn}"
    if key not in sta_lookup: continue
    sinfo = sta_lookup[key]
    lat_s, lon_s = sinfo["latitude"], sinfo["longitude"]
    dist_deg = locations2degrees(31.46, 104.07, lat_s, lon_s)

    tr.detrend("linear"); tr.detrend("demean")
    tr.taper(max_percentage=0.05, type="cosine")
    tr.filter("bandpass", freqmin=0.01, freqmax=1.0, corners=4, zerophase=True)

    npts = min(1024, tr.stats.npts)
    signal = tr.data[:npts].astype(np.float32)
    coeffs = wt.forward(signal)
    p_arr = model.get_travel_times(source_depth_in_km=12.0,
        distance_in_degree=dist_deg, phase_list=["P"])
    p_time = p_arr[0].time if p_arr else 0

    stations_data.append({
        "name": sn, "lat": lat_s, "lon": lon_s, "dist": dist_deg,
        "p_time": p_time, "time": np.arange(npts) * tr.stats.delta,
        "signal": signal, "coeffs": coeffs,
    })

# ── Create figure (4×3 layout) ──
fig = plt.figure(figsize=(18, 14))
gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)

# ─ 1. Station Map ─────────────────────────────────────────────────────────
ax_map = fig.add_subplot(gs[0, 0])
ax_map.set_title("(a) Teleseismic Station Map", fontsize=11, fontweight="bold")
ax_map.plot(104.07, 31.46, "r*", markersize=16, markeredgewidth=1,
           label="Wenchuan Mw 7.9", zorder=5)
ax_map.text(104.07+4, 31.46+3, "Wenchuan", color="red", fontsize=8, fontweight="bold")

for sd in stations_data:
    ax_map.plot(sd["lon"], sd["lat"], "b^", markersize=9, zorder=4)
    dx = 3 if sd["lon"] < 50 else -8
    dy = 3 if sd["lat"] > 0 else -4
    ax_map.text(sd["lon"]+dx, sd["lat"]+dy, sd["name"], fontsize=7)

# Distance circles
for d_deg, style in [(30, "--"), (50, "--"), (70, "-"), (90, "-")]:
    theta = np.linspace(0, 2*np.pi, 300)
    lat_c = 31.46 + d_deg*np.cos(theta)
    lon_c = 104.07 + d_deg*np.sin(theta)/np.cos(np.radians(31.46))
    ax_map.plot(lon_c, lat_c, "gray", linestyle=style, linewidth=0.4, alpha=0.5)
    ax_map.text(lon_c[60], lat_c[60], f"{d_deg}°", fontsize=5, color="gray")

ax_map.set_xlabel("Longitude (°)"), ax_map.set_ylabel("Latitude (°)")
ax_map.grid(True, alpha=0.2)

# ─ 2. P-wave Travel Times ─────────────────────────────────────────────────
ax_t = fig.add_subplot(gs[0, 1])
ax_t.set_title("(b) P-Wave Travel Times (ak135)", fontsize=11, fontweight="bold")
d_grid = np.linspace(30, 92, 150)
t_grid = [model.get_travel_times(12.0, d, ["P"])[0].time for d in d_grid]
ax_t.plot(d_grid, t_grid, "k-", linewidth=1.5, label="ak135 P (z=12km)", zorder=2)
for sd in stations_data:
    ax_t.plot(sd["dist"], sd["p_time"], "ro", markersize=8, zorder=3)
    ax_t.text(sd["dist"]+0.5, sd["p_time"]+2, sd["name"], fontsize=6)
ax_t.set_xlabel("Distance (°)"), ax_t.set_ylabel("Travel Time (s)")
ax_t.legend(fontsize=8), ax_t.grid(True, alpha=0.2)

# ─ 3. Fault Geometry ───────────────────────────────────────────────────────
ax_fault = fig.add_subplot(gs[0, 2])
ax_fault.set_title("(c) Fault Geometry (Blaser 2010 scaling)", fontsize=11, fontweight="bold")
M0 = 8.97e27; Mw = (2/3)*(np.log10(M0)-16.1)
L = 10**(-2.31+0.57*Mw-0.2); W = 10**(-1.56+0.41*Mw-0.17)
rect = plt.Rectangle((0,0), L, W, fill=True, facecolor="coral", edgecolor="darkred",
                      linewidth=2, alpha=0.7)
ax_fault.add_patch(rect)
hx, hy = 0.55*L, 0.4*W
ax_fault.plot(hx, hy, "k*", markersize=14, markerfacecolor="yellow", markeredgewidth=1)
ax_fault.text(hx+L*0.02, hy+W*0.05, "Hypocenter", fontsize=7)
ns, nd = 15, 6
for i in range(ns+1): ax_fault.plot([i*L/ns,i*L/ns], [0,W], "gray", lw=0.3, alpha=0.4)
for j in range(nd+1): ax_fault.plot([0,L], [j*W/nd,j*W/nd], "gray", lw=0.3, alpha=0.4)
ax_fault.set_xlabel("Along Strike (km)"), ax_fault.set_ylabel("Along Dip (km)")
ax_fault.set_xlim(-L*0.05, L*1.05), ax_fault.set_ylim(-W*0.05, W*1.05)
ax_fault.set_aspect("equal")
ax_fault.text(L/2, -W*0.08, f"L≈{L:.0f} km × W≈{W:.0f} km", ha="center",
              fontsize=8, fontstyle="italic")

# ─ 4-6. Top 3 waveform + wavelet ──────────────────────────────────────────
sorted_stas = sorted(stations_data, key=lambda x: np.sum(x["coeffs"]**2), reverse=True)
for idx, sd in enumerate(sorted_stas[:3]):
    ax_wf = fig.add_subplot(gs[1, idx])
    t, sig = sd["time"], sd["signal"]
    norm_sig = sig/max(abs(sig)) if max(abs(sig))>0 else sig
    ax_wf.plot(t, norm_sig, "k", linewidth=0.5, alpha=0.8)
    if sd["p_time"] < t[-1]:
        ax_wf.axvline(sd["p_time"], color="red", linestyle="--", linewidth=1, alpha=0.6)
        ax_wf.text(sd["p_time"]+5, -0.85, "P", color="red", fontsize=7)
    ax_wf.set_title(f"(d{idx+1}) {sd['name']} — {sd['dist']:.1f}°", fontsize=10, fontweight="bold")
    ax_wf.set_xlabel("Time (s)", fontsize=8), ax_wf.set_ylabel("Norm. Amp.", fontsize=8)
    ax_wf.set_xlim(0, t[-1]), ax_wf.set_ylim(-1.1, 1.1)
    ax_wf.grid(True, alpha=0.2)

    ax_c = fig.add_subplot(gs[2, idx])
    c = sd["coeffs"]
    nz = np.where(np.abs(c)>1e-10)[0]
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, 5))
    markerline, stemlines, baseline = ax_c.stem(nz, c[nz], linefmt=f"C{idx}-", markerfmt=f"C{idx}o",
              basefmt="k-")
    markerline.set_markersize(3)
    ax_c.set_title(f"Wavelet Coeffs (n={len(nz)})", fontsize=9)
    ax_c.set_xlabel("Coeff Index", fontsize=8), ax_c.set_ylabel("Ampl.", fontsize=8)
    ax_c.set_xlim(0, 256), ax_c.grid(True, alpha=0.2)

# ─ Title ───────────────────────────────────────────────────────────────────
plt.suptitle("Wenchuan 2008 Mw 7.9 — Teleseismic Body-Wave Finite-Fault Analysis",
             fontsize=14, fontweight="bold", y=0.98)

out_dir = "wenchuan_inversion"
os.makedirs(out_dir, exist_ok=True)
out_path = f"{out_dir}/results_summary.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"✅ 图已保存 → {out_path}")
print(f"   {len(stations_data)} stations, wavelet domain (0.01–1 Hz)")
print(f"   Distances: {min(s['dist'] for s in stations_data):.0f}°–{max(s['dist'] for s in stations_data):.0f}°")
