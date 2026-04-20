"""
Visualization module.
Produces:
  1. Matplotlib dashboard (4-panel: vitals, risk, adherence, BioGears comparison)
  2. Interactive HTML dashboard (Chart.js + patient body SVG)
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec


# ──────────────────────────────────────────────────────────────────────
# Matplotlib dashboard
# ──────────────────────────────────────────────────────────────────────

def plot_patient_dashboard(vitals_df: pd.DataFrame, event_log: list,
                           bg_snapshots: list, mc_df: pd.DataFrame,
                           patient_info: dict, save_path: str = None):
    """4-panel matplotlib dashboard."""
    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor("#f8f9fa")
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    t = vitals_df["time_h"].values / 24.0   # convert to days

    # ── Panel 1: Vitals time-series with event markers ─────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(t, vitals_df["sbp"], color="#E24B4A", lw=1.5, label="SBP (mmHg)")
    ax1.plot(t, vitals_df["dbp"], color="#378ADD", lw=1.2, label="DBP (mmHg)", alpha=0.8)
    ax1.axhline(140, color="#E24B4A", ls="--", lw=0.8, alpha=0.5, label="SBP threshold")
    ax1.axhline(90,  color="#378ADD", ls="--", lw=0.8, alpha=0.5, label="DBP threshold")

    # Mark missed-dose events
    for ev in event_log:
        if "adherence" in ev and ev["adherence"]["type"] == "missed":
            ax1.axvline(ev["time_h"] / 24.0, color="#BA7517", alpha=0.4, lw=1.0)

    ax1.set_title("Blood Pressure Over 30 Days", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Day"); ax1.set_ylabel("mmHg")
    ax1.legend(fontsize=8, ncol=2)
    ax1.grid(True, alpha=0.3)
    ax1.set_facecolor("#ffffff")

    # ── Panel 2: Heart rate + drug concentration ────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    color_hr   = "#1D9E75"
    color_conc = "#7F77DD"
    ln1 = ax2.plot(t, vitals_df["hr"],  color=color_hr,   lw=1.5, label="Heart Rate (bpm)")
    ax2r = ax2.twinx()
    ln2 = ax2r.plot(t, vitals_df["drug_conc"], color=color_conc, lw=1.2,
                    ls="--", label="Drug conc. (ng/mL)")
    ax2.set_title("Heart Rate & Drug Concentration", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Day"); ax2.set_ylabel("HR (bpm)", color=color_hr)
    ax2r.set_ylabel("Concentration (ng/mL)", color=color_conc)
    lns = ln1 + ln2
    ax2.legend(lns, [l.get_label() for l in lns], fontsize=8)
    ax2.grid(True, alpha=0.3)
    ax2.set_facecolor("#ffffff")

    # ── Panel 3: Monte Carlo risk distribution ──────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(mc_df["composite_risk"], bins=15, color="#7F77DD",
             edgecolor="white", linewidth=0.5, alpha=0.8)
    ax3.axvline(mc_df["composite_risk"].mean(), color="#E24B4A",
                ls="--", lw=1.5, label=f"Mean={mc_df['composite_risk'].mean():.2f}")
    ax3.set_title("Monte Carlo: Risk Score Distribution", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Composite Risk Score"); ax3.set_ylabel("Patient count")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3, axis="y")
    ax3.set_facecolor("#ffffff")

    # ── Panel 4: BioGears scenario comparison ───────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    scenarios = ["baseline", "htn_treated", "htn_missed", "adverse_oedema"]
    labels    = ["Baseline", "Treated", "Missed dose", "Adverse Rx"]
    colors    = ["#888780", "#1D9E75", "#E24B4A", "#BA7517"]

    if bg_snapshots:
        sbp_vals = [bg_snapshots[0].get("SystolicArterialPressure", 120)] if bg_snapshots else [120]
    else:
        sbp_vals = [120, 106, 132, 124]   # fallback mock values

    from src.biogears_interface import BioGearsService
    bg_svc = BioGearsService(mode="real")
    comp   = bg_svc.compare_scenarios(weight=patient_info.get("weight", 70.0))
    sbp_bg = [comp[s]["SystolicArterialPressure"] for s in scenarios]
    hr_bg  = [comp[s]["HeartRate"] for s in scenarios]

    x = np.arange(len(scenarios))
    w = 0.35
    bars1 = ax4.bar(x - w/2, sbp_bg, w, label="SBP (mmHg)",
                    color=[c+"cc" for c in colors], edgecolor="white")
    bars2 = ax4.bar(x + w/2, hr_bg,  w, label="HR (bpm)",
                    color=colors, edgecolor="white", alpha=0.6)
    ax4.set_xticks(x); ax4.set_xticklabels(labels, fontsize=8)
    ax4.set_title("BioGears Scenario Comparison", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Value"); ax4.legend(fontsize=8)
    ax4.axhline(140, color="#E24B4A", ls="--", lw=0.8, alpha=0.5)
    ax4.grid(True, alpha=0.3, axis="y")
    ax4.set_facecolor("#ffffff")

    fig.suptitle(
        f"Medication Adherence Digital Twin — Patient {patient_info.get('caseid', 'N/A')} | "
        f"Adherence Rate: {patient_info.get('adherence_rate', 0.0):.1%}",
        fontsize=13, fontweight="bold", y=1.01
    )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualization] Dashboard saved to {save_path}")
    plt.close("all")


# ──────────────────────────────────────────────────────────────────────
# Interactive HTML dashboard
# ──────────────────────────────────────────────────────────────────────

def export_html_dashboard(vitals_df: pd.DataFrame, event_log: list,
                          mc_df: pd.DataFrame, insights: list,
                          bg_compare: dict, save_path: str = "dashboard.html"):
    """Generate a self-contained interactive HTML dashboard."""

    # Downsample vitals to every 4 hours for the chart
    step = 4
    vdf  = vitals_df.iloc[::step].reset_index(drop=True)
    t_labels = [f"Day {int(r['time_h']//24)}:{int(r['time_h']%24):02d}"
                for _, r in vdf.iterrows()]

    missed_days = sorted(set(
        int(e["time_h"] / 24.0)
        for e in event_log
        if "adherence" in e and e["adherence"]["type"] == "missed"
    ))
    crisis_times = [round(e["time_h"] / 24.0, 1) for e in event_log
                    if e.get("alert") == "HYPERTENSIVE CRISIS"]

    sbp_vals  = vdf["sbp"].round(1).tolist()
    dbp_vals  = vdf["dbp"].round(1).tolist()
    hr_vals   = vdf["hr"].round(1).tolist()
    bg_vals   = vdf["bg"].round(1).tolist()
    conc_vals = vdf["drug_conc"].round(3).tolist()

    mc_risk   = mc_df["composite_risk"].round(3).tolist()
    mc_adh    = mc_df["adherence_rate"].round(3).tolist()
    mc_sbp    = mc_df["mean_sbp"].round(1).tolist()

    bg_scenarios = list(bg_compare.keys())
    bg_sbp_vals  = [round(bg_compare[s]["SystolicArterialPressure"], 1) for s in bg_scenarios]
    bg_hr_vals   = [round(bg_compare[s]["HeartRate"], 1) for s in bg_scenarios]

    insight_html = "".join(
        f'<div class="insight-card"><div class="insight-title">{ins["title"]}</div>'
        f'<div class="insight-body">{ins["body"]}</div>'
        f'<div class="insight-stat">{ins["stat"]}</div></div>'
        for ins in insights
    )

    # Pre-compute BioGears values as Python vars (cannot compute inside f-string)
    bg_mode       = bg_compare.get("baseline", {}).get("mode", "mock")
    bg_sbp_missed = float(bg_compare.get("htn_missed",  {}).get("SystolicArterialPressure", 120))
    bg_hr_adverse = float(bg_compare.get("adverse_oedema", {}).get("HeartRate", 72))
    bg_missed_sbp_rounded = round(bg_sbp_missed, 1)
    bg_badge_fill  = "#0F6E56" if bg_mode == "real" else "#1a1d27"
    bg_badge_text  = "BioGears: REAL" if bg_mode == "real" else "BioGears: mock"
    kidney_color   = "#e24b4a" if bg_sbp_missed > 125 else "#BA7517" if bg_sbp_missed > 118 else "#1D9E75"
    bg_hr_adv_str  = str(round(bg_hr_adverse, 1))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Medication Adherence Digital Twin Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:system-ui,sans-serif;background:#0f1117;color:#e2e8f0;line-height:1.5}}
header{{background:#1a1d27;padding:16px 24px;border-bottom:1px solid #2d3148;
        display:flex;align-items:center;justify-content:space-between}}
header h1{{font-size:18px;font-weight:600;color:#a5b4fc}}
.badge{{font-size:11px;padding:3px 8px;border-radius:12px;background:#2d3148;color:#94a3b8}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:20px}}
.card{{background:#1a1d27;border:1px solid #2d3148;border-radius:10px;padding:16px}}
.card h3{{font-size:13px;font-weight:500;color:#94a3b8;margin-bottom:12px}}
.chart-wrap{{position:relative;height:200px}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;padding:0 20px}}
.metric{{background:#1a1d27;border:1px solid #2d3148;border-radius:8px;padding:12px;text-align:center}}
.metric .val{{font-size:22px;font-weight:600;color:#a5b4fc}}
.metric .lbl{{font-size:11px;color:#64748b;margin-top:3px}}
.patient-body{{position:relative;width:220px;margin:0 auto}}
.patient-body svg{{width:100%}}
@keyframes pulse{{0%,100%{{opacity:1;transform:scale(1)}}50%{{opacity:0.7;transform:scale(1.15)}}}}
@keyframes pulse-slow{{0%,100%{{opacity:0.9}}50%{{opacity:0.5}}}}
.heart-beat{{animation:pulse 1.2s ease-in-out infinite;transform-origin:7px 7px}}
.heart-beat-slow{{animation:pulse-slow 2s ease-in-out infinite;transform-origin:7px 7px}}
.color-legend{{display:flex;justify-content:center;gap:12px;margin-top:8px;font-size:10px;color:#64748b}}
.legend-dot{{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:3px;vertical-align:middle}}
.insight-card{{background:#1a1d27;border-left:3px solid #7F77DD;border-radius:0 8px 8px 0;
               padding:12px 14px;margin-bottom:10px}}
.insight-title{{font-size:13px;font-weight:500;color:#a5b4fc;margin-bottom:4px}}
.insight-body{{font-size:12px;color:#94a3b8;line-height:1.5}}
.insight-stat{{font-size:11px;color:#64748b;margin-top:4px;font-family:monospace}}
.full{{grid-column:1/-1}}
.alert-badge{{background:#3d1515;color:#f87171;font-size:11px;padding:2px 6px;
              border-radius:4px;margin-left:6px}}
</style>
</head>
<body>
<header>
  <h1>Medication Adherence Digital Twin</h1>
  <div style="display:flex;gap:8px">
    <span class="badge">30-day simulation</span>
    <span class="badge">Monte Carlo: {len(mc_df)} patients</span>
    {"<span class='alert-badge'>⚠ " + str(len(crisis_times)) + " crisis events</span>" if crisis_times else ""}
  </div>
</header>

<div class="metrics" style="margin-top:16px">
  <div class="metric"><div class="val">{mc_df['mean_sbp'].mean():.0f}</div><div class="lbl">Mean SBP (mmHg)</div></div>
  <div class="metric"><div class="val">{mc_df['adherence_rate'].mean():.0%}</div><div class="lbl">Mean adherence</div></div>
  <div class="metric"><div class="val">{mc_df['composite_risk'].mean():.2f}</div><div class="lbl">Avg risk score</div></div>
  <div class="metric"><div class="val">{mc_df['recovery_time_h'].median():.0f}h</div><div class="lbl">Median BP recovery</div></div>
</div>

<div class="grid">
  <!-- Blood pressure time series -->
  <div class="card">
    <h3>Blood Pressure — 30-day trace <span style="font-size:11px;color:#64748b">(gold bars = missed doses)</span></h3>
    <div class="chart-wrap"><canvas id="bpChart"></canvas></div>
  </div>

  <!-- BioGears scenario comparison -->
  <div class="card">
    <h3>BioGears Scenario Comparison</h3>
    <div class="chart-wrap"><canvas id="bgChart"></canvas></div>
  </div>

  <!-- HR + drug concentration -->
  <div class="card">
    <h3>Heart Rate &amp; Drug Concentration</h3>
    <div class="chart-wrap"><canvas id="hrChart"></canvas></div>
  </div>

  <!-- Monte Carlo scatter -->
  <div class="card">
    <h3>Monte Carlo — Adherence vs Mean SBP</h3>
    <div class="chart-wrap"><canvas id="mcChart"></canvas></div>
  </div>

  <!-- Risk distribution -->
  <div class="card">
    <h3>Monte Carlo — Risk Score Distribution</h3>
    <div class="chart-wrap"><canvas id="riskHist"></canvas></div>
  </div>

  <!-- 2D patient body -->
  <div class="card">
    <h3>Patient Digital Twin — State Map</h3>
    <div class="patient-body">
      <svg viewBox="0 0 140 280" xmlns="http://www.w3.org/2000/svg">
        <!-- Head -->
        <circle cx="70" cy="28" r="22" fill="#2d3148" stroke="#4a5180" stroke-width="1.5"/>
        <!-- Neck -->
        <rect x="63" y="48" width="14" height="12" fill="#2d3148"/>
        <!-- Body torso -->
        <rect x="35" y="58" width="70" height="90" rx="10" fill="#1f2235" stroke="#4a5180" stroke-width="1.5"/>

        <!-- HEART — color from BioGears htn_missed SBP vs baseline -->
        <!-- BioGears mode badge -->
        <rect x="25" y="50" width="90" height="12" rx="4"
              fill="{bg_badge_fill}"
              opacity="0.8"/>
        <text x="70" y="59" text-anchor="middle" fill="white" font-size="5.5" font-weight="bold">
          {bg_badge_text}
        </text>

        <g transform="translate(65,68)"
           class="{('heart-beat' if len(crisis_times) > 0 else 'heart-beat-slow' if mc_df['composite_risk'].mean() > 0.5 else '')}">
          <path d="M9,4 C7,-1 0,-1 0,4 C0,9 9,16 9,16 C9,16 18,9 18,4 C18,-1 11,-1 9,4 Z"
                fill="{('#e24b4a' if len(crisis_times) > 0 else '#BA7517' if mc_df['composite_risk'].mean() > 0.5 else '#378add')}"
                opacity="0.95"/>
        </g>
        <!-- BioGears HR from adverse scenario shown near heart -->
        <text x="70" y="92" text-anchor="middle" fill="#64748b" font-size="5">
          HR {bg_hr_adv_str} bpm
        </text>

        <!-- KIDNEYS — color from BioGears missed-dose SBP -->
        <ellipse cx="53" cy="115" rx="7" ry="10"
                 fill="{kidney_color}"
                 opacity="0.85"/>
        <ellipse cx="87" cy="115" rx="7" ry="10"
                 fill="{kidney_color}"
                 opacity="0.85"/>
        <text x="70" y="132" text-anchor="middle" fill="#64748b" font-size="5.5">Kidneys</text>
        <!-- BioGears SBP from missed scenario -->
        <text x="70" y="141" text-anchor="middle" fill="#94a3b8" font-size="5">
          Missed SBP: {bg_missed_sbp_rounded}
        </text>

        <!-- BP reading from simulation -->
        <text x="70" y="152" text-anchor="middle" fill="#a5b4fc" font-size="7" font-weight="bold">BP (sim)</text>
        <text x="70" y="162" text-anchor="middle" fill="#e2e8f0" font-size="7.5" font-weight="bold">{round(float(vdf['sbp'].mean()),0):.0f}/{round(float(vdf['dbp'].mean()),0):.0f}</text>

        <!-- Arms -->
        <rect x="10" y="60" width="22" height="14" rx="7" fill="#1f2235" stroke="#4a5180" stroke-width="1"/>
        <rect x="108" y="60" width="22" height="14" rx="7" fill="#1f2235" stroke="#4a5180" stroke-width="1"/>

        <!-- Legs -->
        <rect x="38" y="150" width="24" height="100" rx="8" fill="#1f2235" stroke="#4a5180" stroke-width="1.5"/>
        <rect x="78" y="150" width="24" height="100" rx="8" fill="#1f2235" stroke="#4a5180" stroke-width="1.5"/>

        <!-- LEFT BAR — Adherence (green/amber/red) -->
        <rect x="0" y="58" width="8" height="90" rx="4" fill="#1a1d27" stroke="#2d3148" stroke-width="0.5"/>
        <rect x="0" y="58" width="8"
              height="{round(90 * min(mc_df['adherence_rate'].mean(), 1.0), 1)}"
              rx="4"
              fill="{('#1D9E75' if mc_df['adherence_rate'].mean() > 0.75 else '#BA7517' if mc_df['adherence_rate'].mean() > 0.5 else '#e24b4a')}"/>
        <text x="4" y="100" text-anchor="middle" fill="white" font-size="5.5"
              transform="rotate(-90 4 100)">Adherence</text>
        <text x="4" y="155" text-anchor="middle" fill="#94a3b8" font-size="6">{mc_df['adherence_rate'].mean():.0%}</text>

        <!-- RIGHT BAR — Risk (green/amber/red) -->
        <rect x="132" y="58" width="8" height="90" rx="4" fill="#1a1d27" stroke="#2d3148" stroke-width="0.5"/>
        <rect x="132" y="58" width="8"
              height="{round(90 * min(mc_df['composite_risk'].mean(), 1.0), 1)}"
              rx="4"
              fill="{('#1D9E75' if mc_df['composite_risk'].mean() < 0.3 else '#BA7517' if mc_df['composite_risk'].mean() < 0.6 else '#e24b4a')}"/>
        <text x="136" y="100" text-anchor="middle" fill="white" font-size="5.5"
              transform="rotate(90 136 100)">Risk</text>
        <text x="136" y="155" text-anchor="middle" fill="#94a3b8" font-size="6">{mc_df['composite_risk'].mean():.2f}</text>

        <!-- Status label at bottom -->
        <text x="70" y="260" text-anchor="middle"
              fill="{('#e24b4a' if len(crisis_times) > 0 else '#BA7517' if mc_df['composite_risk'].mean() > 0.5 else '#1D9E75')}"
              font-size="8" font-weight="bold">
          {('⚠ CRISIS DETECTED' if len(crisis_times) > 0 else 'MODERATE RISK' if mc_df['composite_risk'].mean() > 0.5 else 'STABLE')}
        </text>
      </svg>
      <div class="color-legend">
        <span><span class="legend-dot" style="background:#1D9E75"></span>Low / Good</span>
        <span><span class="legend-dot" style="background:#BA7517"></span>Moderate</span>
        <span><span class="legend-dot" style="background:#e24b4a"></span>High / Crisis</span>
      </div>
    </div>
  </div>

  <!-- Insights full width -->
  <div class="card full">
    <h3>Analytics Insights</h3>
    {insight_html}
  </div>
</div>

<script>
const t = {json.dumps(t_labels)};
const sbp = {json.dumps(sbp_vals)};
const dbp = {json.dumps(dbp_vals)};
const hr = {json.dumps(hr_vals)};
const conc = {json.dumps(conc_vals)};
const missedDays = {json.dumps(missed_days)};
const mcRisk = {json.dumps(mc_risk)};
const mcAdh = {json.dumps(mc_adh)};
const mcSbp = {json.dumps(mc_sbp)};
const bgScen = {json.dumps(bg_scenarios)};
const bgSbp = {json.dumps(bg_sbp_vals)};
const bgHr = {json.dumps(bg_hr_vals)};

// BP Chart
new Chart(document.getElementById('bpChart'), {{
  type:'line',
  data: {{labels:t,
    datasets:[
      {{label:'SBP',data:sbp,borderColor:'#E24B4A',borderWidth:1.5,pointRadius:0,tension:0.3}},
      {{label:'DBP',data:dbp,borderColor:'#378ADD',borderWidth:1.2,pointRadius:0,tension:0.3}},
      {{label:'SBP threshold',data:Array(t.length).fill(140),borderColor:'#E24B4A',
        borderWidth:0.8,borderDash:[4,4],pointRadius:0}}
    ]
  }},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{labels:{{color:'#94a3b8',font:{{size:11}}}}}}}},
    scales:{{x:{{ticks:{{color:'#64748b',maxTicksLimit:8,font:{{size:10}}}},
               grid:{{color:'#1e2130'}}}},
             y:{{ticks:{{color:'#64748b',font:{{size:10}}}},
               grid:{{color:'#1e2130'}}}}}}
  }}
}});

// BioGears comparison
new Chart(document.getElementById('bgChart'), {{
  type:'bar',
  data:{{labels:bgScen,
    datasets:[
      {{label:'SBP (mmHg)',data:bgSbp,backgroundColor:['#44556688','#1D9E7588','#E24B4A88','#BA751788']}},
      {{label:'HR (bpm)',  data:bgHr, backgroundColor:['#445566','#1D9E75','#E24B4A','#BA7517']}}
    ]
  }},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{labels:{{color:'#94a3b8',font:{{size:11}}}}}}}},
    scales:{{x:{{ticks:{{color:'#64748b',font:{{size:10}}}},grid:{{color:'#1e2130'}}}},
             y:{{ticks:{{color:'#64748b',font:{{size:10}}}},grid:{{color:'#1e2130'}}}}}}
  }}
}});

// HR + Concentration
new Chart(document.getElementById('hrChart'), {{
  type:'line',
  data:{{labels:t,
    datasets:[
      {{label:'HR (bpm)',data:hr,borderColor:'#1D9E75',borderWidth:1.5,pointRadius:0,yAxisID:'y1'}},
      {{label:'Drug conc (ng/mL)',data:conc,borderColor:'#7F77DD',borderWidth:1.2,
        borderDash:[4,4],pointRadius:0,yAxisID:'y2'}}
    ]
  }},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{labels:{{color:'#94a3b8',font:{{size:11}}}}}}}},
    scales:{{x:{{ticks:{{color:'#64748b',maxTicksLimit:8,font:{{size:10}}}},grid:{{color:'#1e2130'}}}},
             y1:{{position:'left',ticks:{{color:'#64748b',font:{{size:10}}}},grid:{{color:'#1e2130'}}}},
             y2:{{position:'right',ticks:{{color:'#7F77DD',font:{{size:10}}}},
                  grid:{{drawOnChartArea:false}}}}}}
  }}
}});

// MC Scatter
new Chart(document.getElementById('mcChart'), {{
  type:'scatter',
  data:{{datasets:[{{
    label:'Patients',
    data:mcAdh.map((a,i)=>{{return{{x:a,y:mcSbp[i]}}}}) ,
    backgroundColor:'#7F77DDaa',pointRadius:4
  }}]}},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{labels:{{color:'#94a3b8',font:{{size:11}}}}}}}},
    scales:{{
      x:{{title:{{display:true,text:'Adherence rate',color:'#64748b',font:{{size:11}}}},
          ticks:{{color:'#64748b',font:{{size:10}}}},grid:{{color:'#1e2130'}}}},
      y:{{title:{{display:true,text:'Mean SBP (mmHg)',color:'#64748b',font:{{size:11}}}},
          ticks:{{color:'#64748b',font:{{size:10}}}},grid:{{color:'#1e2130'}}}}
    }}
  }}
}});

// Risk histogram
const bins = 10, mn=Math.min(...mcRisk), mx=Math.max(...mcRisk);
const w=(mx-mn)/bins;
const counts=Array(bins).fill(0);
const blbls=[];
for(let i=0;i<bins;i++) blbls.push((mn+i*w).toFixed(2));
mcRisk.forEach(v=>{{const bi=Math.min(Math.floor((v-mn)/w),bins-1);counts[bi]++;}});
new Chart(document.getElementById('riskHist'), {{
  type:'bar',
  data:{{labels:blbls,
    datasets:[{{label:'Patients',data:counts,backgroundColor:'#7F77DD88',borderColor:'#7F77DD',borderWidth:1}}]
  }},
  options:{{responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:false}}}},
    scales:{{x:{{title:{{display:true,text:'Risk score',color:'#64748b',font:{{size:11}}}},
                 ticks:{{color:'#64748b',font:{{size:10}}}},grid:{{color:'#1e2130'}}}},
             y:{{ticks:{{color:'#64748b',font:{{size:10}}}},grid:{{color:'#1e2130'}}}}}}
  }}
}});
</script>
</body>
</html>"""

    with open(save_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[Visualization] Interactive HTML dashboard saved to {save_path}")
    return save_path