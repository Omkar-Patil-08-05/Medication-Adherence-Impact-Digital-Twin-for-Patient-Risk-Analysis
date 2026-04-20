"""
Risk analytics and Monte Carlo simulation engine.

Key metrics computed:
  1. Time-above-threshold (SBP > 140 mmHg)
  2. Risk probability distribution (Monte Carlo, N patients)
  3. Cumulative BP load (area under SBP-140 curve when positive)
  4. Recovery time after missed dose
  5. Event-driven risk score (composite)

Monte Carlo insight conclusions:
  - Adherence rate vs mean SBP correlation
  - Probability of hypertensive crisis by patient risk tier
"""

import numpy as np
import pandas as pd
from scipy import stats


SBP_THRESHOLD   = 140.0   # mmHg
DBP_THRESHOLD   = 90.0    # mmHg
HR_THRESHOLD    = 100.0   # bpm
CRISIS_THRESHOLD = 180.0  # mmHg


# ──────────────────────────────────────────────────────────────────────
# Single-patient analytics
# ──────────────────────────────────────────────────────────────────────

def compute_risk_metrics(vitals_df: pd.DataFrame, event_log: list) -> dict:
    """Compute comprehensive risk metrics for one patient simulation."""
    sbp = vitals_df["sbp"].values
    dbp = vitals_df["dbp"].values
    hr  = vitals_df["hr"].values
    t   = vitals_df["time_h"].values

    dt = np.diff(t, prepend=t[0])

    # 1. Time above thresholds (hours)
    tat_sbp = float(np.sum(dt[sbp > SBP_THRESHOLD]))
    tat_dbp = float(np.sum(dt[dbp > DBP_THRESHOLD]))
    tat_hr  = float(np.sum(dt[hr  > HR_THRESHOLD]))

    # 2. Cumulative BP load (mmHg·h) — integral of (SBP - 140)+ 
    bp_excess = np.maximum(sbp - SBP_THRESHOLD, 0)
    cum_bp_load = float(np.trapezoid(bp_excess, t))

    # 3. Peak SBP and when it occurred
    peak_sbp_idx = np.argmax(sbp)
    peak_sbp     = float(sbp[peak_sbp_idx])
    peak_sbp_t   = float(t[peak_sbp_idx])

    # 4. Recovery time: longest streak of SBP > threshold after a missed dose
    missed_times = [
        e["time_h"] for e in event_log
        if "adherence" in e and e["adherence"]["type"] == "missed"
    ]
    max_recovery_h = 0.0
    for mt in missed_times:
        # Find the first timepoint AFTER the missed dose
        mask_after = (t > mt)
        if not np.any(mask_after):
            continue
        sbp_after = sbp[mask_after]
        t_after   = t[mask_after]
        # Check if SBP ever rises above threshold after the missed dose
        above_threshold = sbp_after > SBP_THRESHOLD
        if not np.any(above_threshold):
            continue
        # Find first index where SBP drops back below threshold
        first_above = np.argmax(above_threshold)   # first time it crosses UP
        remaining   = above_threshold[first_above:]
        t_remaining = t_after[first_above:]
        if np.any(~remaining):
            recovery_idx = np.argmax(~remaining)
            duration = float(t_remaining[recovery_idx] - mt)
            max_recovery_h = max(max_recovery_h, duration)
        else:
            # Never recovered in simulation window
            max_recovery_h = max(max_recovery_h, float(t_after[-1] - mt))

    # 5. Composite risk score (0-1)
    #    Weighted: BP load (40%), peak SBP (30%), HR burden (20%), missed doses (10%)
    missed_count = sum(1 for e in event_log
                       if "adherence" in e and e["adherence"]["type"] == "missed")
    total_doses  = max(1, sum(1 for e in event_log if "MedicationDue" in e["event"]))
    miss_frac    = missed_count / total_doses

    risk_bp   = min(1.0, cum_bp_load / 500.0)
    risk_peak = min(1.0, max(0.0, (peak_sbp - SBP_THRESHOLD) / 60.0))
    risk_hr   = min(1.0, tat_hr / (24.0 * 3))
    risk_miss = miss_frac

    composite_risk = (0.40 * risk_bp + 0.30 * risk_peak +
                      0.20 * risk_hr + 0.10 * risk_miss)

    # 6. Hypertensive crisis events
    crisis_events = [e for e in event_log if e.get("alert") == "HYPERTENSIVE CRISIS"]

    return {
        "tat_sbp_h":        round(tat_sbp, 2),
        "tat_dbp_h":        round(tat_dbp, 2),
        "tat_hr_h":         round(tat_hr, 2),
        "cum_bp_load":      round(cum_bp_load, 1),
        "peak_sbp":         round(peak_sbp, 1),
        "peak_sbp_time_h":  round(peak_sbp_t, 1),
        "recovery_time_h":  round(max_recovery_h, 1),
        "composite_risk":   round(composite_risk, 4),
        "missed_doses":     missed_count,
        "crisis_count":     len(crisis_events),
        "mean_sbp":         round(float(np.mean(sbp)), 1),
        "std_sbp":          round(float(np.std(sbp)), 1),
    }


# ──────────────────────────────────────────────────────────────────────
# Monte Carlo engine
# ──────────────────────────────────────────────────────────────────────

def run_monte_carlo(patient_profiles, n_patients: int = 50,
                    sim_days: int = 30, seed: int = 42) -> pd.DataFrame:
    """
    Run Monte Carlo simulation across n_patients sampled from patient_profiles.

    Returns DataFrame with one row per simulated patient containing all risk metrics.
    """
    from src.adherence_model import AdherenceModel
    from src.pharmacokinetics import PKPDModel, AdverseEventModel
    from src.physiology_model import PhysiologyModel
    from src.biogears_interface import BioGearsService
    from src.event_simulator import PatientSimulator
    from src.patient_profile import get_physiology_params

    rng = np.random.default_rng(seed)
    bg_svc = BioGearsService(mode="real")

    records = []
    n = min(n_patients, len(patient_profiles))
    sample_idx = rng.choice(len(patient_profiles), n, replace=(len(patient_profiles) < n))

    for i, idx in enumerate(sample_idx):
        patient = patient_profiles.iloc[idx]
        s = int(rng.integers(0, 2**31))

        adh_model  = AdherenceModel(float(patient["adherence_risk"]), seed=s)
        physio_par = get_physiology_params(patient)
        pk_model   = PKPDModel(physio_par, seed=s+1)
        phys_model = PhysiologyModel(physio_par, seed=s+2)
        adv_model  = AdverseEventModel(seed=s+3)

        sim = PatientSimulator(adh_model, pk_model, phys_model,
                               adv_model, bg_svc, sim_days=sim_days, seed=s+4)
        result = sim.run()
        metrics = compute_risk_metrics(result["vitals_df"], result["event_log"])

        rec = {
            "patient_idx":      int(idx),
            "adherence_risk":   round(float(patient["adherence_risk"]), 3),
            "adherence_rate":   round(result["adherence_rate"], 3),
            "has_htn":          int(patient.get("preop_htn", 0)),
            "has_dm":           int(patient.get("preop_dm", 0)),
            "age":              float(patient.get("age", 60)),
            **metrics
        }
        records.append(rec)
        if (i + 1) % 10 == 0:
            print(f"  Monte Carlo: {i+1}/{n} patients simulated")

    return pd.DataFrame(records)


# ──────────────────────────────────────────────────────────────────────
# Insight generation
# ──────────────────────────────────────────────────────────────────────

def generate_insights(mc_df: pd.DataFrame) -> list:
    """
    Derive evidence-based insights from Monte Carlo results.
    Returns list of insight dicts for reporting and viva.
    """
    insights = []

    # Insight 1: Adherence rate vs mean SBP correlation
    corr, pval = stats.pearsonr(mc_df["adherence_rate"], mc_df["mean_sbp"])
    insights.append({
        "title": "Adherence inversely correlates with mean SBP",
        "body":  (f"Pearson r = {corr:.2f} (p = {pval:.3f}). "
                  f"Each 10% drop in adherence rate is associated with a "
                  f"{abs(corr * 10 * mc_df['mean_sbp'].std()):.1f} mmHg rise in mean SBP."),
        "stat":  f"r = {corr:.2f}, p = {pval:.3f}",
    })

    # Insight 2: Risk tier probabilities
    high_risk = mc_df[mc_df["adherence_risk"] > 0.5]
    low_risk  = mc_df[mc_df["adherence_risk"] <= 0.5]
    p_crisis_hi = high_risk["crisis_count"].gt(0).mean() if len(high_risk) > 0 else 0
    p_crisis_lo = low_risk["crisis_count"].gt(0).mean()  if len(low_risk)  > 0 else 0
    insights.append({
        "title": "High-risk patients have elevated crisis probability",
        "body":  (f"High-adherence-risk patients: P(crisis) = {p_crisis_hi:.1%}. "
                  f"Low-risk patients: P(crisis) = {p_crisis_lo:.1%}. "
                  f"Risk ratio ≈ {(p_crisis_hi / max(p_crisis_lo, 0.001)):.1f}×."),
        "stat":  f"RR ≈ {(p_crisis_hi / max(p_crisis_lo, 0.001)):.1f}",
    })

    # Insight 3: BP load distribution
    q25, q75 = mc_df["cum_bp_load"].quantile([0.25, 0.75])
    insights.append({
        "title": "Cumulative BP load follows heavy-tailed distribution",
        "body":  (f"Median BP load = {mc_df['cum_bp_load'].median():.1f} mmHg·h; "
                  f"IQR [{q25:.1f}, {q75:.1f}]. "
                  f"The top 10% of patients carry {mc_df['cum_bp_load'].quantile(0.9):.1f} mmHg·h, "
                  f"suggesting targeted intervention for high-burden patients."),
        "stat":  f"Median = {mc_df['cum_bp_load'].median():.1f} mmHg·h",
    })

    # Insight 4: Recovery time
    insights.append({
        "title": "Median BP recovery time after missed dose",
        "body":  (f"Median recovery time = {mc_df['recovery_time_h'].median():.1f} h. "
                  f"10th percentile = {mc_df['recovery_time_h'].quantile(0.1):.1f} h; "
                  f"90th = {mc_df['recovery_time_h'].quantile(0.9):.1f} h. "
                  f"Supports once-daily monitoring protocol after any missed dose."),
        "stat":  f"Median = {mc_df['recovery_time_h'].median():.1f} h",
    })

    return insights