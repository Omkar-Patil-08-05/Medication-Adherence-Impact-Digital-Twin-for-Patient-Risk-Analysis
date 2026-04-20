"""
Medication Adherence Impact Digital Twin — Main Entry Point

Pipeline:
  1. Load and profile clinical patient data
  2. Select a representative patient and build all model components
  3. Run 30-day discrete-event simulation (single patient)
  4. Run Monte Carlo across 50 patients for population-level analysis
  5. Compute risk metrics and insights
  6. Generate matplotlib dashboard + interactive HTML dashboard
"""

import numpy as np
import pandas as pd

from src.patient_profile   import load_patient_profiles, get_physiology_params
from src.adherence_model   import AdherenceModel
from src.pharmacokinetics  import PKPDModel, AdverseEventModel
from src.physiology_model  import PhysiologyModel
from src.event_simulator   import PatientSimulator
from src.biogears_interface import BioGearsService
from src.risk_engine       import compute_risk_metrics, run_monte_carlo, generate_insights
from src.visualization     import plot_patient_dashboard, export_html_dashboard


def main():
    SEED     = 42
    SIM_DAYS = 30
    N_MC     = 50

    print("=" * 60)
    print("  Medication Adherence Digital Twin — Patient Risk Analysis")
    print("=" * 60)

    # ── 1. Load patient profiles ─────────────────────────────────────
    print("\n[1/5] Loading clinical data...")
    profiles = load_patient_profiles("data/clinical_data.csv")
    print(f"  Loaded {len(profiles)} hypertensive/diabetic patients")
    print(f"  Adherence risk: mean={profiles['adherence_risk'].mean():.2f}, "
          f"std={profiles['adherence_risk'].std():.2f}")

    # ── 2. Build single-patient digital twin ─────────────────────────
    print("\n[2/5] Building digital twin for representative patient...")
    rng     = np.random.default_rng(SEED)
    patient = profiles.iloc[0]

    adh_model  = AdherenceModel(float(patient["adherence_risk"]),
                                medication="antihypertensive", seed=SEED)
    physio_par = get_physiology_params(patient)
    pk_model   = PKPDModel(physio_par, seed=SEED + 1)
    phys_model = PhysiologyModel(physio_par, seed=SEED + 2)
    adv_model  = AdverseEventModel(seed=SEED + 3)
    bg_svc     = BioGearsService(mode="mock")

    print(f"  Patient: caseid={patient['caseid']}, age={patient['age']:.0f}, "
          f"HTN={patient['preop_htn']}, DM={patient['preop_dm']}")
    print(f"  Adherence probability drawn from Beta(α={adh_model.beta_alpha:.2f}, "
          f"β={adh_model.beta_beta:.2f}) → p={adh_model.p_adhere:.3f}")
    print(f"  Physiology baseline: SBP={physio_par['baseline_sbp']:.0f} mmHg, "
          f"HR={physio_par['baseline_hr']:.0f} bpm")
    print(f"  Drug clearance: {physio_par['drug_clearance']:.2f}")
    if adv_model.queue:
        print(f"  Adverse events scheduled: {[e['type'] for e in adv_model.queue]}")

    # ── 3. Run 30-day simulation ──────────────────────────────────────
    print(f"\n[3/5] Running {SIM_DAYS}-day discrete-event simulation...")
    sim = PatientSimulator(adh_model, pk_model, phys_model,
                           adv_model, bg_svc, sim_days=SIM_DAYS, seed=SEED + 5)
    result = sim.run()

    vdf       = result["vitals_df"]
    event_log = result["event_log"]
    bg_snaps  = result["bg_snapshots"]

    print(f"  Simulation complete: {len(vdf)} time steps, {len(event_log)} events")
    print(f"  Adherence rate: {result['adherence_rate']:.1%}")
    print(f"  Avg dose fraction: {result['avg_dose_frac']:.1%}")

    # ── 4. Risk metrics ───────────────────────────────────────────────
    print("\n[4/5] Computing risk metrics...")
    metrics = compute_risk_metrics(vdf, event_log)
    print(f"  Time above SBP 140 mmHg:  {metrics['tat_sbp_h']:.1f} hours")
    print(f"  Cumulative BP load:        {metrics['cum_bp_load']:.1f} mmHg·h")
    print(f"  Peak SBP:                  {metrics['peak_sbp']:.1f} mmHg at hour {metrics['peak_sbp_time_h']}")
    print(f"  BP recovery after missed:  {metrics['recovery_time_h']:.1f} hours")
    print(f"  Composite risk score:      {metrics['composite_risk']:.3f}")
    print(f"  Hypertensive crisis events:{metrics['crisis_count']}")

    # ── 5. Monte Carlo ────────────────────────────────────────────────
    print(f"\n[5/5] Running Monte Carlo simulation ({N_MC} patients)...")
    mc_df = run_monte_carlo(profiles, n_patients=N_MC, sim_days=SIM_DAYS, seed=SEED)
    print(f"  MC results: mean risk={mc_df['composite_risk'].mean():.3f}, "
          f"std={mc_df['composite_risk'].std():.3f}")

    insights = generate_insights(mc_df)
    print("\n  Key Insights:")
    for ins in insights:
        print(f"  → {ins['title']} [{ins['stat']}]")

    # ── 6. Visualize ──────────────────────────────────────────────────
    patient_info = {
        "caseid":         patient["caseid"],
        "weight":         float(patient.get("weight", 70.0)),
        "adherence_rate": result["adherence_rate"],
    }

    bg_compare = bg_svc.compare_scenarios(weight=patient_info["weight"])

    print("\n  Generating matplotlib dashboard...")
    plot_patient_dashboard(vdf, event_log, bg_snaps, mc_df, patient_info,
                           save_path="outputs/dashboard.png")

    print("  Generating interactive HTML dashboard...")
    html_path = export_html_dashboard(vdf, event_log, mc_df, insights,
                                      bg_compare, save_path="outputs/dashboard.html")

    print(f"\n  Done. Open {html_path} in a browser for the interactive dashboard.")
    print("=" * 60)


if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)
    main()
