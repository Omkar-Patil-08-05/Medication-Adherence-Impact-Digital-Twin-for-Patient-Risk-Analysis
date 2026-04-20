"""
Interactive Medication Adherence Digital Twin
Run: python run.py
"""

import os
import sys
import pandas as pd
import numpy as np

from src.patient_profile   import load_patient_profiles, get_physiology_params
from src.adherence_model   import AdherenceModel
from src.pharmacokinetics  import PKPDModel, AdverseEventModel
from src.physiology_model  import PhysiologyModel
from src.event_simulator   import PatientSimulator
from src.biogears_interface import BioGearsService
from src.risk_engine       import compute_risk_metrics, run_monte_carlo, generate_insights
from src.visualization     import plot_patient_dashboard, export_html_dashboard


# ── Helpers ────────────────────────────────────────────────────────────

def clear():
    os.system("cls" if os.name == "nt" else "clear")

def banner():
    print("=" * 60)
    print("   Medication Adherence Digital Twin — Patient Simulator")
    print("=" * 60)

def ask(prompt, default=None):
    val = input(prompt).strip()
    return val if val else default

def ask_float(prompt, default):
    try:
        return float(ask(prompt, str(default)))
    except ValueError:
        print(f"  Invalid input, using default: {default}")
        return default

def ask_int(prompt, default):
    try:
        return int(ask(prompt, str(default)))
    except ValueError:
        print(f"  Invalid input, using default: {default}")
        return default

def ask_yn(prompt):
    v = ask(prompt + " (y/n): ", "n").lower()
    return v == "y"


# ── Patient selection ──────────────────────────────────────────────────

def select_patient_menu(profiles: pd.DataFrame) -> dict:
    """Return a patient dict either from dataset or entered manually."""

    print("\nHow do you want to select a patient?\n")
    print("  [1] Search dataset by Case ID")
    print("  [2] Browse dataset (list first 20 patients)")
    print("  [3] Enter a new patient manually")
    print()
    choice = ask("Your choice (1/2/3): ", "1")

    if choice == "1":
        return _search_by_id(profiles)
    elif choice == "2":
        return _browse_dataset(profiles)
    elif choice == "3":
        return _enter_manual()
    else:
        print("Invalid choice, defaulting to Case ID search.")
        return _search_by_id(profiles)


def _search_by_id(profiles: pd.DataFrame) -> dict:
    print("\nAvailable Case IDs (sample): ",
          ", ".join(str(x) for x in profiles["caseid"].head(20).tolist()), "...")
    while True:
        cid = ask_int("\nEnter Case ID: ", profiles["caseid"].iloc[0])
        row = profiles[profiles["caseid"] == cid]
        if len(row) == 0:
            print(f"  Case ID {cid} not found in HTN/DM subset. Try another.")
            if ask_yn("  Try a different ID?"):
                continue
            else:
                row = profiles.iloc[[0]]
                break
        else:
            break
    patient = row.iloc[0].to_dict()
    print(f"\n  Found patient: Case {patient['caseid']} | "
          f"Age {patient['age']:.0f} | Sex {patient['sex']} | "
          f"HTN={int(patient['preop_htn'])} | DM={int(patient['preop_dm'])}")
    return patient


def _browse_dataset(profiles: pd.DataFrame) -> dict:
    display = profiles[["caseid", "age", "sex", "preop_htn", "preop_dm",
                         "adherence_risk", "department"]].head(20)
    display = display.rename(columns={
        "caseid": "CaseID", "age": "Age", "sex": "Sex",
        "preop_htn": "HTN", "preop_dm": "DM",
        "adherence_risk": "RiskScore", "department": "Dept"
    })
    print()
    print(display.to_string(index=False))
    return _search_by_id(profiles)


def _enter_manual() -> dict:
    print("\n── Enter patient details ─────────────────────────────────")
    print("   (Press Enter to accept defaults in brackets)\n")

    name   = ask("  Patient name [New Patient]: ", "New Patient")
    age    = ask_float("  Age [55]: ", 55)
    sex    = ask("  Sex M/F [M]: ", "M").upper()
    weight = ask_float("  Weight kg [70]: ", 70)
    height = ask_float("  Height cm [170]: ", 170)

    print("\n  Medical conditions:")
    htn    = 1 if ask_yn("  Hypertension?") else 0
    dm     = 1 if ask_yn("  Diabetes?") else 0
    emop   = 1 if ask_yn("  Emergency case?") else 0

    print("\n  Pre-op lab values:")
    cr     = ask_float("  Creatinine mg/dL [0.9]: ", 0.9)
    gluc   = ask_float("  Glucose mg/dL [100]: ", 100)
    alb    = ask_float("  Albumin g/dL [4.0]: ", 4.0)
    asa    = ask_int("  ASA class (1-4) [2]: ", 2)

    bmi = weight / ((height / 100) ** 2)

    # Compute adherence risk same as profile loader
    risk = 0.0
    risk += 0.20 if (htn and dm) else 0.0
    risk += 0.15 if cr > 1.2 else 0.0
    risk += 0.15 if gluc > 140 else 0.0
    risk += 0.10 if alb < 3.5 else 0.0
    risk += 0.15 * ((asa - 1) / 3.0)
    risk += 0.15 * emop
    risk += 0.10 * min(abs(age - 55) / 40.0, 1.0)
    risk = min(risk, 1.0)

    patient = {
        "caseid":          name,
        "age":             age,
        "sex":             sex,
        "weight":          weight,
        "height":          height,
        "bmi":             round(bmi, 1),
        "preop_htn":       htn,
        "preop_dm":        dm,
        "emop":            emop,
        "preop_cr":        cr,
        "preop_gluc":      gluc,
        "preop_alb":       alb,
        "asa":             asa,
        "adherence_risk":  round(risk, 3),
        "department":      "Manual entry",
        "preop_hb":        13.0,
        "preop_na":        140.0,
        "preop_k":         4.2,
    }

    print(f"\n  Adherence risk score: {risk:.2f} "
          f"({'High' if risk > 0.5 else 'Moderate' if risk > 0.25 else 'Low'})")
    return patient


# ── Simulation config ──────────────────────────────────────────────────

def get_sim_config() -> dict:
    print("\n── Simulation settings ───────────────────────────────────")
    sim_days = ask_int("  Simulation days [30]: ", 30)
    n_mc     = ask_int("  Monte Carlo patients [50]: ", 50)
    run_mc   = ask_yn("  Run Monte Carlo population analysis?")
    return {"sim_days": sim_days, "n_mc": n_mc, "run_mc": run_mc}


# ── Run simulation ─────────────────────────────────────────────────────

def run_simulation(patient: dict, config: dict, profiles: pd.DataFrame):
    SEED = 42
    sim_days = config["sim_days"]

    print(f"\n── Running {sim_days}-day simulation for: {patient['caseid']} ──")

    adh_model  = AdherenceModel(float(patient["adherence_risk"]),
                                medication="antihypertensive", seed=SEED)
    physio_par = get_physiology_params(patient)
    pk_model   = PKPDModel(physio_par, seed=SEED + 1)
    phys_model = PhysiologyModel(physio_par, seed=SEED + 2)
    adv_model  = AdverseEventModel(seed=SEED + 3)
    bg_svc     = BioGearsService(mode="real")

    print(f"  Baseline SBP: {physio_par['baseline_sbp']:.0f} mmHg  "
          f"| HR: {physio_par['baseline_hr']:.0f} bpm")
    print(f"  Adherence probability: {adh_model.p_adhere:.1%}  "
          f"| Drug clearance: {physio_par['drug_clearance']:.2f}")
    if adv_model.queue:
        print(f"  Adverse events: {[e['type'] for e in adv_model.queue]}")

    print("  Simulating...", end=" ", flush=True)
    sim    = PatientSimulator(adh_model, pk_model, phys_model,
                              adv_model, bg_svc, sim_days=sim_days, seed=SEED + 5)
    result = sim.run()
    print("done")

    vdf       = result["vitals_df"]
    event_log = result["event_log"]
    bg_snaps  = result["bg_snapshots"]
    metrics   = compute_risk_metrics(vdf, event_log)

    # ── Print summary ──────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"  RESULTS — {patient['caseid']}")
    print(f"{'─'*50}")
    print(f"  Adherence rate:         {result['adherence_rate']:.1%}")
    print(f"  Avg dose fraction:      {result['avg_dose_frac']:.1%}")
    print(f"  Mean SBP:               {metrics['mean_sbp']:.1f} mmHg")
    print(f"  Time above 140 mmHg:    {metrics['tat_sbp_h']:.1f} h")
    print(f"  Cumulative BP load:     {metrics['cum_bp_load']:.1f} mmHg·h")
    print(f"  Peak SBP:               {metrics['peak_sbp']:.1f} mmHg")
    print(f"  BP recovery (missed):   {metrics['recovery_time_h']:.1f} h")
    print(f"  Composite risk score:   {metrics['composite_risk']:.3f}  "
          f"({'HIGH' if metrics['composite_risk'] > 0.6 else 'MODERATE' if metrics['composite_risk'] > 0.3 else 'LOW'})")
    print(f"  Missed doses:           {metrics['missed_doses']}")
    print(f"  Crisis events:          {metrics['crisis_count']}")

    # ── Monte Carlo ────────────────────────────────────────────────────
    mc_df    = None
    insights = []
    if config["run_mc"]:
        print(f"\n  Running Monte Carlo ({config['n_mc']} patients)...")
        mc_df    = run_monte_carlo(profiles, n_patients=config["n_mc"],
                                   sim_days=sim_days, seed=SEED)
        insights = generate_insights(mc_df)
        print("\n  Key Insights:")
        for ins in insights:
            print(f"  → {ins['title']}")
            print(f"    {ins['stat']}")
    else:
        # Minimal single-row mc_df so dashboard still renders
        mc_df = pd.DataFrame([{
            "composite_risk": metrics["composite_risk"],
            "adherence_rate": result["adherence_rate"],
            "mean_sbp":       metrics["mean_sbp"],
            "cum_bp_load":    metrics["cum_bp_load"],
            "recovery_time_h": metrics["recovery_time_h"],
            "crisis_count":   metrics["crisis_count"],
        }])
        insights = [{
            "title": "Single-patient simulation",
            "body":  f"Composite risk: {metrics['composite_risk']:.3f}. "
                     f"Run with Monte Carlo enabled for population insights.",
            "stat":  f"Risk = {metrics['composite_risk']:.3f}",
        }]

    # ── Generate outputs ───────────────────────────────────────────────
    os.makedirs("outputs", exist_ok=True)
    safe_name = str(patient["caseid"]).replace(" ", "_")

    patient_info = {
        "caseid":         patient["caseid"],
        "weight":         float(patient.get("weight", 70.0)),
        "adherence_rate": result["adherence_rate"],
    }
    bg_compare = bg_svc.compare_scenarios(weight=patient_info["weight"])

    print("\n  Generating visualizations...")
    plot_patient_dashboard(vdf, event_log, bg_snaps, mc_df, patient_info,
                           save_path=f"outputs/{safe_name}_dashboard.png")

    html_path = export_html_dashboard(
        vdf, event_log, mc_df, insights, bg_compare,
        save_path=f"outputs/{safe_name}_dashboard.html"
    )
    print(f"\n  Saved: outputs/{safe_name}_dashboard.png")
    print(f"  Saved: {html_path}")

    # Auto-open HTML dashboard in default browser
    import webbrowser
    abs_path = os.path.abspath(html_path)
    print(f"\n  Opening dashboard in browser...")
    webbrowser.open(f"file:///{abs_path}")
    return metrics


# ── Main loop ──────────────────────────────────────────────────────────

def main():
    clear()
    banner()

    print("\nLoading patient database...", end=" ", flush=True)
    profiles = load_patient_profiles("data/clinical_data.csv")
    print(f"{len(profiles)} HTN/DM patients loaded.")

    while True:
        patient = select_patient_menu(profiles)
        config  = get_sim_config()

        run_simulation(patient, config, profiles)

        print()
        if not ask_yn("\nSimulate another patient?"):
            print("\nGoodbye.\n")
            break
        clear()
        banner()


if __name__ == "__main__":
    main()