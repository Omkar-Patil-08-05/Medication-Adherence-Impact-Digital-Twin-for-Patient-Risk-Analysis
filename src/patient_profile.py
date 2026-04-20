import pandas as pd
import numpy as np

def load_patient_profiles(filepath="data/clinical_data.csv"):
    df = pd.read_csv(filepath)
    # Focus on patients with hypertension or diabetes — medication-relevant
    pts = df[(df["preop_htn"] == 1) | (df["preop_dm"] == 1)].copy()
    pts = pts.reset_index(drop=True)

    # Fill missing labs with population medians
    pts["preop_hb"]   = pts["preop_hb"].fillna(13.0)
    pts["preop_na"]   = pts["preop_na"].fillna(140.0)
    pts["preop_k"]    = pts["preop_k"].fillna(4.2)
    pts["preop_cr"]   = pts["preop_cr"].fillna(0.9)
    pts["preop_gluc"] = pts["preop_gluc"].fillna(110.0)
    pts["preop_alb"]  = pts["preop_alb"].fillna(4.0)
    pts["asa"]        = pts["asa"].fillna(2)
    pts["weight"]     = pts["weight"].fillna(68.0)
    pts["age"]        = pd.to_numeric(pts["age"], errors="coerce").fillna(60.0)

    pts["adherence_risk"] = _compute_adherence_risk(pts)
    return pts


def _compute_adherence_risk(df):
    """
    Composite 0-1 non-adherence risk score from patient factors.
    Evidence-based weights from medication adherence literature.
    """
    risk = pd.Series(0.0, index=df.index)

    # Poly-pharmacy proxy: both conditions → complex regimen
    risk += 0.20 * ((df["preop_htn"] == 1) & (df["preop_dm"] == 1)).astype(float)

    # Renal impairment: altered pharmacokinetics
    risk += 0.15 * (df["preop_cr"] > 1.2).astype(float)

    # Poor glycaemic control: proxy for non-adherence to DM regimen
    risk += 0.15 * (df["preop_gluc"] > 140).astype(float)

    # Malnutrition marker: low albumin
    risk += 0.10 * (df["preop_alb"] < 3.5).astype(float)

    # ASA severity proxy
    asa_norm = (df["asa"].clip(1, 4) - 1) / 3.0
    risk += 0.15 * asa_norm

    # Emergency surgery: acute illness → disrupted routine
    risk += 0.15 * df["emop"].astype(float)

    # Age U-shape: very young and very old have lower adherence
    age_dev = np.abs(df["age"] - 55) / 40.0
    risk += 0.10 * age_dev.clip(0, 1)

    return risk.clip(0, 1)


def get_physiology_params(patient):
    """Return patient-specific physiology parameters for the digital twin."""
    has_htn = int(patient.get("preop_htn", 0)) == 1
    has_dm  = int(patient.get("preop_dm", 0))  == 1
    cr      = float(patient.get("preop_cr", 0.9))
    weight  = float(patient.get("weight", 70.0))
    gluc    = float(patient.get("preop_gluc", 100.0))
    age     = float(patient.get("age", 60.0))

    baseline_sbp = 142.0 if has_htn else 125.0
    baseline_dbp = 88.0  if has_htn else 78.0
    baseline_hr  = 78.0  + (2.0 if has_dm else 0.0)
    baseline_bg  = gluc  if has_dm else 95.0

    # Drug clearance: reduced by renal impairment
    drug_clearance = max(0.25, 1.0 - (cr - 0.9) * 0.2)

    # Drug effect size: antihypertensive lowers SBP by ~10-18 mmHg
    drug_effect_sbp = np.random.normal(14.0, 2.5)

    return {
        "baseline_sbp":    baseline_sbp,
        "baseline_dbp":    baseline_dbp,
        "baseline_hr":     baseline_hr,
        "baseline_bg":     baseline_bg,
        "drug_clearance":  drug_clearance,
        "drug_effect_sbp": drug_effect_sbp,
        "weight":          weight,
        "age":             age,
        "has_htn":         has_htn,
        "has_dm":          has_dm,
        "renal_cr":        cr,
    }
