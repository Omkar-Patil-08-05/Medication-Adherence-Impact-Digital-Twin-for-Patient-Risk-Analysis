
# Medication Adherence Impact Digital Twin for Patient Risk Analysis

## Overview

A full discrete-event simulation digital twin that models how medication non-adherence
affects cardiovascular and metabolic physiology over a 30-day period. Driven by real
surgical patient data (clinical_data.csv), the system integrates:

- **Stochastic adherence modelling** (Beta, LogNormal, Gamma, TruncNorm distributions)
- **Discrete-event simulation** with a priority-queue event engine (7 event types)
- **PK/PD pharmacokinetics** (one-compartment model, Hill equation)
- **BioGears physiological simulation** (mock + real interface, 4 parameterisable scenarios)
- **Monte Carlo population analysis** (50 patients, risk distributions)
- **Interactive HTML + matplotlib dashboards** (Chart.js, 2D patient body)

---

## Setup

```bash
pip install numpy pandas scipy matplotlib
python main.py
```

Outputs are written to `outputs/dashboard.png` and `outputs/dashboard.html`.

---

## Architecture

```
main.py                      - Orchestration pipeline
src/
  patient_profile.py         - Clinical data loading, adherence risk scoring
  adherence_model.py         - Beta/Markov/TruncNorm stochastic adherence
  pharmacokinetics.py        - LogNormal PK, Hill PD, Gamma adverse events
  physiology_model.py        - Multi-variable OU physiology (SBP, DBP, HR, BG)
  event_simulator.py         - Discrete-event engine (heapq priority queue)
  biogears_interface.py      - BioGears service (mock + real modes)
  risk_engine.py             - Risk metrics + Monte Carlo + insights
  visualization.py           - Matplotlib dashboard + HTML dashboard
data/
  clinical_data.csv          - Real surgical patient records
  clinical_parameters.csv    - Variable dictionary
outputs/
  dashboard.png              - 4-panel matplotlib dashboard
  dashboard.html             - Interactive Chart.js dashboard
```

---

## Statistical Distributions (Criterion 1)

| Distribution | Variable | Justification |
|---|---|---|
| Beta(alpha, beta) | Patient adherence probability | Bounded [0,1]; alpha/beta derived from risk score |
| LogNormal(mu, sigma) | Drug half-life (hours) | Right-skewed; captures inter-patient PK variability |
| TruncNorm(mu, sigma, lo, hi) | Dose delay (hours) | Bounded above by half-dose-interval |
| Beta(5, 2) | Partial-dose fraction | Skewed toward near-full dose |
| Gamma(k, theta) | Adverse event onset (days) | Standard time-to-event model |
| Markov chain | Event-to-event transitions | Captures serial adherence correlation |

Sensitivity profiles: nominal vs high-stress (Beta params scaled by x0.6 / x1.6).

---

## Discrete Events (Criterion 2)

MedicationDue, DoseAdministered, AdverseReaction, ClinicalVisit,
LabTest, HypertensiveCrisis, SimulationEnd.

---

## BioGears Integration (Criterion 3)

BioGearsService supports mock (always available) and real (BioGears CLI) modes.
Four scenarios: baseline, htn_treated, htn_missed, adverse_oedema.
Seven variables: HeartRate, SystolicArterialPressure, DiastolicArterialPressure,
MeanArterialPressure, OxygenSaturation, RespirationRate, BloodVolume.

---

## Risk Metrics (Criterion 4)

Time-above-threshold, cumulative BP load (integral of SBP-140+),
peak SBP, recovery time after missed dose, composite risk score,
crisis count. Monte Carlo produces distributions across 50 patients
with Pearson correlation and crisis probability by risk tier.
