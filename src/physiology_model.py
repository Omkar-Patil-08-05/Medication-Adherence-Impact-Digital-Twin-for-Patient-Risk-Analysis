"""
Multi-variable physiology model for the digital twin.

State variables: SBP, DBP, HR, Blood Glucose
Each evolves as: X(t) = X_baseline + drug_effect + noise + event_perturbations
"""

import numpy as np


class PhysiologyModel:
    """
    Simulates: SBP (mmHg), DBP (mmHg), HR (bpm), Blood Glucose (mg/dL).
    Updates are driven by PK/PD output and adherence events.
    """

    def __init__(self, physio_params: dict, seed=None):
        self.rng    = np.random.default_rng(seed)
        self.params = physio_params

        self.sbp = physio_params["baseline_sbp"]
        self.dbp = physio_params["baseline_dbp"]
        self.hr  = physio_params["baseline_hr"]
        self.bg  = physio_params["baseline_bg"]

        # Circadian phase (radians) — peaks in morning
        self._phase = 0.0

    # ------------------------------------------------------------------
    def update(self, sbp_reduction: float, event_type: str,
               drug_conc: float, dt_hours: float = 1.0) -> dict:
        """
        Advance physiology by dt_hours given PK/PD output and latest adherence event.

        Returns snapshot dict of current vital signs.
        """
        # ── Circadian rhythm (cosine, period 24 h) ────────────────────────
        self._phase += 2 * np.pi * dt_hours / 24.0
        circadian = 5.0 * np.cos(self._phase)   # ±5 mmHg SBP swing

        # ── Drug effect on SBP and DBP ────────────────────────────────────
        drug_sbp = -sbp_reduction
        drug_dbp = -sbp_reduction * 0.6   # DBP typically reduced ~60% of SBP reduction

        # ── Event-based perturbations ─────────────────────────────────────
        ev_sbp, ev_dbp, ev_hr, ev_bg = 0.0, 0.0, 0.0, 0.0
        if event_type == "missed":
            ev_sbp += self.rng.normal(9.0, 2.5)     # BP rebound
            ev_dbp += self.rng.normal(5.0, 1.5)
            ev_hr  += self.rng.normal(4.0, 1.5)
        elif event_type == "delayed":
            ev_sbp += self.rng.normal(4.0, 1.5)
            ev_dbp += self.rng.normal(2.5, 1.0)
        elif event_type == "partial":
            frac = drug_conc / max(drug_conc, 1e-9)
            ev_sbp += self.rng.normal(3.0, 1.0) * (1 - frac)

        # ── Physiological noise (Ornstein-Uhlenbeck random walk) ──────────
        noise_sbp = self.rng.normal(0, 3.0)
        noise_dbp = self.rng.normal(0, 2.0)
        noise_hr  = self.rng.normal(0, 2.5)
        noise_bg  = self.rng.normal(0, 5.0) if self.params["has_dm"] else \
                    self.rng.normal(0, 2.0)

        # ── Mean reversion toward baseline ───────────────────────────────
        theta = 0.15  # reversion speed
        self.sbp = (self.sbp
                    + theta * (self.params["baseline_sbp"] - self.sbp)
                    + drug_sbp + ev_sbp + circadian + noise_sbp)
        self.dbp = (self.dbp
                    + theta * (self.params["baseline_dbp"] - self.dbp)
                    + drug_dbp + ev_dbp + noise_dbp)
        self.hr  = (self.hr
                    + theta * (self.params["baseline_hr"] - self.hr)
                    + ev_hr + noise_hr)
        # Blood glucose drifts upward on missed DM medication
        bg_drift = 8.0 if (self.params["has_dm"] and event_type == "missed") else 0.0
        self.bg  = (self.bg
                    + theta * (self.params["baseline_bg"] - self.bg)
                    + bg_drift + ev_bg + noise_bg)

        # ── Physiological floor/ceiling — prevent unrealistic values ─────
        # SBP: min 85 mmHg (hypotension floor), max 220 mmHg (crisis ceiling)
        self.sbp = float(max(85.0, min(220.0, self.sbp)))
        # DBP: min 50 mmHg, max 130 mmHg
        self.dbp = float(max(50.0, min(130.0, self.dbp)))
        # HR: min 45 bpm (bradycardia floor), max 150 bpm
        self.hr  = float(max(45.0, min(150.0, self.hr)))
        # Blood glucose: min 60 mg/dL (hypoglycaemia floor), max 400 mg/dL
        self.bg  = float(max(60.0, min(400.0, self.bg)))

        return self.snapshot()

    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        return {
            "sbp": round(self.sbp, 1),
            "dbp": round(self.dbp, 1),
            "hr":  round(self.hr, 1),
            "bg":  round(self.bg, 1),
            "map": round(self.dbp + (self.sbp - self.dbp) / 3.0, 1),
        }