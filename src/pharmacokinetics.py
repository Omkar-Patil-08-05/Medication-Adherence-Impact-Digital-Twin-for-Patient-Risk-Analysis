"""
One-compartment PK/PD model for antihypertensive medication.

Distributions used:
  - LogNormal(mu, sigma) : drug half-life (inter-patient variability)
  - Normal(mu, sigma)    : maximum effect (Emax)
  - Gamma(k, theta)      : time to adverse reaction onset
"""

import numpy as np


class PKPDModel:
    """
    One-compartment pharmacokinetics + sigmoid Emax pharmacodynamics.

    C(t) = C0 * exp(-ke * t)           [concentration]
    E(C) = Emax * C^n / (EC50^n + C^n) [Hill equation, effect on SBP]
    """

    def __init__(self, physio_params: dict, seed=None):
        rng = np.random.default_rng(seed)
        s   = int(rng.integers(0, 2**31))

        # ── Distribution 3: LogNormal for half-life (hours) ──────────────
        # Mean half-life ~6 h for amlodipine; log-scale params
        ln_mu  = np.log(6.0)
        ln_sig = 0.25   # ~25% coefficient of variation
        half_life_h = float(np.random.default_rng(s).lognormal(ln_mu, ln_sig))

        self.ke    = np.log(2) / half_life_h   # elimination rate constant
        self.Vd    = 70.0 / physio_params["weight"]  # normalised volume of distribution
        self.dose  = 10.0  # mg (amlodipine standard dose)

        # Drug clearance scaled by renal function
        self.ke   *= physio_params["drug_clearance"]

        # ── Distribution 4: Normal for Emax (SBP reduction, mmHg) ────────
        self.Emax  = float(np.random.default_rng(s+1).normal(
            physio_params["drug_effect_sbp"], 2.0))
        self.EC50  = 5.0   # ng/mL (concentration at half-max effect)
        self.hill  = 1.5   # Hill coefficient

        # Plasma concentration (ng/mL) — state variable
        self.C = 0.0

    # ------------------------------------------------------------------
    def administer(self, dose_frac: float = 1.0):
        """Add dose to plasma compartment."""
        bioavailability = 0.65  # ~65% for amlodipine
        self.C += self.dose * dose_frac * bioavailability / self.Vd

    def step(self, dt_hours: float = 1.0):
        """Advance model by dt_hours; decay concentration."""
        self.C = max(0.0, self.C * np.exp(-self.ke * dt_hours))

    def sbp_reduction(self) -> float:
        """Current SBP reduction from drug (Hill equation)."""
        if self.C <= 0:
            return 0.0
        return self.Emax * (self.C ** self.hill) / \
               (self.EC50 ** self.hill + self.C ** self.hill)

    def concentration(self) -> float:
        return self.C


class AdverseEventModel:
    """
    Distribution 5: Gamma(k, theta) for adverse event onset timing.
    Models side-effects: ankle oedema, headache, palpitations.
    """
    EVENTS = {
        "ankle_oedema": (2.0, 4.0),   # shape, scale (days)
        "headache":     (1.5, 2.0),
        "palpitations": (1.2, 1.5),
    }
    PROB = {"ankle_oedema": 0.08, "headache": 0.05, "palpitations": 0.03}

    def __init__(self, seed=None):
        self.rng   = np.random.default_rng(seed)
        self.queue = self._schedule_events()

    def _schedule_events(self) -> list:
        events = []
        for name, (k, theta) in self.EVENTS.items():
            if self.rng.random() < self.PROB[name]:
                onset_day = float(self.rng.gamma(k, theta))
                events.append({"type": name, "onset_day": onset_day})
        return sorted(events, key=lambda e: e["onset_day"])

    def events_by_day(self, day: int) -> list:
        return [e for e in self.queue if int(e["onset_day"]) == day]
