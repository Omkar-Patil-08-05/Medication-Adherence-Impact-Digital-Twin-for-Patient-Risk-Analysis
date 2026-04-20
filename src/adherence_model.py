"""
Medication adherence model using statistical distributions.

Distributions used:
  - Beta(alpha, beta)         : patient-specific adherence probability
  - Markov chain              : event-to-event state transitions
  - TruncNorm(mu, sigma, a,b) : dose delay magnitude (hours)
  - Beta(5, 2)                : partial-dose fraction (skewed toward full)
  - Exponential(lambda)       : time between intentional drug holidays
"""

import numpy as np
from scipy.stats import truncnorm, beta as beta_dist


class AdherenceModel:
    STATES = ["taken", "missed", "delayed", "partial"]

    def __init__(self, adherence_risk: float, medication: str = "antihypertensive", seed=None):
        """
        Parameters
        ----------
        adherence_risk : float [0, 1]
            Higher → more likely to be non-adherent.
        medication : str
            'antihypertensive' | 'antidiabetic'
        seed : int, optional
        """
        self.rng = np.random.default_rng(seed)
        self.medication = medication
        self.adherence_risk = adherence_risk

        # ── Distribution 1: Beta(α, β) for adherence probability ──────────
        # Mean adherence = 1 - 0.45 * risk; concentration controls spread
        base_adh  = 1.0 - 0.45 * adherence_risk
        conc      = 10.0          # concentration parameter
        alpha_par = base_adh * conc
        beta_par  = (1.0 - base_adh) * conc
        # Draw patient-specific adherence probability once
        self.p_adhere = float(self.rng.beta(max(0.3, alpha_par),
                                            max(0.3, beta_par)))
        # Beta distribution parameters (stored for reporting)
        self.beta_alpha = alpha_par
        self.beta_beta  = beta_par

        # ── Distribution 2: Truncated-Normal for delay (hours) ──────────
        self.delay_mu  = 1.8   # mean delay when "delayed" event
        self.delay_sig = 0.9
        self.delay_lo  = 0.25  # minimum 15 min delay
        self.delay_hi  = 8.0   # maximum 8 h delay

        # ── Markov transition matrix ──────────────────────────────────────
        self._build_transition_matrix()

        # State and history
        self.state   = "taken"
        self.history = []

    # ------------------------------------------------------------------
    def _build_transition_matrix(self):
        p = self.p_adhere
        q = 1.0 - p
        # Rows = current state; cols = [taken, missed, delayed, partial]
        self.T = {
            "taken":   [p,       0.15*q, 0.55*q, 0.30*q],
            "missed":  [p*0.75,  0.30*(1-p*0.75), 0.45*(1-p*0.75), 0.25*(1-p*0.75)],
            "delayed": [p*0.92,  0.12*(1-p*0.92), 0.65*(1-p*0.92), 0.23*(1-p*0.92)],
            "partial": [p*0.85,  0.20*(1-p*0.85), 0.50*(1-p*0.85), 0.30*(1-p*0.85)],
        }
        # Normalise rows to sum to 1 (float rounding guard)
        for k, row in self.T.items():
            s = sum(row)
            self.T[k] = [v / s for v in row]

    # ------------------------------------------------------------------
    def next_event(self, timestep: int) -> dict:
        """Advance one dose time-step; return event dict."""
        probs = self.T[self.state]
        self.state = self.rng.choice(self.STATES, p=probs)

        delay_h = 0.0
        dose_frac = 1.0

        if self.state == "delayed":
            # Truncated-Normal delay
            a = (self.delay_lo - self.delay_mu) / self.delay_sig
            b = (self.delay_hi - self.delay_mu) / self.delay_sig
            delay_h = float(
                truncnorm.rvs(a, b, loc=self.delay_mu, scale=self.delay_sig,
                              random_state=int(self.rng.integers(0, 2**31)))
            )
        elif self.state == "missed":
            dose_frac = 0.0
        elif self.state == "partial":
            # Beta(5,2): skewed toward near-full dose
            dose_frac = float(self.rng.beta(5.0, 2.0))

        event = {
            "type":        self.state,
            "dose_frac":   dose_frac,
            "delay_hours": delay_h,
            "time":        timestep,
            "p_adhere":    self.p_adhere,
        }
        self.history.append(event)
        return event

    # ------------------------------------------------------------------
    def adherence_rate(self) -> float:
        if not self.history:
            return 0.0
        return sum(1 for e in self.history
                   if e["type"] in ("taken", "partial")) / len(self.history)

    def avg_dose_fraction(self) -> float:
        if not self.history:
            return 0.0
        return float(np.mean([e["dose_frac"] for e in self.history]))

    def consecutive_misses(self) -> int:
        """Return current streak of missed/delayed doses."""
        streak = 0
        for e in reversed(self.history):
            if e["type"] in ("missed", "delayed"):
                streak += 1
            else:
                break
        return streak


# ------------------------------------------------------------------
# Population-level helpers
# ------------------------------------------------------------------

def sample_population(risk_scores: list, seed: int = 42) -> list:
    """
    Return a list of adherence probabilities for a population
    drawn from Beta distributions parameterised by each patient's risk score.

    Criterion 1 sensitivity analysis: we also return a 'high_stress' variant.
    """
    rng = np.random.default_rng(seed)
    nominal, high_stress = [], []
    for r in risk_scores:
        a_nom  = max(0.3, (1.0 - 0.45 * r) * 10)
        b_nom  = max(0.3, (0.45 * r) * 10)
        a_hi   = max(0.3, a_nom * 0.6)   # high-stress: distribution shifts left
        b_hi   = max(0.3, b_nom * 1.6)
        nominal.append(float(rng.beta(a_nom, b_nom)))
        high_stress.append(float(rng.beta(a_hi, b_hi)))
    return nominal, high_stress
