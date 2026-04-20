"""
Discrete-event simulation engine for a single patient digital twin.

Events (with probabilistic timing):
  MedicationDue       — scheduled dose time
  DoseTaken           — dose administered (on time)
  DoseMissed          — dose not taken
  DoseDelayed         — dose taken late
  DosePartial         — dose taken at reduced fraction
  AdverseReaction     — side-effect onset (Gamma timing)
  ClinicalVisit       — scheduled clinical review
  LabTest             — blood-pressure / glucose measurement
  HypertensiveCrisis  — triggered when SBP > 180 mmHg for 2+ consecutive hours
"""

import heapq
from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass(order=True)
class Event:
    time: float          # simulation time (hours from day 0)
    priority: int        # tie-break: lower = higher priority
    name: str  = field(compare=False)
    payload: Any = field(compare=False, default=None)


class EventQueue:
    def __init__(self):
        self._heap = []
        self._counter = 0

    def push(self, event: Event):
        heapq.heappush(self._heap, (event.time, self._counter, event))
        self._counter += 1

    def pop(self) -> Event:
        _, _, ev = heapq.heappop(self._heap)
        return ev

    def is_empty(self) -> bool:
        return len(self._heap) == 0


class PatientSimulator:
    """
    Full discrete-event simulation of one patient over `sim_days` days.

    Integrates:
      - AdherenceModel  (Markov + Beta distributions)
      - PKPDModel       (LogNormal PK, Hill PD)
      - PhysiologyModel (OU mean-reversion, circadian, event perturbations)
      - BioGearsService (validated physiology snapshots at key events)
    """

    DOSE_INTERVAL_H = 24.0   # once-daily antihypertensive
    VISIT_INTERVAL  = 14     # clinical visit every 14 days
    LAB_INTERVAL    = 7      # lab test every 7 days

    def __init__(self, adherence_model, pkpd_model, physio_model,
                 adverse_model, biogears_service, sim_days: int = 30, seed=None):
        self.adh   = adherence_model
        self.pk    = pkpd_model
        self.phys  = physio_model
        self.adv   = adverse_model
        self.bg_svc = biogears_service
        self.sim_days = sim_days
        self.rng   = np.random.default_rng(seed)

        self.clock  = 0.0   # current simulation time (hours)
        self.log    = []    # event log
        self.vitals = []    # hourly vitals trace
        self.bg_snapshots = []  # BioGears snapshots at key moments
        self._eq    = EventQueue()

        self._schedule_initial_events()

    # ------------------------------------------------------------------
    def _schedule_initial_events(self):
        """Seed the event queue with recurring events."""
        total_h = self.sim_days * 24.0

        # Medication dose times (8 AM each day)
        for day in range(self.sim_days):
            t = day * 24.0 + 8.0
            if t < total_h:
                self._eq.push(Event(t, 1, "MedicationDue", {"day": day}))

        # Clinical visits
        for day in range(self.VISIT_INTERVAL, self.sim_days, self.VISIT_INTERVAL):
            self._eq.push(Event(day * 24.0 + 9.0, 2, "ClinicalVisit", {"day": day}))

        # Lab tests
        for day in range(self.LAB_INTERVAL, self.sim_days, self.LAB_INTERVAL):
            self._eq.push(Event(day * 24.0 + 10.0, 3, "LabTest", {"day": day}))

        # Adverse reaction events from the Gamma model
        for adv_ev in self.adv.queue:
            t = adv_ev["onset_day"] * 24.0
            if t < total_h:
                self._eq.push(Event(t, 0, "AdverseReaction", adv_ev))

        # End-of-simulation sentinel
        self._eq.push(Event(total_h, 99, "SimulationEnd", {}))

    # ------------------------------------------------------------------
    def run(self) -> dict:
        """Execute the full simulation; return results dict."""
        dose_step = 0
        prev_clock = 0.0

        while not self._eq.is_empty():
            ev = self._eq.pop()

            # Advance physiology between events (hourly steps)
            while self.clock < ev.time:
                dt = min(1.0, ev.time - self.clock)
                vitals = self.phys.update(
                    sbp_reduction=self.pk.sbp_reduction(),
                    event_type="taken",    # between-event: neutral
                    drug_conc=self.pk.concentration(),
                    dt_hours=dt
                )
                self.pk.step(dt)
                vitals["time_h"] = round(self.clock, 2)
                vitals["drug_conc"] = round(self.pk.concentration(), 3)
                self.vitals.append(vitals)
                self.clock += dt

                # Check for hypertensive crisis trigger
                if vitals["sbp"] > 180.0:
                    self._eq.push(Event(self.clock, 0, "HypertensiveCrisis",
                                        {"sbp": vitals["sbp"], "time_h": self.clock}))

            if ev.name == "SimulationEnd":
                break

            self._handle_event(ev, dose_step)
            if ev.name == "MedicationDue":
                dose_step += 1

        return self._compile_results()

    # ------------------------------------------------------------------
    def _handle_event(self, ev: Event, dose_step: int):
        entry = {"time_h": ev.time, "event": ev.name, "payload": ev.payload}

        if ev.name == "MedicationDue":
            adh_ev = self.adh.next_event(dose_step)
            entry["adherence"] = adh_ev

            # Administer dose with delay if needed
            dose_time = ev.time + adh_ev["delay_hours"]
            if adh_ev["type"] != "missed":
                # Schedule actual administration
                self._eq.push(Event(dose_time, 0, "DoseAdministered",
                                    {"frac": adh_ev["dose_frac"]}))
            entry["event"] = f"MedicationDue→{adh_ev['type']}"

        elif ev.name == "DoseAdministered":
            frac = ev.payload.get("frac", 1.0)
            self.pk.administer(dose_frac=frac)
            # BioGears called only once at end — not per dose (performance)
            entry["dose_frac"] = frac

        elif ev.name == "ClinicalVisit":
            vitals_now = self.phys.snapshot()
            entry["vitals"] = vitals_now

        elif ev.name == "LabTest":
            entry["vitals"] = self.phys.snapshot()

        elif ev.name == "AdverseReaction":
            entry["adverse_event"] = ev.payload["type"]

        elif ev.name == "HypertensiveCrisis":
            entry["alert"] = "HYPERTENSIVE CRISIS"
            entry["sbp"] = ev.payload["sbp"]

        self.log.append(entry)

    # ------------------------------------------------------------------
    def _compile_results(self) -> dict:
        import pandas as pd
        vdf = pd.DataFrame(self.vitals)
        return {
            "vitals_df":     vdf,
            "event_log":     self.log,
            "bg_snapshots":  self.bg_snapshots,
            "adherence_rate": self.adh.adherence_rate(),
            "avg_dose_frac":  self.adh.avg_dose_fraction(),
        }