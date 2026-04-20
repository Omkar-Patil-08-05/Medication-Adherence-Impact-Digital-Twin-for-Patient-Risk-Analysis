"""Final BioGears test — all 4 scenarios"""
from src.biogears_interface import BioGearsService

print("=" * 55)
print("  BioGears Final Test — All 4 Scenarios")
print("=" * 55)

bg = BioGearsService(mode="real")

print("\nRunning all 4 scenarios (each ~1 min)...")
results = bg.compare_scenarios(weight=70.0)

print(f"\n{'Scenario':<20} {'SBP':>8} {'DBP':>8} {'HR':>8} {'SpO2':>8} {'Mode':>6}")
print("-" * 62)
for s, r in results.items():
    print(f"{s:<20} "
          f"{r.get('SystolicArterialPressure',0):>8.1f} "
          f"{r.get('DiastolicArterialPressure',0):>8.1f} "
          f"{r.get('HeartRate',0):>8.1f} "
          f"{r.get('OxygenSaturation',0):>8.1f} "
          f"{r.get('mode','?'):>6}")

print("\nExpected pattern:")
print("  baseline    — normal SBP ~115, HR ~72")
print("  htn_treated — SBP drops (Furosemide effect)")
print("  htn_missed  — SBP similar to baseline (stress)")
print("  adverse_oedema — BloodVolume increases (saline)")
print("=" * 55)