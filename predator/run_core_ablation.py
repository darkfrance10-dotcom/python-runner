"""python run_core_ablation.py -> OOS ablation of the LPI feature sets.

SYNTHETIC data only (planted flow->price signal). Prints the evidence table
that decides keep/reject for the Hawkes and CUSUM features; the same table
is recorded in AUDIT.md Stage 2. Run from inside predator/.
"""
from core.ablation import ablate, format_table

if __name__ == "__main__":
    rows = ablate()
    print(format_table(rows))
    print()
    print("SYNTHETIC data (planted flow->price edge). Brier skill vs the")
    print("empirical base rate on unseen seed 2; control = same frozen model")
    print("on signal=0 data (skill should be ~0 there).")
