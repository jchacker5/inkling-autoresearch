# PONDER (PonderNet, arXiv 2107.05407): 5-minute warm starts from looped-matched

Setup: 2026-11-30, M4 32 GB, commit 4c762b1, base `looped-matched` (from-scratch looped model, 9,815 steps, kappa_id .913).
Each run: 5 min of recipe R (WiSE-FT 0.5), then the standard evaluation. Seeds 0 and 1. Values below are 2-seed means.
The `PONDER` rows use beta 0.01, and at eval a token halts once lambda >= 1/2.

| config | steps | mean loops | val_bpb | kappa_id | kappa_ood | 2-loop kappa_id | 8-loop kappa_ood (reason_ood) | 8-loop mean loops |
|---|---|---|---|---|---|---|---|---|
| baseline | 192 | 4.00 | 1.6077 | .974 | .435 | .548 | (.731) | 8.00 |
| PONDER, lambda_p .3 | 147 | 3.96 | 1.6108 | .972 | .427 | .587 | (.701) | 7.81 |
| PONDER, lambda_p .5 | 144 | 3.90 | 1.6113 | .971 | .425 | .589 | (.699) | 7.65 |

Seed spread: about .001 on kappa_id and up to .03 on kappa_ood.

Findings:
- PonderNet is a null to slight negative at this budget. Decoding every loop costs about 24% of the steps, halting saves only 1-4% of loops,
  val_bpb is worse by .003, and 8-loop OOD accuracy is worse by about .03.
- Training on every loop's readout improves the 2-loop model (kappa_id .548 -> .588, val_bpb 1.767 -> 1.747), the same effect as LOOP_CONSIST.
- The halting head barely engages within ~150 steps (mean loops 3.9-4.0). A fair test of PonderNet's extrapolation claim needs PONDER
  in from-scratch training, where the halting policy and the circuits form together.
- Separately: the baseline's test-time depth scaling is strong. Evaluated at 8 loops, it reaches reason_ood .73, against .47 at the trained 4
  loops (hop 8: .68 at 4 loops; hop 10: .26 at 4 loops). This is the first clear test-time compute gain in this repo.
