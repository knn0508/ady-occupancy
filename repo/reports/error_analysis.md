# Error analysis (final blend, test trains, OOF)

Fold wRMSE: {'A': {'all': 0.1121, 'near': 0.102, 'far': 0.1181}, 'B': {'all': 0.0706, 'near': 0.0653, 'far': 0.0737}, 'C': {'all': 0.1139, 'near': 0.0797, 'far': 0.1273}} summary 0.1022

27/28 in fold C are cold-start (no history before 2026-01-12): not representative of test.


## wRMSE by train group x fold

| train group | A | B | C |
|---|---|---|---|
| 27/28 | - | - | 0.2152 |
| 709/710 | 0.2197 | 0.1509 | 0.199 |
| 731-734 | 0.0838 | 0.0517 | 0.06 |

## wRMSE by weekend x fold

| weekend | A | B | C |
|---|---|---|---|
| False | 0.1094 | 0.063 | 0.0773 |
| True | 0.1171 | 0.0826 | 0.1654 |

## wRMSE by train_n x fold

| train | A | B | C |
|---|---|---|---|
| 27 | - | - | 0.2207 |
| 28 | - | - | 0.2095 |
| 709 | 0.2285 | 0.155 | 0.2066 |
| 710 | 0.2105 | 0.1467 | 0.1915 |
| 731 | 0.0803 | 0.0366 | 0.0542 |
| 732 | 0.0749 | 0.0454 | 0.0406 |
| 733 | 0.0967 | 0.068 | 0.0756 |
| 734 | 0.0817 | 0.0516 | 0.064 |

## Bias (mean pred - mean occ) by group x fold

27/28 {'C': -0.029}
709/710 {'A': 0.136, 'B': 0.103, 'C': -0.04}
731-734 {'A': -0.003, 'B': 0.007, 'C': -0.012}

## Public/private stability (bootstrap over days, 500 draws, seed 0)

| fold | near mean/sd | far mean/sd | P(near<far) |
|---|---|---|---|
| A | 0.1014/0.0064 | 0.1166/0.0106 | 0.90 |
| B | 0.0646/0.0084 | 0.0736/0.0046 | 0.83 |
| C | 0.0794/0.0083 | 0.1265/0.0183 | 1.00 |
