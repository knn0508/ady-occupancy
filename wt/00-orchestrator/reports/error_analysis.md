  d["we"] = pd.to_datetime(d.trip_date).dt.dayofweek >= 5
# Error analysis (final blend, test trains, OOF)

Fold wRMSE: {'A': {'all': 0.1157, 'near': 0.1216, 'far': 0.1118}, 'B': {'all': 0.074, 'near': 0.062, 'far': 0.0804}, 'C': {'all': 0.1591, 'near': 0.083, 'far': 0.185}} summary 0.1161

27/28 in fold C are cold-start (no history before 2026-01-12): not representative of test.


## wRMSE by train group x fold

| train group | A | B | C |
|---|---|---|---|
| 27/28 | - | - | 0.3471 |
| 709/710 | 0.2328 | 0.1708 | 0.2202 |
| 731-734 | 0.0839 | 0.0489 | 0.0624 |

## wRMSE by weekend x fold

| weekend | A | B | C |
|---|---|---|---|
| False | 0.1094 | 0.0578 | 0.16 |
| True | 0.1269 | 0.0966 | 0.1572 |

## wRMSE by train_n x fold

| train | A | B | C |
|---|---|---|---|
| 27 | - | - | 0.3533 |
| 28 | - | - | 0.3409 |
| 709 | 0.2455 | 0.1732 | 0.2261 |
| 710 | 0.2194 | 0.1684 | 0.2145 |
| 731 | 0.0812 | 0.0363 | 0.0567 |
| 732 | 0.0741 | 0.0432 | 0.0427 |
| 733 | 0.0974 | 0.0617 | 0.0776 |
| 734 | 0.0812 | 0.0506 | 0.0672 |

## Bias (mean pred - mean occ) by group x fold

27/28 {'C': 0.244}
709/710 {'A': 0.158, 'B': 0.133, 'C': -0.025}
731-734 {'A': -0.006, 'B': 0.007, 'C': -0.013}

## Public/private stability (bootstrap over days, 500 draws, seed 0)

| fold | near mean/sd | far mean/sd | P(near<far) |
|---|---|---|---|
| A | 0.1213/0.0075 | 0.1107/0.0086 | 0.17 |
| B | 0.0613/0.0076 | 0.0802/0.0055 | 0.98 |
| C | 0.0827/0.0096 | 0.1850/0.0085 | 1.00 |
