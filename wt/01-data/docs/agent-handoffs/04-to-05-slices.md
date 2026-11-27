# 04 -> 05: where alt models beat / lose to GBM (OOF, aggregates only)
Script: `python -m src.models.alt.slices <alt> <gbm>`. Compared alt_two_stage (CV sum .1892) vs lgbm_v4 (.1586).
Models: alt_stat_mean (.1944), alt_two_stage (.1892); both test-trains-only sums .137/.135.

| slice | alt_two_stage | lgbm_v4 | note |
|---|---|---|---|
| fold A / B / C | .1798/.1514/.2460 | .1668/.1109/.1898 | GBM better everywhere; gap smallest on A |
| near / far | .1683/.2150 | .1581/.1628 | alt degrades with horizon (no trend); gap near .010, far .052 |
| normal / offday / holiday | .1695/.1893/.3212 | .1058/.1737/.2924 | alt closest on holidays/offdays |
| segment pos first/mid/last | .1838/.2213/.1929 | .1555/.1800/.1489 | |
| trains 731-734 (bulk, 4639 rows each) | .064/.059/.093/.068 | .067/.063/.090/.079 | alt ~equal or better (3 of 4) |
| trains 735, 736 (extra holiday) | .360/.269 | .466/.384 | alt clearly better (small n) |
| trains 709/710 | .246/.229 | .239/.227 | tie; blend slightly better |
| trains 27/28 (Ganja-Qabala) | .46 | .24-.26 | alt much worse (short history) |

Global blends w*alt+(1-w)*lgbm_v4: w=.2 -> A .1647 B .1145 C .1940 sum .1595 (vs .1586 GBM alone). Helps fold A only;
a global weight does not help. Suggest per-train / near-horizon weights (alt on 731-734, 735/736, 709/710; GBM elsewhere),
and re-check against the newest GBM/xgb/cat OOFs. Fold C is weak for alt (no signal for level shifts).
