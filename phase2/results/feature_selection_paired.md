| baseline | challenger | metric | baseline_mean | challenger_mean | mean_diff | win_rate | tie_rate | wilcoxon_p | n_folds |
|---|---|---|---|---|---|---|---|---|---|
| RF (all 56 features) | RF + FS (top 10) | f1 | 0.446 | 0.497 | 0.051 | 0.64 | 0.06 | 0.0 | 50 |
| RF (all 56 features) | RF + FS (top 10) | roc_auc | 0.658 | 0.675 | 0.017 | 0.6 | 0.0 | 0.062 | 50 |
| RF (all 56 features) | RF + FS (top 10) | bal_acc | 0.597 | 0.634 | 0.037 | 0.66 | 0.04 | 0.0 | 50 |
| GB (all 56 features) | GB + FS (top 10) | f1 | 0.488 | 0.488 | 0.0 | 0.02 | 0.96 | 0.655 | 50 |
| GB (all 56 features) | GB + FS (top 10) | roc_auc | 0.659 | 0.662 | 0.002 | 0.08 | 0.92 | 0.068 | 50 |
| GB (all 56 features) | GB + FS (top 10) | bal_acc | 0.641 | 0.641 | -0.0 | 0.02 | 0.96 | 0.655 | 50 |
