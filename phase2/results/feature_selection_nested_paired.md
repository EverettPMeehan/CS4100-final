| baseline | challenger | metric | baseline_mean | challenger_mean | mean_diff | win_rate | tie_rate | wilcoxon_p | n_folds |
|---|---|---|---|---|---|---|---|---|---|
| RF (all 56 features) | RF + FS (mutual info) | f1 | 0.463 | 0.465 | 0.002 | 0.32 | 0.34 | 0.768 | 50 |
| RF (all 56 features) | RF + FS (mutual info) | roc_auc | 0.664 | 0.654 | -0.01 | 0.28 | 0.32 | 0.092 | 50 |
| RF (all 56 features) | RF + FS (mutual info) | bal_acc | 0.609 | 0.61 | 0.001 | 0.34 | 0.32 | 0.824 | 50 |
| RF (all 56 features) | RF + FS (gb importance) | f1 | 0.463 | 0.469 | 0.007 | 0.52 | 0.02 | 0.769 | 50 |
| RF (all 56 features) | RF + FS (gb importance) | roc_auc | 0.664 | 0.662 | -0.002 | 0.5 | 0.0 | 0.404 | 50 |
| RF (all 56 features) | RF + FS (gb importance) | bal_acc | 0.609 | 0.613 | 0.004 | 0.5 | 0.02 | 0.676 | 50 |
| GB (all 56 features) | GB + FS (mutual info) | f1 | 0.483 | 0.479 | -0.004 | 0.02 | 0.86 | 0.042 | 50 |
| GB (all 56 features) | GB + FS (mutual info) | roc_auc | 0.66 | 0.653 | -0.006 | 0.12 | 0.62 | 0.056 | 50 |
| GB (all 56 features) | GB + FS (mutual info) | bal_acc | 0.635 | 0.634 | -0.002 | 0.06 | 0.84 | 0.292 | 50 |
| GB (all 56 features) | GB + FS (gb importance) | f1 | 0.483 | 0.483 | -0.0 | 0.0 | 0.96 | 0.18 | 50 |
| GB (all 56 features) | GB + FS (gb importance) | roc_auc | 0.66 | 0.662 | 0.002 | 0.18 | 0.76 | 0.136 | 50 |
| GB (all 56 features) | GB + FS (gb importance) | bal_acc | 0.635 | 0.634 | -0.001 | 0.0 | 0.96 | 0.18 | 50 |
