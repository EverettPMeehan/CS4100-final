| method | f1_mean | f1_std | roc_auc_mean | roc_auc_std | bal_acc_mean | bal_acc_std |
|---|---|---|---|---|---|---|
| RF (all 56 features) | 0.463 | 0.091 | 0.664 | 0.062 | 0.609 | 0.055 |
| GB (all 56 features) | 0.483 | 0.097 | 0.66 | 0.056 | 0.635 | 0.054 |
| RF + FS (mutual info) | 0.465 | 0.08 | 0.654 | 0.064 | 0.609 | 0.053 |
| GB + FS (mutual info) | 0.479 | 0.098 | 0.653 | 0.063 | 0.634 | 0.055 |
| RF + FS (gb importance) | 0.469 | 0.077 | 0.662 | 0.058 | 0.613 | 0.051 |
| GB + FS (gb importance) | 0.483 | 0.097 | 0.662 | 0.058 | 0.634 | 0.055 |
