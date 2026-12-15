| method | f1_mean | f1_std | roc_auc_mean | roc_auc_std | bal_acc_mean | bal_acc_std |
|---|---|---|---|---|---|---|
| Random Forest (scratch) | 0.47 | 0.087 | 0.668 | 0.062 | 0.616 | 0.053 |
| Gradient Boosting | 0.483 | 0.097 | 0.66 | 0.056 | 0.635 | 0.054 |
| Logistic Regression | 0.495 | 0.07 | 0.672 | 0.054 | 0.613 | 0.055 |
| Soft vote (average) | 0.503 | 0.076 | 0.693 | 0.055 | 0.632 | 0.049 |
| Stacking | 0.514 | 0.067 | 0.692 | 0.057 | 0.632 | 0.05 |
| Random Forest (scratch) + FS | 0.503 | 0.084 | 0.687 | 0.063 | 0.638 | 0.056 |
| Soft vote (average) + FS | 0.507 | 0.084 | 0.705 | 0.058 | 0.638 | 0.054 |
| Stacking + FS | 0.531 | 0.073 | 0.7 | 0.059 | 0.644 | 0.054 |
