| baseline | challenger | metric | baseline_mean | challenger_mean | mean_diff | win_rate | tie_rate | wilcoxon_p | n_folds |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest (scratch) | Stacking | f1 | 0.47 | 0.514 | 0.045 | 0.76 | 0.04 | 0.0 | 50 |
| Random Forest (scratch) | Stacking | roc_auc | 0.668 | 0.692 | 0.023 | 0.8 | 0.02 | 0.0 | 50 |
| Random Forest (scratch) | Stacking | bal_acc | 0.616 | 0.632 | 0.016 | 0.6 | 0.04 | 0.012 | 50 |
| Gradient Boosting | Stacking | f1 | 0.483 | 0.514 | 0.031 | 0.7 | 0.0 | 0.008 | 50 |
| Gradient Boosting | Stacking | roc_auc | 0.66 | 0.692 | 0.032 | 0.8 | 0.0 | 0.0 | 50 |
| Gradient Boosting | Stacking | bal_acc | 0.635 | 0.632 | -0.004 | 0.6 | 0.0 | 0.878 | 50 |
| Logistic Regression | Stacking | f1 | 0.495 | 0.514 | 0.019 | 0.68 | 0.0 | 0.014 | 50 |
| Logistic Regression | Stacking | roc_auc | 0.672 | 0.692 | 0.019 | 0.76 | 0.02 | 0.0 | 50 |
| Logistic Regression | Stacking | bal_acc | 0.613 | 0.632 | 0.019 | 0.68 | 0.0 | 0.005 | 50 |
| Soft vote (average) | Stacking | f1 | 0.503 | 0.514 | 0.011 | 0.6 | 0.0 | 0.059 | 50 |
| Soft vote (average) | Stacking | roc_auc | 0.693 | 0.692 | -0.002 | 0.42 | 0.08 | 0.096 | 50 |
| Soft vote (average) | Stacking | bal_acc | 0.632 | 0.632 | -0.001 | 0.52 | 0.0 | 0.702 | 50 |
| Stacking | Stacking + FS | f1 | 0.514 | 0.531 | 0.016 | 0.54 | 0.06 | 0.046 | 50 |
| Stacking | Stacking + FS | roc_auc | 0.692 | 0.7 | 0.008 | 0.68 | 0.0 | 0.002 | 50 |
| Stacking | Stacking + FS | bal_acc | 0.632 | 0.644 | 0.013 | 0.52 | 0.06 | 0.066 | 50 |
| Random Forest (scratch) + FS | Stacking + FS | f1 | 0.503 | 0.531 | 0.028 | 0.68 | 0.0 | 0.001 | 50 |
| Random Forest (scratch) + FS | Stacking + FS | roc_auc | 0.688 | 0.7 | 0.013 | 0.74 | 0.0 | 0.0 | 50 |
| Random Forest (scratch) + FS | Stacking + FS | bal_acc | 0.638 | 0.644 | 0.006 | 0.58 | 0.0 | 0.245 | 50 |
