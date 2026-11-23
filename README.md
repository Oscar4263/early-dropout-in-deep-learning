# Early dropout on a regression problem (California Housing)

In this notebook I implement a way of testing early dropout on a regression problem. The idea comes from https://arxiv.org/pdf/2303.01500. Here is what I did:

## Setup

- **Dataset:** California Housing (20,640 samples, 8 features, target = median house value). 60 / 20 / 20 train / val / test split, features and target standardized with train statistics.
- **Model:** MLP with 2 hidden layers and a dropout layer after each one.
- **Training:** MSE loss, Adam (lr = 1e-3) with cosine decay and no warmup, batch size 128, dropout rate 0.1.
- **Metric:** R² (final values are averaged over the last 5 epochs).
- **Early dropout:** dropout is active for the first `frac × epochs` epochs, then switched off (`frac = 0` means no dropout, `frac = 1` means standard dropout).

## What I did

1. **Calibration.** Early dropout is meant to help models that *underfit*, so I first looked for an underfitting regime. I trained MLPs of width 8, 16, 32 and 64 for 10, 20, 50 and 100 epochs, with and without standard dropout, over 10 seeds. A configuration counts as underfitting if standard dropout lowers validation R² for every seed (delta ≤ -0.5 points). I picked **width = 32, 50 epochs**: the largest and longest underfitting configuration.

2. **Early dropout grid.** On that configuration I trained with early dropout fractions of 0%, 5%, 10%, 20%, 30%, 50% and 100% of training (5 seeds each). Gains are paired by seed against the no-dropout run, with 95% confidence intervals (Student t).

3. **Batch size.** Same model, same fractions and seeds, with batch sizes from 8 to 512. I checked which batch sizes are still in the underfitting regime (64 to 512 are) and compared early dropout gains there. Since epochs are fixed, the number of optimizer updates changes with batch size.

## Results

- Standard dropout costs about 1.4 points of validation R² in this regime, so the model is capacity-limited.
- Early dropout does not help: validation R², test R² and training loss all get slightly worse on average, and the effect grows with the fraction of early dropout. No fraction shows a significant improvement.
- With batch sizes 256 and 512, the picture is the same but more clear-cut: for example at 512, 10% early dropout gives a lower validation and test R² and a higher training loss, with confidence intervals that exclude 0.
- At batch size 64, small fractions (5 to 20%) have almost no effect.

In this underfitting setup, early dropout is at best neutral and otherwise harmful.

## Files

- `california_housing.ipynb`: full code, tables and plots.
- `resultats/`: one CSV per run, generated when running the notebook (existing runs are skipped).

## Requirements

`torch`, `scikit-learn`, `pandas`, `matplotlib`. The dataset is downloaded by scikit-learn on first run (internet required).
