Session metrics (`amq/metrics.py`) on the same 200 held-out listeners per profile as `summary.md`. Rates are pooled over events within a profile. Learners: mean ± 95% CI over 5 training seeds.

### Mean over the five profiles

Recovery time and switches recovered are averaged over the profiles that have hidden switches (drifter, abrupt, explorer). Recovery time counts tracks from a switch up to and including the first positive response in the new style (1 = immediate).

| Agent | skip rate | in true style | recovery time (tracks) | switches recovered | false-switch rate | distinct artists | distinct clusters |
|---|---|---|---|---|---|---|---|
| Q-learning | 0.49 ± 0.01 | 0.53 ± 0.01 | 5.6 ± 0.2 | 0.59 ± 0.01 | 0.32 ± 0.06 | 24.1 ± 0.0 | 5.8 ± 0.2 |
| SARSA | 0.49 ± 0.00 | 0.54 ± 0.00 | 5.6 ± 0.1 | 0.58 ± 0.02 | 0.31 ± 0.02 | 24.1 ± 0.0 | 5.7 ± 0.2 |
| Q-learning, no belief | 0.59 ± 0.02 | 0.35 ± 0.04 | 5.3 ± 0.3 | 0.42 ± 0.07 | 0.30 ± 0.23 | 24.5 ± 0.1 | 6.7 ± 0.9 |
| random | 0.79 | 0.12 | 5.2 | 0.49 | 0.85 | 24.6 | 7.7 |
| content similarity (STAY) | 0.70 | 0.14 | 1.4 | 0.12 | 0.00 | 23.8 | 1.0 |
| skip-streak k=2 | 0.58 | 0.36 | 5.5 | 0.48 | 0.33 | 24.6 | 7.2 |
| sliding-window bandit | 0.76 | 0.19 | 5.4 | 0.53 | 0.84 | 24.6 | 8.0 |
| belief greedy (no learning) | 0.49 | 0.54 | 5.5 | 0.57 | 0.30 | 24.0 | 5.6 |
| oracle | 0.28 | 1.00 | 1.2 | 0.97 | 0.00 | 23.7 | 1.8 |

### Recovery time (tracks) by profile

| Agent | stable | drifter | abrupt | picky | explorer |
|---|---|---|---|---|---|
| Q-learning | – | 4.9 ± 0.2 | 7.0 ± 0.3 | – | 4.8 ± 0.1 |
| SARSA | – | 4.7 ± 0.3 | 7.3 ± 0.2 | – | 4.8 ± 0.2 |
| Q-learning, no belief | – | 4.3 ± 0.3 | 6.9 ± 0.8 | – | 4.7 ± 0.2 |
| random | – | 5.0 | 6.2 | – | 4.5 |
| content similarity (STAY) | – | 1.3 | 1.4 | – | 1.5 |
| skip-streak k=2 | – | 4.4 | 7.4 | – | 4.7 |
| sliding-window bandit | – | 4.4 | 6.9 | – | 4.8 |
| belief greedy (no learning) | – | 4.9 | 6.7 | – | 5.0 |
| oracle | – | 1.2 | 1.2 | – | 1.2 |

### False-switch rate by profile

| Agent | stable | drifter | abrupt | picky | explorer |
|---|---|---|---|---|---|
| Q-learning | 0.19 ± 0.04 | 0.33 ± 0.08 | 0.33 ± 0.05 | 0.36 ± 0.04 | 0.40 ± 0.11 |
| SARSA | 0.19 ± 0.02 | 0.32 ± 0.03 | 0.32 ± 0.04 | 0.34 ± 0.02 | 0.36 ± 0.05 |
| Q-learning, no belief | 0.24 ± 0.28 | 0.27 ± 0.27 | 0.29 ± 0.19 | 0.37 ± 0.20 | 0.33 ± 0.20 |
| random | 0.88 | 0.79 | 0.90 | 0.83 | 0.86 |
| content similarity (STAY) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| skip-streak k=2 | 0.26 | 0.28 | 0.34 | 0.42 | 0.37 |
| sliding-window bandit | 0.82 | 0.88 | 0.88 | 0.79 | 0.82 |
| belief greedy (no learning) | 0.18 | 0.29 | 0.33 | 0.33 | 0.36 |
| oracle | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
