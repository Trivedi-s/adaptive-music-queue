# Gamma ablation (H2)

20000 episodes per condition; 5 training seeds; 200 held-out listener seeds per profile. Alpha=0.02; same epsilon schedule and paired training/evaluation seeds across gamma conditions.
Outcome: undiscounted 25-track session return; mean +/- 95% t CI over training seeds.
The interval reflects training-seed variation, not all sources of uncertainty.

| Method | gamma | stable | drifter | abrupt | picky | explorer |
|---|---|---|---|---|---|---|
| q_learning | 0.0 | 12.375 +/- 0.326 | 7.488 +/- 0.411 | 5.932 +/- 0.411 | -0.395 +/- 0.286 | 0.337 +/- 0.574 |
| q_learning | 0.5 | 12.634 +/- 0.355 | 7.716 +/- 0.609 | 5.845 +/- 0.542 | 0.206 +/- 0.413 | 0.389 +/- 0.276 |
| q_learning | 0.9 | 12.392 +/- 0.528 | 7.342 +/- 0.625 | 5.798 +/- 0.840 | -0.180 +/- 0.528 | 0.467 +/- 0.445 |
| sarsa | 0.0 | 12.400 +/- 0.373 | 7.572 +/- 0.378 | 5.619 +/- 0.512 | -0.448 +/- 0.446 | 0.354 +/- 0.513 |
| sarsa | 0.5 | 12.548 +/- 0.386 | 7.506 +/- 0.352 | 5.676 +/- 0.729 | -0.295 +/- 0.280 | 0.346 +/- 0.335 |
| sarsa | 0.9 | 12.508 +/- 0.371 | 7.628 +/- 0.386 | 5.979 +/- 0.204 | 0.092 +/- 0.576 | 0.532 +/- 0.439 |

## Paired differences versus gamma=0

Positive values favor the longer horizon. H2 concerns abrupt and explorer.

| Method | gamma | Profile | Mean difference | 95% CI half-width |
|---|---|---|---|---|
| q_learning | 0.5 | abrupt | -0.086 | 0.649 |
| q_learning | 0.5 | explorer | 0.052 | 0.445 |
| q_learning | 0.9 | abrupt | -0.134 | 1.028 |
| q_learning | 0.9 | explorer | 0.130 | 0.474 |
| sarsa | 0.5 | abrupt | 0.057 | 0.852 |
| sarsa | 0.5 | explorer | -0.008 | 0.302 |
| sarsa | 0.9 | abrupt | 0.360 | 0.679 |
| sarsa | 0.9 | explorer | 0.178 | 0.390 |

## Shared-selector bandit control

Same held-out listeners, epsilon=0.1, window=10; online updates remain enabled. One paired evaluation, not a training-seed CI. Neither baseline reads hidden state.

| Agent | stable | drifter | abrupt | picky | explorer |
|---|---|---|---|---|---|
| original bandit | -9.495 | -9.060 | -10.210 | -12.773 | -11.777 |
| selector-based bandit | -4.855 | -5.112 | -5.810 | -9.430 | -6.910 |

Do not compare the old uniform-within-cluster bandit to selector-based RL as if the low-level track selection were identical. This control isolates that difference.
Gamma=0 is a myopic TD learner over macro-actions, not identical to the cluster bandit.

## Interpretation

All eight paired-difference intervals for abrupt/explorer include zero. H2 is therefore
not supported under this simulator and 20,000-episode training budget. This is not a
proof that long-term effects are absent. The five-seed intervals are exploratory, with
no multiple-comparison adjustment, and cover training randomness rather than all uncertainty.
Shared-selector bandit returns improve in every profile, showing that low-level song
selection affects baseline comparisons; they still fall below the original TD results.
