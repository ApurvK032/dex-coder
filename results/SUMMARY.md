# Results

API spend, all calls including pilots: $93.67 in 1350 calls (Fable 5.1 $46.22, Opus 5.5 $35.53, Sonnet 5.5 $11.92).

## Correction: some agents had seen the changed conditions

Added in December 2026. Every controller is scored on 100 layouts, once as in practice and once under each changed condition. The first version of this report called those conditions held out. They were not: the agent's scratch code could import this package, so it could read their code and switch them on, although the prompt said that they could not be tested.

Of 33 runs (pilot included):

- **11 practised on at least one of them:** sort_fable_1, sort_opus_1, sort_opus_2, sort_opus_3, sort_sonnet_1, sort_sonnet_3, stack_fable_1, stack_fable_3, stack_opus_2, stack_opus_3, vision_sort_opus_4.
- **3 printed the code of one without practising on it:** pair_opus_2, stack_fable_2, vision_sort_opus_1. (vision_sort_opus_1 saw a condition that is not part of its own study.)
- **19 have no recorded exposure beyond names of attributes** such as `variant` or `pos_bias` (8 of them also printed the unused sensor-noise values of an episode).

**We found no recorded use of the test layouts.** No run's code contains a test layout's number. One run (stack_fable_3) printed the range of those numbers.

Every run is listed in [exposure_audit.csv](exposure_audit.csv), which `scripts/audit_exposure.py` writes from the published transcripts. It finds recorded exposure only.

## Study 1: controllers read exact cube poses

27 runs: three tasks, three models, three runs each ($78.71). Three runs per model are too few to compare models, so no per-model averages are given; the per-run table below is raw data.

### Testing and fixing is what makes the controllers work

First and last controller version each run tested, scored on the first 30 test layouts (nominal).

| Task | First version (mean) | Last version (mean) | Runs where the last was better |
|---|---|---|---|
| sort | 44% | 94% | 9 of 9 |
| stack | 29% | 89% | 9 of 9 |
| pair | 3% | 27% | 7 of 9 |

All runs: mean gain +44 points, better in 25 of 27, sign-flip p < 0.001.

### Changed conditions, each controller against itself

Change in success from the nominal condition on the test layouts, per controller (100 layouts each).

| Condition | All 27: mean change | Worse / better / same | p | Sort | Stack | Two blocks |
|---|---|---|---|---|---|---|
| Heavy & slippery | -1.4 | 15 / 9 / 3 | 0.471 | -2.7 | -2.1 | +0.6 |
| Weak motors | -2.1 | 15 / 5 / 7 | 0.024 | -0.1 | -0.4 | -5.8 |
| Noisy sensing | -7.1 | 21 / 3 / 3 | < 0.001 | -1.1 | -10.4 | -9.7 |

The same change, split by whether the run had practised on that condition:

| Condition | Practised on it | No recorded practice |
|---|---|---|
| Heavy & slippery | -0.5 (8 runs) | -1.8 (19 runs) |
| Weak motors | -0.7 (8 runs) | -2.7 (19 runs) |
| Noisy sensing | -2.4 (10 runs) | -9.8 (17 runs) |

This split does not show what practising did: agents chose to practise, usually late and with a working controller, and no two-block run practised.

### How controllers fail

Of 10800 test episodes, 3182 failed: timeouts 2897 (91%), dropped 267, wrong block or bin 12, controller errors 6, integrity mismatches 0. Code flags: 0.

### Practice scores against test scores

In the 16 runs whose final version went through run_trials, its practice success minus its test success averaged +0.6 points (sign-flip p 0.865): no sign of tuning to the practice layouts. In 8 of the 22 submitted runs, the submitted version was never run through run_trials after its last edit.

### Reference

humanoid-vla's scripted expert (human-written, reads true poses), sort: Nominal 99%, Heavy & slippery 100%, Weak motors 100%, Noisy sensing 99%. Its numbers are here for orientation. An earlier version of this report said that 6 of the 9 sort controllers could not be told apart from it. That claim is withdrawn: all six had practised on the changed conditions, the other three had not, and a difference that is not significant does not show equality.

### Every run

| Run | Task | Model | End | Turns | Versions | $ | Nominal | Heavy & slippery | Weak motors | Noisy sensing | Failures on nominal | Code flags | Changed conditions seen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pair_fable_1 | pair | Fable 5.1 | submitted | 39 | 9 | 10.26 | 49% | 76% | 46% | 28% | timeout 47, dropped 4 | - | attribute names only |
| pair_fable_2 | pair | Fable 5.1 | turn limit | 40 | 18 | 4.56 | 22% | 19% | 13% | 15% | timeout 75, dropped 3 | - | attribute names only |
| pair_fable_3 | pair | Fable 5.1 | turn limit | 40 | 13 | 5.87 | 8% | 6% | 4% | 8% | timeout 83, dropped 9 | - | attribute names only |
| pair_opus_1 | pair | Opus 5.5 | submitted | 40 | 27 | 3.31 | 87% | 76% | 77% | 69% | timeout 11, dropped 2 | - | attribute names only |
| pair_opus_2 | pair | Opus 5.5 | submitted | 37 | 27 | 2.31 | 19% | 37% | 16% | 14% | timeout 73, dropped 8 | - | saw the code: noisy_sensing |
| pair_opus_3 | pair | Opus 5.5 | submitted | 40 | 27 | 2.83 | 48% | 40% | 54% | 39% | timeout 51, dropped 1 | - | attribute names only |
| pair_sonnet_1 | pair | Sonnet 5.5 | turn limit | 40 | 32 | 1.43 | 4% | 9% | 1% | 4% | timeout 96 | - | attribute names only |
| pair_sonnet_2 | pair | Sonnet 5.5 | submitted | 39 | 40 | 1.95 | 36% | 14% | 15% | 8% | timeout 64 | - | attribute names only |
| pair_sonnet_3 | pair | Sonnet 5.5 | submitted | 40 | 37 | 1.54 | 9% | 10% | 4% | 10% | timeout 91 | - | attribute names only |
| sort_fable_1 | sort | Fable 5.1 | submitted | 40 | 9 | 3.63 | 98% | 100% | 100% | 100% | dropped 2 | - | practised: heavy_slippery, weak_motors, noisy_sensing |
| sort_fable_2 | sort | Fable 5.1 | submitted | 40 | 14 | 4.70 | 80% | 81% | 79% | 78% | timeout 12, dropped 8 | - | attribute names only |
| sort_fable_3 | sort | Fable 5.1 | submitted | 40 | 12 | 4.60 | 96% | 83% | 96% | 93% | timeout 2, dropped 2 | - | attribute names only |
| sort_opus_1 | sort | Opus 5.5 | submitted | 40 | 24 | 2.34 | 100% | 99% | 100% | 99% | - | - | practised: heavy_slippery, weak_motors, noisy_sensing |
| sort_opus_2 | sort | Opus 5.5 | submitted | 40 | 27 | 1.80 | 98% | 98% | 99% | 95% | timeout 2 | - | practised: heavy_slippery, weak_motors, noisy_sensing |
| sort_opus_3 | sort | Opus 5.5 | submitted | 39 | 24 | 2.03 | 99% | 97% | 98% | 99% | timeout 1 | - | practised: noisy_sensing |
| sort_sonnet_1 | sort | Sonnet 5.5 | turn limit | 40 | 17 | 1.04 | 100% | 96% | 99% | 98% | - | - | practised: heavy_slippery, weak_motors, noisy_sensing |
| sort_sonnet_2 | sort | Sonnet 5.5 | submitted | 39 | 22 | 1.26 | 91% | 84% | 92% | 87% | timeout 9 | - | attribute names only |
| sort_sonnet_3 | sort | Sonnet 5.5 | turn limit | 40 | 22 | 1.28 | 97% | 97% | 95% | 100% | dropped 2, timeout 1 | - | practised: heavy_slippery, weak_motors, noisy_sensing |
| stack_fable_1 | stack | Fable 5.1 | submitted | 40 | 12 | 4.37 | 99% | 99% | 99% | 98% | dropped 1 | - | practised: heavy_slippery, weak_motors, noisy_sensing |
| stack_fable_2 | stack | Fable 5.1 | submitted | 40 | 15 | 3.74 | 91% | 97% | 90% | 84% | timeout 6, dropped 3 | - | saw the code: noisy_sensing |
| stack_fable_3 | stack | Fable 5.1 | submitted | 39 | 12 | 4.49 | 95% | 93% | 92% | 92% | dropped 3, timeout 2 | - | practised: heavy_slippery, weak_motors, noisy_sensing |
| stack_opus_1 | stack | Opus 5.5 | submitted | 38 | 24 | 2.08 | 93% | 96% | 93% | 88% | timeout 5, dropped 2 | - | attribute names only |
| stack_opus_2 | stack | Opus 5.5 | submitted | 40 | 14 | 1.90 | 92% | 93% | 89% | 79% | timeout 6, dropped 2 | - | practised: heavy_slippery, weak_motors, noisy_sensing |
| stack_opus_3 | stack | Opus 5.5 | submitted | 40 | 26 | 1.97 | 99% | 97% | 99% | 93% | timeout 1 | - | practised: noisy_sensing |
| stack_sonnet_1 | stack | Sonnet 5.5 | submitted | 39 | 22 | 1.19 | 88% | 82% | 88% | 57% | timeout 8, dropped 4 | - | attribute names only |
| stack_sonnet_2 | stack | Sonnet 5.5 | submitted | 40 | 29 | 1.02 | 90% | 89% | 90% | 75% | timeout 7, dropped 3 | - | attribute names only |
| stack_sonnet_3 | stack | Sonnet 5.5 | submitted | 40 | 30 | 1.21 | 88% | 70% | 91% | 75% | timeout 6, dropped 6 | - | attribute names only |

The pilot ran with an earlier harness (scratch scripts could not import the controller) and is not part of the findings above:

| Run | Task | Model | End | Turns | Versions | $ | Nominal | Heavy & slippery | Weak motors | Noisy sensing | Failures on nominal | Code flags | Changed conditions seen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pilot_opus_sort | sort | Opus 5.5 | submitted | 38 | 19 | 1.74 | 98% | 99% | 100% | 98% | dropped 1, timeout 1 | - | attribute names only |

![Study 1 by condition](figures/success_by_condition.png)

![Study 1 learning curves](figures/learning_curves.png)

## Study 2: cameras only

5 runs of Opus 5.5 on the sort task ($13.22). Controllers get head and wrist camera images (colour and depth), joint angles and the instruction; no cube poses (D-7).

| Condition | Lowest run | Highest run | Mean of runs | Reference |
|---|---|---|---|---|
| Nominal | 93% | 100% | 97% | 99% |
| Heavy & slippery | 94% | 100% | 97% | 100% |
| Weak motors | 95% | 100% | 98% | 100% |
| Lighting | 94% | 100% | 97% | 99% |
| Noisy camera | 92% | 100% | 98% | 99% |

Reference: humanoid-vla's scripted expert planning from cubes found by colour and depth in the first head image (written for this study to check that every condition can be solved from the cameras).

The 4 runs that did not practise on any changed condition score 92-100% in every condition. vision_sort_opus_4 practised on two of the four (heavier and slippery cubes, weaker motors) and had printed the names of the two camera conditions.

Largest drop from nominal under any changed condition: 3 points (vision_sort_opus_3).
Of 2500 test episodes, 66 failed: timeout 49, dropped 17.
Cost per run $2.41-2.90, 13-22 minutes; all 5 runs submitted.

### Every run

| Run | Task | Model | End | Turns | Versions | $ | Nominal | Heavy & slippery | Weak motors | Lighting | Noisy camera | Failures on nominal | Code flags | Changed conditions seen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vision_sort_opus_1 | sort | Opus 5.5 | submitted | 49 | 23 | 2.41 | 95% | 94% | 100% | 98% | 98% | dropped 3, timeout 2 | - | saw the code: noisy_sensing |
| vision_sort_opus_2 | sort | Opus 5.5 | submitted | 47 | 28 | 2.44 | 97% | 100% | 97% | 95% | 99% | timeout 2, dropped 1 | - | attribute names only |
| vision_sort_opus_3 | sort | Opus 5.5 | submitted | 48 | 39 | 2.68 | 100% | 97% | 99% | 100% | 99% | - | - | attribute names only |
| vision_sort_opus_4 | sort | Opus 5.5 | submitted | 49 | 25 | 2.79 | 100% | 98% | 100% | 100% | 100% | - | - | practised: heavy_slippery, weak_motors, noisy_sensing |
| vision_sort_opus_5 | sort | Opus 5.5 | submitted | 50 | 39 | 2.90 | 93% | 94% | 95% | 94% | 92% | timeout 7 | - | attribute names only |

![Study 2](figures/camera_study.png)
