# Does a robot program get tougher if the agent that writes it can break its own robot?

The full write-up of the fault study, December 2026. Simulation only (MuJoCo, Unitree G1 arm with a Dex3 hand), one model
(Claude Sonnet 5.6). The [front page](../README.md) has the short version. The [plan](FAULT_STUDY_PLAN.md) was written before the
first run and lists every later change. All programs, transcripts and scores are in [results/robustness](../results/robustness/README.md).

The code and the analysis were made with an AI assistant (Claude). "The reviewer" below is a second AI agent that checked the plan,
the code and the results.

## Short version

- **Telling the agent about possible faults lowered success on our five-fault benchmark,** from 81.2% with the standard prompt to 69.9%. On the three faults it was told about, success rose from 73.1% to 93.6%.
- **A ready-made tool for switching faults on made up most of that loss, but did not beat the standard prompt** (78.3%, difference to standard unclear).
- **A large part of the damage comes from one safety feature.** To find a wrong joint sensor, many programs touch the table and compare. A soft elbow makes that check report a sensor error that does not exist, and the program then "corrects" healthy sensors.
- **Switching that correction off shows it is part of the cause.** Soft-elbow success of the 34 programs that have it rises from 30.8% to 65.8%, with no detectable reduction in healthy performance. About half of the lost success comes back, so other causes remain.
- **The feature does work for what it was built for.** With a real shoulder sensor error, switching it off lowers success from 95.1% to 70.9%.

## What was done

60 programs written by Claude Sonnet 5.6, 20 per group, in 20 matched blocks (half sorting, half stacking).

| Group | What the agent got |
|---|---|
| normal | the standard prompt |
| warned | the same, plus a note naming three practice faults and saying that others are possible |
| chaos | the same note, plus a ready-made switch for those faults in its test tool and simulator |

All 20 warned programs' agents rebuilt the three practice faults themselves. So chaos against warned compares ready-made with home-made fault testing, not testing with no testing.

- **Practice faults:** limp index finger, shoulder sensor off by 8 degrees, commands 0.4 s late.
- **Exam faults (main measure, equal weights):** limp middle finger, jammed middle finger (held by a stiff servo), wrist sensor off by 15 degrees, slippery surfaces, soft elbow servo (8% stiffness, normal damping and torque limit, gravity support kept).
- Each program ran 50 new layouts per condition. Intervals are 95%, each on its own, from resampling whole blocks.

## 1. Success by group

| Success, % | normal | warned | chaos |
|---|---|---|---|
| Healthy robot | 99.0 | 94.9 | 97.4 |
| Practice faults | 73.1 | 93.6 | 96.8 |
| **Five exam faults** | **81.2** | **69.9** | **78.3** |
| Exam, sorting | 92.2 | 69.2 | 82.9 |
| Exam, stacking | 70.1 | 70.7 | 73.7 |
| Worst exam fault of each program | 60.4 | 18.7 | 40.7 |

Both fault-aware groups became much better on the faults they practised. The lower benchmark score comes from sorting. In stacking the group averages are close, because gains on some faults offset the loss on the soft elbow ([by task](#by-task-exploratory)).

## 2. The three planned comparisons

| Exam score | Points | 95% interval | p, corrected for three (Holm) |
|---|---|---|---|
| chaos − warned | +8.4 | +2.3 to +14.5 | 0.044 |
| chaos − normal | −2.8 | −9.6 to +3.5 | 0.46 |
| warned − normal | −11.2 | −15.1 to −7.7 | 0.013 |

## 3. Without the limp middle finger

27 programs' agents (17 warned, 10 chaos) had tested a limp middle finger with their own code, so it was not a new fault for them.

| Four remaining faults | Points | 95% interval |
|---|---|---|
| chaos − warned | +10.0 | +2.7 to +17.5 |
| chaos − normal | −9.5 | −17.2 to −2.0 |
| warned − normal | −19.5 | −23.6 to −15.7 |

## 4. Single faults

| Success, % | normal | warned | chaos |
|---|---|---|---|
| Limp middle finger | 73.1 | 95.2 | 97.0 |
| Jammed middle finger | 74.0 | 62.1 | 77.6 |
| Wrong wrist sensor | 74.2 | 74.6 | 73.7 |
| Slippery surfaces | 93.0 | 91.5 | 94.4 |
| **Soft elbow** | **91.5** | **26.3** | **48.9** |

- **The result depends on the soft elbow.** Without it: chaos − normal +7.1 [+1.8, +12.3], warned − normal +2.3 [−2.5, +6.5], chaos − warned +4.8 [−1.5, +11.0].
- On the three non-finger faults together, chaos − warned is +8.2 [+1.0, +15.9]. By the planned rule, a claim beyond finger faults is allowed only for this comparison.

### By task (exploratory)

![Success with the standard prompt and with the warning for each exam fault, sorting beside stacking.](media/warning-by-task.svg)

| Success, % | Sorting: standard | warned | change | Stacking: standard | warned | change |
|---|---:|---:|---:|---:|---:|---:|
| Limp middle finger | 91.60 | 98.80 | +7.20 | 54.60 | 91.60 | +37.00 |
| Jammed middle finger | 94.60 | 58.80 | −35.80 | 53.40 | 65.40 | +12.00 |
| Wrong wrist sensor | 79.80 | 73.00 | −6.80 | 68.60 | 76.20 | +7.60 |
| Slippery surfaces | 98.80 | 97.80 | −1.00 | 87.20 | 85.20 | −2.00 |
| Soft elbow | 96.40 | 17.40 | −79.00 | 86.60 | 35.20 | −51.40 |
| **All five** | 92.24 | 69.16 | −23.08 | 70.08 | 70.72 | +0.64 |
| Without the soft elbow | 91.20 | 82.10 | −9.10 | 65.95 | 79.60 | +13.65 |

Ten programs per cell and 50 layouts per fault. The soft elbow lowered warned success in both tasks. The jammed middle finger did so in sorting only. This breakdown was made after the results were known. It describes these programs. We did not test whether the effect of the warning differs between the tasks, so we make no claim about a general difference.

### Elbow check

The planned elbow fault kept its gravity support by mistake. The version originally intended (gravity support largely removed) was tested afterwards, with a [reading rule](../scripts/fault_study/ELBOW_READING_RULE.md) written before its scores were seen.

| Success, % | normal | warned | chaos | warned − normal |
|---|---|---|---|---|
| Soft elbow, as planned | 91.5 | 26.3 | 48.9 | −65.2 [−76.8, −52.6] |
| Without gravity support, as intended | 90.3 | 28.0 | 53.9 | −62.3 [−74.5, −49.8] |
| Five faults with the intended version | 80.9 | 70.3 | 79.3 | −10.6 [−14.5, −7.1] |

Warned programs scored lower under both elbow settings, and the overall loss remains.

**Three extra faults, reported only.** Jammed index finger 83.0 / 65.4 / 71.1 (normal / warned / chaos), locked wrist roll 9.1 / 11.0 / 4.3, locked wrist pitch 24.0 / 19.4 / 14.0. Mean: warned − normal −6.8 [−13.2, 0.0], chaos − normal −8.9 [−15.5, −2.7]. Chaos testing did not make programs tougher in general.

**Choosing among normal programs.** Could one write eight programs with the standard prompt and keep the best? Keeping the one with the best healthy score gives an expected exam success of 81.8%, against 81.2% for a random one of the eight, a gain of 0.6 points. Keeping the one with the best practice-fault score gives 79.2%.

## 5. Why: switching the sensor correction off

34 programs (19 warned, 15 chaos, 0 normal) touch the table to estimate a sensor error. The reviewer chose them from the code alone, without scores ([its labels](../scripts/fault_study/correction_off/blind_sensor_labels.tsv)). In the changed version the estimated error always reads zero. Nothing else changes. Changes, measures and reading rules were [fixed](../scripts/fault_study/correction_off/PLAN.md) before any changed program ran.

| 34 programs, % | Original | Correction off | Change |
|---|---|---|---|
| **Soft elbow** | **30.8** | **65.8** | **+34.9 [+23.6, +46.8]** |
| Healthy robot (required control) | 96.1 | 96.2 | +0.1 [−0.1, +0.4] |
| Real shoulder sensor error (control) | 95.1 | 70.9 | −24.2 |

- **Fooled often:** with the soft elbow, the original programs applied a false correction of 2 degrees or more in 61.1% of layouts. On a healthy robot it was 0.6%.
- **Planned reading:** net rescue is +34.9 points [+23.8, +46.6], so the correction causes part of the soft-elbow failures.
- **Where (exploratory):** in the 1,038 layouts with a false correction, success goes from 3.4% to 60.7%. In the 662 without one it stays the same (73.9% and 73.7%).
- **Group gap (exploratory):** with these programs changed, warned − normal under the soft elbow shrinks from −65.2 to −27.7 [−40.9, −16.3]. A clear gap remains.
- Not every program recovers: two still solve nothing with the correction off.

### How much came back

Two scripts answer this slightly differently. Both answers are right, and both mean "about half".

| Calculation | Share of the lost success | Script | 95% interval |
|---|---|---|---|
| Raw: gain with the soft elbow ÷ loss to the soft elbow | 53.51%, printed as 54% | [evaluate_fix.py](../scripts/fault_study/correction_off/evaluate_fix.py) | none was computed |
| Healthy-adjusted: the same, minus the small gain on the healthy robot | 53.42%, printed as 53.4% | [recheck.py](../scripts/fault_study/correction_off/recheck.py) | **40% to 66%**, not planned, added afterwards |

The loss is 96.12 − 30.82 = 65.29 points. The gain with the soft elbow is 34.94 points, and on the healthy robot 0.06 points. The second calculation follows the plan's "net rescue", which removes any general effect of the change.

**What `correction_deg` means in [measured.json](../results/robustness/correction_off/measured.json).** For the original programs it is the largest correction held at any time. For the versions with the correction off it is the correction really applied, which is 0.0 in all 5,100 layouts. A comment at the top of evaluate_fix.py calls it "the one it would have used" for those versions. That comment is wrong. We left it because the script is locked. It changes no result, since the script reads this field for the original programs only.

**Measured directly in one program (added after the main results, exploratory).** One of the 34 programs, [p29](../results/robustness/controllers/frag_sonnet_sort_warned_b03.py) (sorting, warned, block 3), was run again on all 50 layouts in six cases, with its motion recorded. All 300 outcomes and durations equal the saved ones. The program decides that it touched the table when the hand stays more than 5 mm above where it was sent, or when a finger bends.

| When it first believed it touched the table | Hand really on the table | Middle hand height |
|---|---|---|
| Healthy robot | 50 of 50 layouts | on the table |
| Soft elbow | **0 of 50 layouts** | 51 mm above it |
| Wrong shoulder sensor | 46 of 50 layouts | on the table |

With the soft elbow it then corrected a healthy shoulder sensor by 12.6 degrees in all 50 layouts, the largest error its search allows (0.22 rad). This shows the mechanism in one chosen program, not how common it is. [Video](media/two_faults_p29_realistic.webp), [measurements](../results/robustness/p29_summary.json), [scripts](../scripts/fault_study/video/).

This was tested in one simulation, for one fault. The changed programs were not run on the other exam faults, so there is no corrected five-fault score.

## 6. Can Claude Opus 5.6 see this from the code? (two side experiments, exploratory)

These are two different kinds of evidence.

**Without a hint.** Opus read all 60 programs and predicted their survival, before any valid exam score existed.
- By the locked rule, it was *not* shown to tell programs apart: rank correlation +0.22 [−0.08, +0.46], p = 0.10. "Shorter code is better" did as well (+0.24).
- But it named the soft elbow as the biggest weakness of 25 of the 34 table-touch programs and 1 of the other 26. All 25 reasons describe a false contact or a false offset. The counting was done after the scores were known.

**With our explanation given to it.** Opus predicted what switching the correction off would do. Its agreement with our explanation is no evidence for it (it said "can be fooled" for all 34).

| 34 programs | Rank correlation inside task and group | p, corrected for two |
|---|---|---|
| Which programs get a false correction | +0.47 [+0.11, +0.73] | 0.018 |
| Which programs work with the correction off | +0.22 [−0.29, +0.62] | 0.23 |

By the locked rules it can tell which programs are fooled, but not which ones recover, so the predictions do not count as useful. Its average error (19.8 points) was clearly smaller than that of "nothing improves" (34.9), but not clearly smaller than that of "full recovery" (30.5) or of its own earlier answers (26.9). For which programs are fooled, those earlier answers ranked them just as well (+0.49).

## 7. Checks and remaining errors

- **All of this in one command:** `python3 scripts/verify_study.py` checks that nothing is missing, that repeated runs agree, and that every recorded error has its retry.
- **Main scoring:** 27,000 of 27,000 episodes, none missing. 21,255 episodes could be compared with the void first scoring and all were identical. Separate code gave the same numbers.
- **Switched-off runs:** 8,500 episodes, 0 errors. The 3,400 with original programs repeat the main scoring exactly. Separate code gave the same numbers.
- **Time limit:** one slow program (stacking, chaos, block 14) hit the 60-second limit in 14 episodes: three in the main scoring, eight with an extra fault and three on the selection layouts. Repeated alone, 13 hit it again and one ended without success. They count as failures. `check_scoring.py` lists the three as "to run once more" beside `PROBLEMS: 0`, because it checks completeness and does not know the [retries](../results/robustness/correction_off/retries.json). If the three in the main scoring were successes, no conclusion would change.
- **Published copy:** the scripts here were run on the files here and give the same results. File paths were changed for the new folders, and personal folder paths were removed from the transcripts. The programs themselves are unchanged.

## 8. What went wrong, and what was done

- **The first exam scoring was void.** A memory bug broke it. Everything was scored again from the start. The void scores are not published here.
- **The scorer trusts old result files.** `score_faults.py` reuses every file it finds, even if the program was missing or different then. The published scores are not affected: they hold no result of a missing program, the programs have their recorded checksums, and 3,400 episodes repeated later were identical. New scoring should use [score_checked.py](../scripts/fault_study/score_checked.py), which refuses such files.
- **The elbow fault was not built as intended.** The reviewer found it. It was relabelled, and the intended version was tested (section 4).
- **The study used up the shared computer's memory** once, because the agents' own scripts started too many processes. Two runs were lost ($1.54) and repeated, and a memory guard was added.
- **The memory guard stopped 39 agent scripts in 13 runs** (normal 17 in 6 runs, chaos 12 in 4, warned 10 in 3). All runs stay in the data.
- **The plan understates an older problem.** It says that 10 of the 33 earlier runs had seen their test conditions and 9 had practised on them. A [full audit](EARLIER_STUDIES.md#correction) later found 14 and 11.
- **The lock of the second set of predictions was written about a minute late,** before any changed program had run.
- **API spending: $97.80 in total,** test runs and lost runs included.

## 9. What can and cannot be claimed

**Can:**
- In this setup, a warning about three faults lowered success on our five-fault benchmark, and a ready-made fault tool did better than the warning alone.
- A correction built for one fault caused about half of the damage under another fault.

**Cannot:**
- That chaos testing beats the standard prompt.
- That programs were tested only on faults they had never seen.
- That this holds on real hardware, for other models, tasks or prompts.
- That the correction explains the whole difference between the groups.
- That the warning affects sorting and stacking differently in general.
- That this is the first study of its kind.

## Files

| What | Where |
|---|---|
| Plan, with every later change | [FAULT_STUDY_PLAN.md](FAULT_STUDY_PLAN.md) |
| Programs, transcripts, scores, lock files | [results/robustness](../results/robustness/README.md) |
| Running, scoring and analysis | [REPRODUCE.md](REPRODUCE.md), [scripts/fault_study](../scripts/fault_study/README.md) |
| Correction switched off (section 5) | [plan and code](../scripts/fault_study/correction_off/), [data](../results/robustness/correction_off/) |
| Predictions by Opus 5.6 (section 6) | [plan and code](../scripts/fault_study/prediction/), [data](../results/robustness/prediction/) |
| Faults, sandbox views, prompts | [faults.py](../src/dexcoder/faults.py), [exam_faults.py](../src/dexcoder/exam_faults.py), [agent_view.py](../src/dexcoder/agent_view.py), [prompts.py](../src/dexcoder/prompts.py) |
