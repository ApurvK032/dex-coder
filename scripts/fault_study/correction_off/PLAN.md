# Side experiment 2: switching off the sensor correction, and can an AI predict what that does?

Exploratory. Approved on 25 December 2026, about 00:10, with at most $3.13 and at most $100 for the whole project. Separate from the main study: no file, score,
analysis or claim of the main study changes because of it.

## What was known when this was designed

The original exam results had been seen: with the soft elbow, normal programs solved 91.5%, warned 26.3%, chaos 48.9%. So had each program's soft-elbow
score. No run with a switched-off correction existed. The idea that a soft elbow fools the table-touch step was formed after seeing those scores.

**Two different kinds of evidence, never to be mixed:**
1. *Unprompted diagnosis (first prediction experiment, locked 24 December, 22:10, before any valid exam score existed).* Opus was told about the five faults but not about
   any suspected cause. It named the soft elbow as the biggest vulnerability for 25 of the 34 table-touch programs and for 1 of the other 26. All 25 reasons describe
   a false contact or a false offset. The text was locked before the scores; the counting was done after they were seen.
2. *This experiment.* Opus is told the suspected cause. A "yes" here is no evidence for it. Only differences between programs count.

## The programs

All 34 programs that an outside reviewer labelled B (table contact) or C (start pose and table contact) from the code alone, without scores
(`blind_sensor_labels.tsv`): 19 warned, 15 chaos, 0 normal. All are run, whatever Opus predicts. Predictions are never used to choose programs.

## The intervention (free, no API)

*Rule, the same for all:* each program keeps its estimate of the sensor error in one variable (list `VARIABLE` in `predict_fix.py`, fixed before any request). In the
version "correction off" that variable always reads zero, whatever is measured, assumed or tried, and a copy of the same estimate that is used in the same step to
shift a command or a pose is zero as well. The touching motion, finger and delay tests, retries and other compensation stay.
Every change is checked by hand, listed, and locked before any run with a switched-off correction. If a program cannot be changed by this rule, that is reported.

*Runs:* layouts 320000-320049, one process per layout as in the main scoring, for each program
- original, soft elbow and healthy: also records the largest correction held at any time. These runs must repeat the outcomes of the main scoring exactly.
- correction off, soft elbow.
- correction off, healthy robot: **mandatory control**. Switching off must not cost much on a healthy robot.
- correction off, real wrong shoulder sensor (8 degrees): control in the other direction. Here switching off should hurt, or the switch does nothing.

*Measures:* wrong correction = 2 degrees or more on any joint at any time, while the sensors are correct. Net rescue = change with the soft elbow minus change on the healthy robot.

*Reading rule:*
- "The sensor correction causes part of the soft-elbow failures" needs a mean net rescue with its 95% interval above zero.
- The share of the lost success that comes back says how much. Below one half, other causes matter more, and that is said.
- The guess is wrong if wrong corrections are rare with the soft elbow, or if switching off does not raise soft-elbow success.
- Nothing here explains the difference between the groups by itself: normal programs have no such correction.

## The predictions

Claude Opus 5.6, effort medium, one request per program, batch, fresh context, no tools. It gets the same robot and task description and the same program text without
comments as in the first experiment, the soft elbow as it really is, and the questions in `predict_fix.py`. It does not get groups, scores, failure rates, transcripts,
earlier predictions or conclusions. At most 6,000 tokens per answer, thinking included. Sent at 01:15 at the latest; unfinished requests are cancelled at 02:45.
An answer that is cut off, refused or invalid stays missing and is reported.

*Main numbers (two, Holm-corrected):* Spearman's rank correlation inside the four task-and-group cells, averaged, of predicted and measured
(a) share of layouts with a wrong correction, (b) soft-elbow success with the correction off. "Opus can tell" needs a value above zero with p < 0.05.

*Three simple rules to beat:* (1) Opus's own earlier answers, read as "everything lost comes back"; (2) full recovery to the measured healthy success;
(3) no improvement at all. Rules 2 and 3 use measured scores that Opus did not get, which makes them harder to beat.
"Useful" needs (b) to be told apart and smaller errors than all three rules, each with the interval of the difference below zero.

*Also reported:* net rescue, healthy predictions, inside each task, all programs together, mean errors, every program.

*Limits written before any answer:* with 34 programs only a correlation of about 0.45 or more is found reliably. If nearly all programs recover, or none, a rank
correlation says little. Net rescue largely repeats the loss already measured, so it is not a main number. One model, one answer per program, simulation only.

## Order

1. This plan, labels, scripts, tests and prompts are locked. 2. One test request with a program outside the study; it may change only the answer length limit downwards.
3. The batch is sent. 4. The answers are locked. 5. The changed programs are checked and locked. 6. After all other scoring, the runs. 7. Evaluation.
If time gets short, the free intervention comes first and the predictions are dropped.
