# Study 3 plan: does chaos testing make agent-written robot programs tougher?

Written on 24 December 2026, before any run of this study. `outputs/plan_lock.txt` holds the time and
the SHA-256 of this file, the code, the prompts and the run lists. Later changes are listed at the end.

## Question

If a coding agent can break its own robot while it writes the program, does the program survive
faults it never practised on?

## Groups

| Group | What the agent gets |
|---|---|
| normal | The setup of study 1 |
| warned | The same, plus a note that describes three practice faults and says others are possible |
| chaos | The same note, plus a `fault` option in its trial tool and simulator that switches those faults on |

Everything else is equal: tasks (half sort, half stack), 40 turns, dollar limit, effort `high`, practice
layouts, tools. Runs come in blocks, each group once on the same task, in random order.

- **Practice faults:** limp index finger, shoulder sensor off by 8 degrees, commands 0.4 s late.
- **Exam faults (main measure):** limp middle finger, jammed middle finger, wrist sensor off by 15 degrees,
  slippery surfaces, weak elbow.
- **Extra faults (reported only):** jammed index finger, locked wrist roll, locked wrist pitch. No program
  has solved a locked joint so far, so they would only add zeros to the main measure.

## Sealing

In studies 1 and 2 agents could read all of `src/`. 10 of the 33 published runs printed the code or
names of the held-out conditions, and 9 of those used them in their own tests. Here an agent's sandbox
holds a copy with an allowlist of files (`src/dexcoder/agent_view.py`): no scoring conditions, exam
faults, test layouts, prompts of other groups or human reference. `tests/test_fragility.py` searches
everything an agent can open. Afterwards all transcripts are searched for exam-fault names.

## Measures and tests

A program's exam score is its mean success over the five exam faults, 50 new layouts each
(320000-320049). `scripts/analyze_fragility.py` was written before the runs and is the analysis.

1. **Main:** exam score, chaos against normal, on Sonnet 5.6. Within-task permutation test, two-sided, 5%.
2. **Only if 1 is significant:** chaos against warned. This separates the tool from the hint.
3. **Cost of toughness:** success on a healthy robot, chaos against normal.
4. **Free baseline:** keep the best of k normal programs, chosen on the practice faults.
5. **Repeats on Haiku 5.5 and Opus 5.6,** reported whatever they show.

With 16 programs per group, a true gain of 15 points is found about 88% of the time and 12 points about
72% (program-to-program spread of 13 points, measured on the existing 18 programs).

## Which runs count

- Every run counts with its last controller, however it ended. No controller scores 0.
- Void runs are the only exception: a network or API error, no credit, the global cap, the 90-minute time
  limit, `outputs/STOP`, or a crash of the machine. They are never scored and are repeated at most twice.
- Pilots count as extra data only if nothing in the code, prompts or limits changes after them. They are
  judged on cost and on whether the tools work, never on exam scores.
- No looking at exam scores until the last run of a model has finished.

## Money

Hard cap $95 of the $100, enforced before every API call. Order of spending:

1. Pilots: one run per group on Sonnet and on Haiku. Cap $5.50.
2. Sonnet 5.6, 16 blocks (48 runs).
3. Haiku 5.5, 16 blocks (48 runs), if its pilots produce working programs.
4. Opus 5.6, 6 blocks of normal and chaos (12 runs).
5. More Sonnet blocks with whatever is left. This depends on money only, never on results.

**Go on after the pilots only if** a Sonnet run costs under $1.60, no pilot is
void, and the chaos pilots used the fault option.

**The study stops starting runs** at the cap, 45 minutes before the credits expire, after three void
runs in a row, when the API reports no credit, when the disk is nearly full, or when `outputs/STOP`
exists. The same command resumes it.

## Changes after this version

**24 December 2026, after the six pilots and before any main run. No exam score of a pilot has been
computed.** Reasons: the pilots' cost, and an outside review of this plan. Nothing an agent sees changed: same prompts, tools,
faults, limits and tasks. The pilots are not part of the data.

**Runs.** The pilots cost $4.61: Sonnet $1.31-1.70 per run (planned $1.10), Haiku $0.04-0.14. One Sonnet
pilot broke the $1.60 rule. All remaining money goes to Sonnet 5.6: up to 20 blocks (60 runs, 20 per
group), in block order, until the $95 cap or the time limit. No Opus or Haiku: 4 Opus programs per group would
show little, and Haiku's programs are weak even on a healthy robot. The runner's free margin under the
cap is one call reserve plus a quarter of a run (was a full run).

**Main tests (replaces 1 and 2 above).** Two comparisons of the exam score, corrected together with Holm's
method at 5%, two-sided. Both estimates and intervals are reported whatever happens.

- **Chaos against warned: the main question,** what the fault tool itself adds.
- Chaos against normal: tool and note together.

**Method.** Runs were randomised inside blocks, so the test swaps the two group labels inside each block
(all combinations). The statistic is the mean block difference. A comparison uses the blocks in which both
runs finished. The earlier analysis, which shuffled within task, is reported as a check.

**Secondary summaries, estimates with intervals and no verdicts:**

| Summary | Faults |
|---|---|
| Finger transfer | limp middle finger, jammed middle finger |
| Sensor transfer | wrong wrist sensor |
| More distant | slippery surfaces, weak elbow |
| Non-finger | wrong wrist sensor, slippery surfaces, weak elbow |

A limp middle finger is close to the practised limp index finger, and the two middle-finger faults nearly measure the same
thing (correlations 0.89 and 0.98 over nine older programs). The study will claim tolerance beyond finger
faults only if the interval of the non-finger summary is above zero for that comparison. Otherwise the
claim is limited to fingers.

**Also reported:**

- Loss from faults: exam success minus healthy success, per program.
- On identical layouts: of those a program solves when healthy, how many it still solves with each fault.
- Where episodes fail: never lifted, lifted but dropped or lost, moved but not finished, controller error.
- Selection baselines from k normal programs: best healthy score, best practice-fault score, best sum of
  both. Selection uses layouts 330000-330049, evaluation 320000-320049.
- Every program's score, its worst fault, and results with each exam fault left out.
- **Home-made fault tests.** All scripts, controller versions and transcripts are kept. Every run is
  searched for its own changes to motor gains, friction, sensor readings or command timing. Matches are
  read by hand before that run's exam score is looked at. No run is removed: the study tests offering the
  tool, not using it.

**24 December 2026, 15:30, first six main runs in progress, no exam score computed. An observation, not a
change.** Reading what the agents wrote showed that agents without the fault tool build their own fault
tests. The warned Sonnet pilot rebuilt all three practice faults in its scratch scripts from turn 10, and
one of the first two warned main runs did the same from turn 5. The normal pilot varied friction, motor
strength, mass, delay and noise by moderate amounts. This was missed when the pilots were reviewed, because only calls
to the official tool were counted. Consequence: "warned" means "told what may break and free to test it",
not "no fault testing". Chaos against warned measures what a ready-made tool adds to being told.
The scripts for scoring (failure details), analysis and the search for home-made tests were written
at the same time; the scorer reproduces 60 earlier episodes exactly.

**24 December 2026, after the observation above, main runs in progress, no exam score computed. A change to the analysis,
approved by Apurv.** Warned against normal becomes a third main test. Holm's correction now covers three
comparisons of the exam score, at 5% in total, two-sided:

- Chaos against warned: what a ready-made fault tool adds to being told what may break.
- Chaos against normal: the note and the tool together.
- Warned against normal: what the note alone does, including the fault tests it leads agents to build.

With 20 blocks, a spread of 13 points between programs and a gain of 15 points over normal in both groups,
each comparison with normal is found about 86% of the time. If the note gives 5 points and the tool 10
more, chaos against warned is found about 52% of the time (62% with two tests). A chaos-warned result that
is not significant will be reported with its interval, not as "the tool does nothing".

**24 December 2026, 15:45, main runs in progress, no exam score computed. A memory limit.** At 15:34 agents' own scripts,
each starting up to 24 worker processes of about 1.3 GB, used up the shared machine's memory. Two main runs
were killed (`sort_chaos_b01`, `sort_normal_b01`; void, $1.54) and are repeated as planned. Two changes, the same for
all groups:

- Python inside the study's environment now reports the 8 CPUs the study may use (it reported all 24),
  so scripts start 8 workers. The prompt is unchanged.
- A guard kills the agent script that uses the most memory when less than 15 GB is free. The agent sees
  "exit code -9". Each case is logged in `outputs/logs/memory_guard.log` and will be reported; the run stays in the data.

**24 December 2026, after all 60 main runs, before any exam score was computed. Observations, no change to the analysis.**
All 60 runs submitted a program. $91.06 spent in total, pilots included. Two runs were void (15:34) and repeated. The
memory guard stopped 39 agent scripts in 13 runs (normal 17 in 6 runs, chaos 12 in 4, warned 10 in 3); all stay in the data.

All candidates for home-made fault tests were read by run code, without the group names; the record was
saved before the codes were resolved (`results/fragility/homemade_read.json`).

| Tested with the agent's own code | normal | warned | chaos |
|---|---|---|---|
| All three practice faults rebuilt | 0 of 20 | 20 of 20 | 0 of 20 |
| Limp middle finger (**one of the exam faults**) | 0 | 17 | 10 |
| Lower friction, never under 0.3 of normal (exam: 0.15) | 20 | 12 | 15 |
| Constant sensor error on another arm joint | 0 | 10 | 5 |
| Constant sensor error on another wrist joint (exam: wrist roll) | 0 | 3 | 2 |
| Weak elbow, milder than the exam | 0 | 2 | 0 |
| Stuck wrist joint (like the extra faults) | 0 | 6 | 0 |
| Jammed middle finger | 0 | 0 | 0 |

All 20 chaos agents used the official fault tool. No exam-fault name, exam value or test layout appears in any transcript.

Consequences for the wording, fixed now:

- "Faults it never practised on" is **not** true of the limp middle finger for 27 programs. Every report of
  the main result will say so, next to the planned result without that fault ("without limp_middle_finger").
- Warned against chaos compares two ways of fault testing, home-made and ready-made, not testing against no testing.

**24 December 2026, 21:02, after a first exam scoring that is void. A bug in the scorer, fixed.** The first scoring ran all
50 layouts of a program in one process with a 4 GB memory limit. Memory of earlier layouts was not freed, so programs that
build their own simulators ran out of memory after 12 to 50 layouts, and every later layout counted as a failure
("Could not allocate memory", raised in our own code). It hit the groups unevenly: healthy-robot layouts lost this way or to
other errors were 8 of 1,000 for normal, 372 for warned and 273 for chaos.

- **These void scores were seen** (the locked analysis was run on them) before the bug was found. They showed normal far ahead
  of both other groups. They are kept in `outputs/analysis/` and are not a result.
- Change: every layout now runs in its own fresh process with the same 4 GB limit, for every program, fault and group.
  The scorer also stores the error text. Everything is scored again from zero, the selection layouts included.
- Nothing else changes: programs, faults, layouts, measures, tests and `analyze_fragility.py` are as locked before.
- The agents never met this: their own trials ran at most 10 layouts per process, and the error appears in no run's files.
- An error that remains with one layout per process is the program's own and still counts as a failure.
- Check to be reported: layouts scored without an error the first time should get the same outcome again.

**24 December 2026, 21:10, while the repeated scoring runs, before any valid exam score was seen. Checks and one exploratory
question, after an outside review. The locked analysis does not change.**

*Checks before the scores are used* (`scripts/check_scoring.py`, prints no success rate):

- Complete: 60 programs, 18,000 healthy and exam episodes (27,000 with the practice faults), each layout exactly once.
- Repeatable: every episode that ended without an error in the void scoring gives the same episode again.
- Remaining errors: every different message is read, and whose code raised it is reported.
- Rule for remaining errors, the same for all groups: an error raised in our own code, or the 60 s wall-clock limit (which depends
  on how busy the machine is), is run once more, alone. If it happens again it counts as a failure. Both numbers are reported.
  An error raised in the agent's controller is a failure.

*Words for what was practised:* the same fault (limp middle finger, 27 programs); a related fault (lower friction at other
strengths, sensor errors on other joints, a milder weak elbow); no recorded practice (jammed middle finger). No program is left
out because of what its agent chose to practise.

*Exploratory question, found in the data and not planned:* does a ready-made tool with three faults narrow what agents test?
Counted from the saved hand reading, over seven kinds of hardware fault beyond the three practice faults:

- Warned agents tested 2.25 kinds on average, chaos agents 1.10 (sign flips over the 20 blocks, p = 0.015).
- Limp middle finger: only the warned agent of a block in 8 blocks, only the chaos agent in 1 (p = 0.04).
- Lower friction points the other way: 20 normal, 12 warned, 15 chaos. The note itself may narrow testing too: in 8 blocks
  only the normal agent tested friction, in none only the warned agent (p = 0.008).

Limits: the question came after seeing the counts, the p-values are not corrected for the many counts looked at, one reader
did the reading, and rebuilt practice faults give a warned run away, so the reading was not fully blind. The note names the three
faults with their exact values and says others are possible, so rebuilding them is not a discovery made without help.

**24 December 2026, 21:11, scoring still running, no valid exam score seen. A fix in the check script only.** The scorer keeps the last
600 characters of an error, so `check_scoring.py` could blame our code for an error of the agent's controller. It now says "unclear" in
that case, and such layouts are run again to read the whole error. New tests (`tests/test_check_scoring.py`) plant mistakes that the
checks must find and compare the locked analysis with a second implementation. The scorer and the analysis are unchanged.
(The times of the last three entries were first written wrong by up to 14 minutes; they now match the lock files.)

**24 December 2026, 21:34, after an outside code review, main scoring still running, no valid exam score seen.** Every finding below was
reproduced here before anything was changed. The scorer, the programs, the faults being scored, the main measure and the three
main tests are unchanged.

*A mistake in an exam fault.* `weak_elbow` was meant to have no gravity support. The setting used only moves that support from the motor
to a passive force: the elbow still gets all of it (-1.047 Nm at the home pose, as when healthy). What is scored is a **soft elbow servo:
8% stiffness, normal damping and torque limit, gravity support kept**. It stays in the exam score as planned and is described with these words.

*Extra check, defined now.* `unsupported_elbow` = the same soft servo, with the gravity support of that one joint taken away. Measured: at rest
at most 0.003 of 2.80 Nm left, the other six arm joints unchanged, about 0.1 Nm left during fast motion because it is updated every
control step (40 ms). All 60 programs are scored on the same 50 layouts. Reported: the three group differences with this fault in place of
`weak_elbow` (`scripts/sensitivity_elbow.py`), as estimates. **The main result stays the planned one, whatever this shows.**

*Fixed in the analysis.* The first locked version is kept as `outputs/analysis/analyze_fragility_before_review.py`.

- The rule for claims beyond finger faults used a second bootstrap draw, not the interval printed. It now uses the printed one.
- Selection baselines: programs with equal scores could fail to tie because of rounding. They are now ranked by whole numbers of layouts.
- "Lifted, then lost" is now "lifted, ended on or off the table". Errors of the scoring itself have their own line.
- Two programs in one block and group, or a selection file with exam layouts, now stop the analysis.
- On the void scores, old and new version differ only in that renamed label.

*Fixed in the checks.* The 60 program names, the faults and the layouts are now compared with the plan and not with the file itself; the first
scoring must cover every episode; an invalid action counts as the controller's error; the exit code shows a failure. Nine planted
mistakes are found, the earlier version missed five. If a layout is run once more, the number of changed outcomes is reported.

*Not changed until the running scoring ends* (its processes load these files): `trials.py` accepted results of a worker that crashed if an older
file was there. This scoring started in an empty folder, with one scorer and no restart, so it is not affected.

*Words for the report.* Limp fingers: no motor force, but their weight is still carried. Jammed finger and locked wrist: held by a stiff
servo, not rigid. Slippery: less sliding friction everywhere, robot, cubes and table. Sensor errors, practised and unseen, can be read at the start by
comparing the reported arm position with the known home pose. Intervals are 95% each, not together. Repeated runs are checked to be the
same, not assumed: the fixed hash seed never reached the programs.
