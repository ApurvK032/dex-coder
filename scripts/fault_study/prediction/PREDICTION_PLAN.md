# Side experiment: can an AI tell from the code which robot programs survive faults?

Exploratory, suggested by an outside reviewer on 24 December 2026 while the main scoring was running. Separate from the main study: no file, score,
test or claim of the main study changes because of it. The project's spending cap was raised from $95 to $100 for this only.

## What is done

- Claude Opus 5.6 (effort medium, one request per program, no tools, no simulator) reads each of the 60 programs and predicts the success on a healthy robot
  and with each of the five exam faults, names the biggest vulnerability, and answers four yes/no questions about the program.
- It gets the robot and task description that every author got, the five faults as they really are (the elbow as a soft servo with gravity
  support), and the program. Comments and docstrings are removed from all programs, because they can hold their author's test results.
  It does not get the group, the author, the history or any score. The order is random and the requests are independent.
- Predicted drop = predicted healthy success minus predicted mean over the five faults.
- At most 4,700 tokens per answer, so the worst case is under $8.50. An answer that is cut off, refused or invalid is asked for once more (up to 10,000
  tokens) if it still fits. What is missing then stays missing and is reported.

## What is compared (`evaluate.py`, tested on made-up data)

- **Main number:** Spearman's rank correlation of predicted and measured exam success inside each task-and-group cell (6 cells of 10
  programs), averaged. Knowing the group cannot help here. Two-sided p-value from shuffling predictions inside the cells.
- The same inside each task (2 x 30 programs), and for the drop, healthy success and each fault.
- Against simple rules: healthy success and practice-fault success on other layouts, both together, and shorter code.
- Mean absolute errors, how often the biggest vulnerability is right (random guess: about 20%), and group means.

"Opus can tell" needs a main number above zero with p < 0.05. "Useful" also needs it to beat the healthy-success rule, with the interval
of the difference above zero. Everything else is description. With 60 programs only a clear agreement (about 0.4 or more) is found reliably.

## Known limits, written before any prediction

- The programs are not anonymous in practice: 39 of the 40 warned and chaos programs name limp fingers in the original code, none of the 20 normal ones does.
- The person-and-AI team that wrote these prompts had seen the invalid first scoring. The prompt holds only the task, the faults and the
  reviewer's questions, and was written once; the two pilot requests (programs outside the study) changed only the answer length.
- One model, one answer per program, one author model (Sonnet 5.6), simulation only.

## Order of events

1. This plan, the scripts and the prompts are locked. 2. The requests are sent. 3. The predictions are locked. 4. Only then are the valid main scores opened.
If the predictions are not complete by 00:30 on 25 December, the experiment is dropped and the main scores are opened.
