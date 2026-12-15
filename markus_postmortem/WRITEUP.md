# Why pred.py scored 23/36 on MarkUs

Our own validation said about 92%. On MarkUs, `pred.py` scored **23/36 (64%)**, which is 1/3 on the prediction rubric ("better than random"). This folder explains why, with scripts that reproduce every number.

**Short version.** The model and `pred.py` are correct, and the 92% was an honest estimate for student-written answers. The model has a built-in fallback to **Baseball** whenever the multi-select answers (where you play, seasons, music) are missing or unrecognised. `pred.py` only recognises those options when the text matches our training file exactly. The MarkUs error pattern matches what happens when the test file's multi-select answers were not recognised. It does not match the other explanations we tested.

## 1. What MarkUs shows

- The checker passed (1/1): the script ran and returned valid labels.
- 23 of 36 rows were correct.
- **All 13 wrong rows were predicted Baseball.** 11 of them were really Basketball and 2 were really Soccer.
- The failing row numbers fit the repeating Soccer, Baseball, Basketball order used in our training file (12 rows per sport). Assuming that order, the per-sport accuracy is:

  | Soccer | Baseball | Basketball |
  |---|---|---|
  | 10 of 12 (83%) | 12 of 12 (100%) | **1 of 12 (8%)** |

  This order is inferred from the failing row numbers. MarkUs does not show the labels of the correct rows.
- MarkUs shows no test inputs and no errors or warnings.

## 2. The model and pred.py are correct

`python methodology/check_pred.py` confirms all of the following:

- `pred.py` matches scikit-learn's `BernoulliNB` on 861/861 rows.
- `pred.py`'s feature code equals `features.py` on all 870 raw rows.
- The committed `weights.json` equals a fresh retrain.

An independent audit, done from scratch without being told our conclusions, reached the same result. Its checks:

- It refit the model and got the same probabilities, vocabulary and class order.
- It checked that cross-validation was grouped by respondent, with preprocessing refit inside each fold.
- It found no leakage between the development and test respondents.

The 30% test split was scored once, and gave 91.9%.

So this was **not overfitting** in the usual sense. Every check we ran used student-written rows in the training file's format, so none of them could catch what went wrong here.

## 3. Baseball is the model's fallback (`baseball_default.py`)

Bernoulli naive Bayes treats every unticked option as evidence. Baseball respondents tick the fewest options:

| Average options ticked per row | Baseball | Soccer | Basketball |
|---|---|---|---|
| Where you play | 3.1 | 4.5 | **5.2** |
| Seasons | 2.5 | 2.4 | **3.3** |

Basketball's strongest signals are options that almost every Basketball row ticks:
- "Indoor facility" (96% of Basketball rows, 24% of Baseball rows)
- "Winter" (59% against 6%)
- "Hip-hop or rap" (84%)
- "School or university facility" (95%)

The model scores an input with nothing ticked and nothing recognised as Baseball −23.1, Soccer −29.7, Basketball −36.1. These are log-scores, so Baseball wins by a wide margin. Losing those Basketball options turns a Basketball row into a Baseball prediction.

## 4. Which input change reproduces MarkUs (`failure_signatures.py`)

`failure_signatures.py` trains the model on the 70% development respondents. It then changes one part of the held-out 30% respondents' answers and records how per-sport accuracy changes:

| Change to the held-out rows | Overall | Soccer | Baseball | Basketball | Wrong rows predicted |
|---|---|---|---|---|---|
| **MarkUs (inferred)** | 64% | 83% | 100% | **8%** | all Baseball |
| None | 92% | 90% | 94% | 92% | mixed |
| **All multi-select options not recognised** | 66% | 78% | 100% | **20%** | Baseball 75, Soccer 13 |
| At most 1 option ticked per question | 78% | 83% | 100% | 52% | mostly Baseball |
| Only "where you play" not recognised | 83% | 81% | 99% | 67% | mostly Baseball |
| Likert answers not recognised | 86% | 80% | 79% | 99% | mostly Basketball |
| All free text blank | 67% | **23%** | 90% | 87% | Baseball and Basketball |

Only unrecognised multi-select answers reproduce both features of the MarkUs result: Baseball stays perfect while Basketball collapses. Sparser answers, such as TAs ticking a single option, push in the same direction but not far enough on their own. Text problems hurt Soccer the most, which is the opposite of MarkUs.

## 5. pred.py does not recognise multi-select answers formatted differently (`format_robustness.py`)

`format_robustness.py` runs the submitted `pred.py` and `weights.json` on the held-out rows, with the CSV rewritten in other formats.

`pred.py` copes with these changes, which leave accuracy at 90–91%:
- columns in a different order, or no id/label columns;
- Windows line endings, or a byte-order mark at the start of the file;
- extra spaces around options;
- small wording changes such as "Hip hop" or "School/university".

Accuracy falls when the options use different capitalisation or a different separator:

| Multi-select format in the test CSV | Overall | Soccer | Baseball | Basketball |
|---|---|---|---|---|
| Same as training (`Indoor facility,Winter`) | 91% | 90% | 93% | 91% |
| Title Case (`Indoor Facility`) | 79% | 86% | 99% | 52% |
| Lower case (`indoor facility`) | **71%** | 85% | 100% | **26%** |
| `;` or `\|` separator | **72%** | 85% | 100% | **31%** |
| List style (`['Indoor facility', ...]`) | **71%** | 85% | 100% | **26%** |
| One column per option | crashes | | | |

The cause is `multi_hot` in `pred.py`. It splits each answer on `,` and keeps an option only if its text matches the training file exactly. Unlike the Likert answers, the options are not lower-cased. Unrecognised options are dropped without any warning. If the TA-written file wrote these answers differently, every option reads as unticked, and the result is the MarkUs pattern.

## 6. Answers not written by students (`synthetic_check.py`)

The repo has 3,600 LLM-written synthetic respondents in `methodology/model_sweep/synthetic/`. They tick only 1.2–1.6 places per row, so they stand in for answers that aren't from students. The submitted model was never trained on them.

| Model, trained on the 861 real rows | Overall | Soccer | Baseball | Basketball | Errors predicted Baseball |
|---|---|---|---|---|---|
| Submitted `pred.py` | 64% | 26% | 98% | 67% | 1,225 of 1,306 |
| Random forest (tuned) | 73% | 37% | 95% | 87% | 854 of 964 |
| Logistic regression | 73% | 35% | 96% | 89% | 818 of 958 |

The Baseball fallback is not limited to naive Bayes: every model trained on our features shares it. The random forest would probably have scored somewhat higher, but it fails in the same direction.

On this data Soccer collapses, not Basketball. Sparse answers alone therefore don't explain MarkUs as well as unrecognised multi-select answers do.

## 7. Conclusion and what would have prevented it

- **Most likely cause:** the hidden test CSV wrote the multi-select options differently (capitalisation, separator or layout), and `pred.py` silently read them as unticked. TA answers being sparser than student answers may have made it worse.
- **Not the cause:**
  - a bug in the model maths or the weights;
  - leakage;
  - overfitting to the development set.
- **We can't confirm it without the hidden file.** Asking a TA how the multi-select answers are written in the test CSV, or for a few example rows, would settle it.
- **Fixes, if resubmission were possible:**
  1. Parse the multi-select answers leniently: ignore capitalisation and spacing, split on `,` `;` `|`, handle list-style answers and accept numeric Likert answers. This would not change any prediction on the training file.
  2. Use features that hold up when fewer options are ticked, for example the number of options ticked plus a few key options, instead of treating every unticked box as evidence.
  3. Test the final model on inputs in other formats and on non-student answers before submitting, not only on random splits of student data.

## Reproduce

From the repo root, with numpy, pandas and scikit-learn installed:

```
python markus_postmortem/format_robustness.py
python markus_postmortem/failure_signatures.py
python markus_postmortem/baseball_default.py
python markus_postmortem/synthetic_check.py
python methodology/check_pred.py
```

The outputs of the four post-mortem scripts are saved in `markus_postmortem/results/`.
