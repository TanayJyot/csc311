"""Why errors land on Baseball: the submitted model's built-in fallback.

Bernoulli NB counts every unticked option (and every below-average value) as evidence.
Baseball respondents tick the fewest options, so sparse or unrecognised answers look
like Baseball.
"""
import numpy as np

from common import DATA, F, pred, pd

w = pred._load_weights()
classes = w["classes"]
lp = np.array(w["feature_log_prob"]); lnp = np.log1p(-np.exp(lp))
prior = np.array(w["class_log_prior"])

df = F.clean_survey(F.load_survey(DATA))
S = F.structured_features(df)
print("Average options ticked per row (861 training rows):")
for q in pred.MULTI_OPTIONS:
    n = S[[c for c in S if c.startswith(q + "=")]].sum(axis=1)
    print(f"  {q:8s} " + "  ".join(f"{s} {v:.1f}" for s, v in n.groupby(df.label).mean().items()))
print("\nP(option ticked) for the strongest Basketball cues:")
for c in ["places=Indoor facility", "seasons=Winter", "places=School or university facility"]:
    print(f"  {c:38s} " + "  ".join(f"{s} {v:.2f}" for s, v in S[c].groupby(df.label).mean().items()))

zero = lnp.sum(axis=1) + prior
print("\nScore of a row with every feature off (nothing ticked, nothing recognised):")
print("  " + "  ".join(f"{c} {v:.1f}" for c, v in zip(classes, zero)) + "  -> predicts", classes[int(zero.argmax())])

names = w["preprocessing"]["columns"] + ["miss_" + c for c in ["ease", "log_price"] + pred.LIKERT_COLS] \
    + ["no_words_" + c for c in pred.TEXT_COLS] \
    + [f"{c}:{t}" for c in pred.TEXT_COLS for t in w["preprocessing"]["vocab"][c]]
b, k = classes.index("Baseball"), classes.index("Basketball")
# Turning feature j off changes (Baseball - Basketball) score by -(on - off) difference.
off_shift = -((lp[b] - lnp[b]) - (lp[k] - lnp[k]))
p_on_k = np.exp(lp[k])                    # how often a Basketball row has the feature on
struct = [i for i, n in enumerate(names) if ":" not in n and np.exp(lp[k][i]) > 0.3]  # usual Basketball answers
top = pd.Series(off_shift[struct], index=[names[i] for i in struct]).sort_values(ascending=False).head(8)
print("\nAnswers most Basketball rows give, whose ABSENCE pushes a row most from Basketball toward Baseball:")
print(f"  {'feature':40s} {'shift (nats)':>12s} {'P(on | Basketball)':>19s}")
for n, v in top.items():
    print(f"  {n:40s} {v:+12.2f} {p_on_k[names.index(n)]:19.2f}")
