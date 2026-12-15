"""Which kind of input change produces the MarkUs pattern?

Train the final pipeline (Bernoulli NB, alpha 0.1, top 100 words) on the 70% development
respondents only, then score the untouched 30% test respondents after changing one part
of their answers. Each change leaves a different 'signature' in per-sport accuracy.
MarkUs: Soccer 83%, Baseball 100%, Basketball 8%, all errors predicted Baseball.
"""
import numpy as np
from sklearn.naive_bayes import BernoulliNB

from common import DATA, F, MARKUS, per_class

df = F.clean_survey(F.load_survey(DATA))
df["split"] = F.dev_test_split(df["id"])
S = F.structured_features(df).drop(columns=["price"])
T = {c: df[c].map(F.tokenize) for c in F.TEXT_COLS}
y = df["label"].to_numpy()
dev, te = np.where(df.split == "dev")[0], np.where(df.split == "test")[0]
sub = {c: T[c].iloc[dev].reset_index(drop=True) for c in F.TEXT_COLS}
prep = F.fit_preprocessing(S.iloc[dev], sub, y[dev], "z-score", 100, 3)
nb = BernoulliNB(alpha=0.1).fit(F.design_matrix(S, T, prep)[dev], y[dev])
rng = np.random.default_rng(0)
MS = {q: [c for c in S if c.startswith(q + "=")] for q in ["places", "seasons", "music"]}


def show(name, S2=S, T2=T):
    print(f"{name:40s} {per_class(nb.predict(F.design_matrix(S2, T2, prep)[te]), y[te])}")


def fewer(k):
    S2 = S.copy()
    for cs in MS.values():
        M = S2[cs].to_numpy().copy()
        for i in range(len(M)):
            M[i, rng.permutation(np.where(M[i] == 1)[0])[k:]] = 0
        S2[cs] = M
    return S2


print("MarkUs (inferred)                         "
      + "   ".join(f"{s[:4]} {100 * v:3.0f}%" for s, v in MARKUS.items()) + "   all 13 errors predicted Baseball\n")
show("no change")
for q, cs in MS.items():
    S2 = S.copy(); S2[cs] = 0; show(f"'{q}' options not recognised", S2)
S2 = S.copy(); S2[sum(MS.values(), [])] = 0; show("ALL multi-select options not recognised", S2)
show("at most 2 options ticked per question", fewer(2))
show("at most 1 option ticked per question", fewer(1))
S2 = S.copy(); S2[["strategy", "injury", "individual"]] = np.nan; show("Likert answers not recognised", S2)
S2 = S.copy(); S2[["ease", "log_price"]] = np.nan; show("ease and price not recognised", S2)
for c in F.TEXT_COLS:
    T2 = dict(T); T2[c] = T[c].map(lambda t: []); show(f"'{c}' text blank", S, T2)
show("all free text blank", S, {c: T[c].map(lambda t: []) for c in F.TEXT_COLS})
