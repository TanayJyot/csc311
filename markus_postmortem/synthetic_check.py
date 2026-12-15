"""Non-student-written answers: the 3600 LLM-written synthetic respondents in
methodology/model_sweep/synthetic/ (never used to train the submitted model) put
through the submitted pred.py, and through other models trained on the same 861 rows.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB

from common import DATA, F, ROOT, TMP, pd, per_class, pred

raw = pd.read_csv(DATA, nrows=1)
syn = pd.read_json(ROOT / "methodology/model_sweep/synthetic/synthetic_respondents.jsonl", lines=True, dtype=str)
syn = syn[["id", "ease", "strategy", "injury", "individual", "places", "seasons", "music",
           "food", "colour", "song", "feeling", "price", "label"]]
syn.columns = raw.columns
path = TMP / "_synthetic.csv"; syn.to_csv(path, index=False)
ys = syn["label"].to_numpy()
print(f"{len(syn)} synthetic rows; places ticked per row: "
      + str(syn.iloc[:, 5].map(lambda s: len([o for o in str(s).split(',') if o.strip()])).groupby(ys).mean().round(1).to_dict()))
print(f"\n{'submitted pred.py':28s} {per_class(pred.predict_all(str(path)), ys)}")

df = F.clean_survey(F.load_survey(DATA))
def mats(d):
    st = F.structured_features(d).drop(columns=["price"]); return st, {c: d[c].map(F.tokenize) for c in F.TEXT_COLS}
st, tok = mats(df); prep = F.fit_preprocessing(st, tok, df.label.to_numpy(), words=100)
X = F.design_matrix(st, tok, prep); Xs = F.design_matrix(*mats(F.load_survey(path)), prep)
for name, m in [("random forest (tuned)", RandomForestClassifier(300, max_features=0.1, max_depth=20, random_state=0)),
                ("logistic regression", LogisticRegression(max_iter=3000)),
                ("Bernoulli NB (refit check)", BernoulliNB(alpha=0.1))]:
    print(f"{name:28s} {per_class(m.fit(X, df.label).predict(Xs), ys)}")
path.unlink()
