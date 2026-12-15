"""Submitted pred.py + weights.json on our held-out test respondents, with the CSV
rewritten in other plausible formats. Shows which format differences pred.py tolerates
and which reproduce the MarkUs pattern (errors all Baseball, Basketball collapses).

Note: weights.json was trained on all 861 rows, so the 'training format' row is
optimistic; the point is the change between rows, not the level.
"""
from common import DATA, F, TMP, pred, per_class, pd

raw = pd.read_csv(DATA, dtype=str, keep_default_na=False)
test_ids = set(raw["id"][F.dev_test_split(raw["id"]) == "test"])
te = raw[raw["id"].isin(test_ids)].reset_index(drop=True)
y = te["label"].to_numpy()
col = {s: next(c for c in raw.columns if kw in c.lower()) for s, kw in pred.QUESTION_KEYWORDS.items()}
MULTI = [col[q] for q in pred.MULTI_OPTIONS]
LIKERT = {"Strongly disagree": "1", "Disagree": "2", "Neutral": "3", "Agree": "4", "Strongly agree": "5"}


def multi(f):
    d = te.copy()
    for c in MULTI:
        d[c] = d[c].map(f)
    return d


def run(name, d, **csv_kw):
    path = TMP / "_format.csv"
    try:
        d.to_csv(path, index=False, **csv_kw)
        print(f"{name:58s} {per_class(pred.predict_all(str(path)), y)}")
    except Exception as e:                                  # noqa: BLE001
        print(f"{name:58s} CRASH {type(e).__name__}: {str(e)[:60]}")


likert = te.copy()
for q in pred.LIKERT_COLS:
    likert[col[q]] = likert[col[q]].map(lambda s: LIKERT.get(s, s))
one_col = te.drop(columns=MULTI).copy()
for q, opts in pred.MULTI_OPTIONS.items():
    for o in opts:
        one_col[f"{col[q]} - {o}"] = te[col[q]].map(lambda s, o=o: o if o in s.split(",") else "")

print(f"{len(te)} held-out rows ({len(test_ids)} respondents)\n")
run("training format", te)
run("no id/label, columns shuffled", te.drop(columns=["id", "label"]).sample(frac=1, axis=1, random_state=0))
run("Windows line endings + BOM", te, lineterminator="\r\n", encoding="utf-8-sig")
run("multi-select: ', ' separator / extra spaces", multi(lambda s: ", ".join(o + " " for o in s.split(","))))
run("multi-select: 'Hip hop' for 'Hip-hop'", multi(lambda s: s.replace("Hip-hop", "Hip hop")))
run("multi-select: 'School/university' wording", multi(lambda s: s.replace("School or university", "School/university")))
run("Likert written as numbers 1-5", likert)
run("multi-select: Title Case ('Indoor Facility')", multi(lambda s: ",".join(o.title() for o in s.split(","))))
run("multi-select: lower case ('indoor facility')", multi(str.lower))
run("multi-select: ';' separator", multi(lambda s: s.replace(",", ";")))
run("multi-select: '|' separator", multi(lambda s: s.replace(",", "|")))
run("multi-select: list style \"['Indoor facility', ...]\"", multi(lambda s: str([o for o in s.split(",") if o])))
run("multi-select: one column per option", one_col)
(TMP / "_format.csv").unlink(missing_ok=True)
