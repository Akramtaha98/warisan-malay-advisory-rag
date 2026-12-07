"""Shared similarity feature: max TF-IDF cosine between the question and the QUESTIONS of the references shown in its prompt."""
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def refs(u):
    body = u.rsplit("\n\nSoalan:\n", 1)[0]
    return re.findall(r"\nSoalan: (.*?)\nJawapan:", "\n" + body, flags=re.S)


def shown_text(u):
    """The reference block exactly as the model saw it (no question, no answer)."""
    return u.rsplit("\n\nSoalan:\n", 1)[0].replace("Konteks Rujukan DBP:\n", "", 1)


def make_vec():
    return TfidfVectorizer(preprocessor=lambda t: re.sub(r"\W+", " ", t.lower()).strip(), ngram_range=(1, 2), sublinear_tf=True)


def sim(vec, Q, R):
    out = []
    for q, rs in zip(Q, R):
        qv = vec.transform([q]); out.append(max((float((qv @ vec.transform([x]).T).toarray()[0, 0]) for x in rs), default=0.0))
    return np.array(out)


def feature_for_rows(rows):
    Q = [r["question"] for r in rows]; R = [refs(r["user"]) for r in rows]
    v = make_vec(); v.fit(Q + [x for rs in R for x in rs])
    return sim(v, Q, R)
