import re

from scripts.eval_holdout import CASES
from scripts.eval_retrieval import QUESTIONS


def test_holdout_is_separate_and_well_formed():
    assert 15 <= len(CASES) <= 20
    assert not {c.question.casefold() for c in CASES} & {q[0].casefold() for q in QUESTIONS}
    assert {c.category for c in CASES} >= {"ambigu", "typo", "injection", "tanpa_jawaban"}
    for c in CASES:
        assert (c.expect == "jawab") == bool(c.doc_re and c.text_re)
        if c.text_re:
            re.compile(c.text_re)
