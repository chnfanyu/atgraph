"""The one keyword the reference launcher adds: found in exactly one place, or refused."""

import ast

import pytest

from atgraph.verification import reference

SOURCE = """
def component(state, tours, schedules, skims):
    expressions.annotate_preprocessors(state, df=schedules, skims=None, preprocessor_setting_name="alts_preprocessor")
    expressions.annotate_preprocessors(
        state,
        df=tours,
        skims=skims,
    )
    return tours
"""


def keywords(tree):
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == reference.CALL]
    return [{k.arg: getattr(k.value, "value", None) for k in call.keywords} for call in calls]


def test_the_keyword_goes_to_the_call_without_one():
    tree = reference.with_keyword(SOURCE, "component.py")
    first, second = keywords(tree)
    assert first[reference.KEYWORD] == "alts_preprocessor"
    assert second[reference.KEYWORD] == reference.VALUE
    compile(tree, "component.py", "exec")


@pytest.mark.parametrize(
    "source",
    [
        SOURCE.replace("        skims=skims,\n", "        skims=skims,\n        preprocessor_setting_name='x',\n"),
        SOURCE + "\n\ndef other(state, df):\n    expressions.annotate_preprocessors(state, df=df)\n",
    ],
)
def test_any_other_source_is_refused(source):
    with pytest.raises(SystemExit):
        reference.with_keyword(source, "component.py")
