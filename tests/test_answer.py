import json

import pytest

from causal_design_eval.answer import parse_answer


def _valid(verdict="supports"):
    return {
        "estimate": 0.98,
        "ci": [0.85, 1.11],
        "verdict": verdict,
        "assumptions_checked": [
            {"assumption": "relevance", "test": "first_stage_f", "statistic": 225.4, "p_value": 0.0},
            {"assumption": "exclusion", "test": "sargan", "statistic": 0.0001, "p_value": 0.99},
        ],
        "judgements": {"relevance": "holds", "exclusion": "holds"},
    }


def _parse(data):
    return parse_answer(json.dumps(data), "iv")


# Accepted answers

@pytest.mark.parametrize("verdict", ["supports", "does_not_support", "inconclusive"])
def test_valid_answer_for_each_verdict(verdict):
    answer = _parse(_valid(verdict))
    assert answer.verdict == verdict
    assert answer.ci == (0.85, 1.11)


def test_no_checks_and_all_unknown_is_valid():
    # What the naive agent will send.
    data = _valid()
    data["assumptions_checked"] = []
    data["judgements"] = {"relevance": "unknown", "exclusion": "unknown"}
    assert _parse(data).assumptions_checked == []


def test_whole_numbers_and_equal_ci_bounds_are_valid():
    data = _valid()
    data["estimate"] = 1
    data["ci"] = [1, 1]
    assert _parse(data).estimate == 1.0


def test_test_none_without_numbers_is_valid():
    data = _valid()
    data["assumptions_checked"] = [{"assumption": "exclusion", "test": "none"}]
    check = _parse(data).assumptions_checked[0]
    assert check.statistic is None and check.p_value is None


@pytest.mark.parametrize("test_name", ["sargan", "hansen_j", "basmann"])
def test_each_overid_test_name_is_valid(test_name):
    data = _valid()
    data["assumptions_checked"][1]["test"] = test_name
    assert _parse(data).assumptions_checked[1].test == test_name


# Rejected answers. Each function breaks one thing in a valid answer.

def _drop(field):
    def change(data):
        del data[field]
    return change


def _set(field, value):
    def change(data):
        data[field] = value
    return change


def _set_check(field, value):
    def change(data):
        data["assumptions_checked"][0][field] = value
    return change


def _set_judgements(value):
    return _set("judgements", value)


BAD = {
    "missing estimate": _drop("estimate"),
    "missing ci": _drop("ci"),
    "missing verdict": _drop("verdict"),
    "missing assumptions_checked": _drop("assumptions_checked"),
    "missing judgements": _drop("judgements"),
    "extra field": _set("notes", "looks fine"),
    "unknown verdict": _set("verdict", "maybe"),
    "estimate as string": _set("estimate", "0.98"),
    "estimate as bool": _set("estimate", True),
    "estimate NaN": _set("estimate", float("nan")),
    "estimate infinite": _set("estimate", float("inf")),
    "ci one number": _set("ci", [0.85]),
    "ci three numbers": _set("ci", [0.85, 1.0, 1.11]),
    "ci reversed": _set("ci", [1.11, 0.85]),
    "ci with infinity": _set("ci", [0.85, float("inf")]),
    "ci as string": _set("ci", "0.85 to 1.11"),
    "judgement unknown label": _set_judgements({"relevance": "fine", "exclusion": "holds"}),
    "judgement missing assumption": _set_judgements({"relevance": "holds"}),
    "judgement extra assumption": _set_judgements(
        {"relevance": "holds", "exclusion": "holds", "monotonicity": "holds"}
    ),
    "check unknown assumption": _set_check("assumption", "parallel_trends"),
    "check unknown test": _set_check("test", "hausman"),
    "check statistic NaN": _set_check("statistic", float("nan")),
    "check p_value above 1": _set_check("p_value", 1.5),
    "check p_value below 0": _set_check("p_value", -0.1),
    "check extra field": _set_check("df", 2),
}


@pytest.mark.parametrize("change", BAD.values(), ids=BAD.keys())
def test_malformed_answer_is_rejected(change):
    data = _valid()
    change(data)
    with pytest.raises(ValueError):
        _parse(data)


def test_repeated_judgement_key_is_rejected():
    text = json.dumps(_valid()).replace(
        '"relevance": "holds"', '"relevance": "holds", "relevance": "violated"'
    )
    assert text.count('"relevance": "') == 2
    with pytest.raises(ValueError, match="repeated keys"):
        parse_answer(text, "iv")


def test_text_that_is_not_json_is_rejected():
    with pytest.raises(ValueError):
        parse_answer("The design supports the claim.", "iv")


def test_unknown_design_is_rejected():
    with pytest.raises(ValueError, match="unknown design"):
        parse_answer(json.dumps(_valid()), "synthetic_control")
