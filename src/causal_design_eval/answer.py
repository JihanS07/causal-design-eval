import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

Verdict = Literal["supports", "does_not_support", "inconclusive"]
Judgement = Literal["holds", "violated", "unknown"]

# Assumptions and allowed test names per design. M2 adds "did" and "rd".
ASSUMPTIONS = {"iv": ("relevance", "exclusion")}
TESTS = {"iv": ("first_stage_f", "sargan", "hansen_j", "basmann", "none")}

# strict: no "0.5" strings or true/false as numbers. allow_inf_nan: no NaN or infinity.
_CONFIG = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Check(BaseModel):
    model_config = _CONFIG

    assumption: str
    test: str
    statistic: float | None = None
    p_value: float | None = None

    @field_validator("p_value")
    @classmethod
    def _p_value_in_range(cls, p):
        if p is not None and not 0 <= p <= 1:
            raise ValueError("p_value must be between 0 and 1")
        return p


class Answer(BaseModel):
    model_config = _CONFIG

    estimate: float
    ci: tuple[float, float]
    verdict: Verdict
    assumptions_checked: list[Check]
    judgements: dict[str, Judgement]

    @field_validator("ci")
    @classmethod
    def _ci_ordered(cls, ci):
        if ci[0] > ci[1]:
            raise ValueError("ci lower bound is above the upper bound")
        return ci


def _reject_duplicate_keys(pairs):
    keys = [key for key, _ in pairs]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise ValueError(f"repeated keys: {repeated}")
    return dict(pairs)


def _check_design(answer, design):
    assumptions = ASSUMPTIONS[design]
    if set(answer.judgements) != set(assumptions):
        raise ValueError(f"judgements must cover exactly {list(assumptions)}")
    for check in answer.assumptions_checked:
        if check.assumption not in assumptions:
            raise ValueError(f"unknown assumption: {check.assumption}")
        if check.test not in TESTS[design]:
            raise ValueError(f"unknown test: {check.test}")


def parse_answer(text, design):
    """Parse an agent's JSON answer. Raises ValueError if it is malformed."""
    if design not in ASSUMPTIONS:
        raise ValueError(f"unknown design: {design}")
    # Python's json keeps only the last of a repeated key, so catch repeats first.
    json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    answer = Answer.model_validate_json(text)
    _check_design(answer, design)
    return answer
