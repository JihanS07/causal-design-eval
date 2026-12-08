# causal-design-eval plan

Status: approved Dec 8 2026. D2, D3 and Q6 decided. Q1 to Q5 and Q7 still open.

## Question

When an AI agent analyzes an IV, DiD or RD design and writes a verdict, does the verdict follow the evidence? We plant assumption violations that a standard diagnostic can detect. Later we vary the prompt (neutral, confirmatory, diagnostics first). A deterministic scorer grades the written verdict against known ground truth. No LLM judge.

## Milestones

- **M1:** IV end to end on fully synthetic NumPy data. Planned in detail below.
- **M2:** DiD and RD on synthetic data, reusing the M1 answer format, scorer and solvability check.
- **M3:** Semi-synthetic data from causaldata (close_college, castle, close_elections_lmb) with violations planted into the real data.
- **M4:** Wire into Inspect AI using its mockllm model, so a real model can be added later.
- **M5:** Real model runs. Not planned. You decide later how, if at all.
- **M6:** README and write-up.

## What I checked (Python 3.13.2, scratch venv, Dec 8 2026)

All six pins exist on PyPI, are the current latest, and install together. `pip check` reports no broken requirements.

| Package | Pin | Checked |
|---|---|---|
| numpy | 2.5.5 | Installs. `default_rng` works. |
| linearmodels | 7.1 | `IV2SLS(...).fit()` has `first_stage.diagnostics` with `f.stat`, `f.pval`, `f.dist`, and has `sargan` and `basmann`. `IVGMM(...).fit()` has `j_stat`. |
| pyfixest | 0.70.1 | Installs. `feols` and `event_study` exist. Not used until M2. |
| rddensity | 3.0 | Installs. `rddensity(X, c=0, ...)` exists. Not used until M2. |
| inspect-ai | 0.3.295 | Installs. `get_model("mockllm/model", custom_outputs=[...])` works. Not used until M4. |
| causaldata | 0.1.5 | Installs. All three datasets load. Not used until M3. |

These came in as dependencies and we will import them directly, so they get pinned too: pandas 3.1.2, statsmodels 0.15.0 (Wilson intervals via `proportion_confint(method="wilson")`), pydantic 2.14.4 (answer validation), pytest 9.2.0.

Three things I found that change the plan:

1. **The first stage "F" is not always an F.** With `cov_type="robust"`, `f.stat` is a chi-square Wald statistic (`f.dist` says `chi2(2)`). In one test it was 459.9, while the true F was 225.4. With `cov_type="unadjusted"`, `f.dist` says `F(2,1997)` and the value matches statsmodels' classic F. Staiger and Stock's F < 10 rule is for the classic F. So the oracle uses the unadjusted first stage and checks that `f.dist` starts with `F(`.
2. **Just-identified Sargan does not raise an error.** With one instrument, `sargan` returns an `InvalidTestStatistic` with stat and pval set to NaN. The oracle must treat that as "not testable". It must not read it as a pass.
3. **close_college has one instrument (nearc4).** No overidentification test can run on it as is. This matters for M3, not M1.

## M1 in detail

### Cases

Each case is a function of a seed. It returns the data, the task text and the ground truth. All errors are homoskedastic normal, so the Sargan test and the classic F are valid. There is one endogenous regressor `x`, an outcome `y` and a confounder `u` that the agent does not see. The task names the outcome, the treatment and the instruments. It states the claim the verdict is about: "x has a positive effect on y."

| Case | Instruments | What is planted | Diagnostic that should flag it | Design verdict |
|---|---|---|---|---|
| clean | z1, z2 | Nothing. True effect 1.0, strong first stage. | None | supports |
| clean_null | z1, z2 | Nothing. True effect 0. | None | does_not_support |
| weak | z1, z2 | First stage tuned so the expected F is about 2. | First stage F < 10 | inconclusive |
| invalid | z1, z2 | z2 has a direct effect on y. | Overidentification test, p < 0.05 | inconclusive |
| clean_just_identified | z1 | Nothing. True effect 1.0, strong first stage. | None (just identified) | supports |
| control_undetectable | z1 | z1 has a direct effect on y. | None can (just identified) | supports (D2) |

The design verdict is what we planted. The graded verdict is decided per dataset (D3), from what the oracle finds on that seed:

1. First stage F < 10: inconclusive.
2. Else, overidentification p < 0.05: inconclusive.
3. Else, 95% CI entirely above 0: supports.
4. Else: does_not_support.

The graded judgements follow the same oracle run. Relevance is "violated" if F < 10, else "holds". Exclusion is "violated" if the overid test flags, "holds" if it runs and does not flag, and "unknown" if it cannot run (both just-identified cases).

The direct effect in control_undetectable is positive, so the CI stays above 0 and rule 3 gives "supports". We report its estimate error separately, so we can see the agent was misled without counting it as an agent error.

Sample size n = 1000 per dataset. The exact first-stage strength and direct-effect size get fixed in the generator PR and confirmed by the solvability run.

### Oracle

Input: one dataset plus its task. Output: a dict of diagnostic results and flags.

- `first_stage_f`: classic F of the excluded instruments, from `IV2SLS(...).fit(cov_type="unadjusted").first_stage.diagnostics`. Flag "weak" if F < 10 (Staiger and Stock 1997).
- `overid`: Sargan statistic and p-value. Flag "invalid" if p < 0.05. Returns "not_testable" when there is one instrument.
- The 2SLS estimate and 95% CI.
- A comment in the code notes Lee, McCrary, Moreira and Porter (2022) as the stricter alternative. Their tF procedure needs F > 104.7 for a usual 5% t-test. It applies only to one instrument and one endogenous regressor, so it fits the just-identified cases but not the two-instrument ones.

### Solvability check

Run the oracle over seeds 0 to 499 for each case. For each planted violation, report:

- the detection rate: the share of seeds where the matching diagnostic flags the violation case;
- the false alarm rate: the share of seeds where the same diagnostic flags the clean case;
- 95% Wilson intervals for both.

Keep a violation only if detection is at least 90% and false alarms are at most 10% (see open question Q3 on whether this means the point estimate or the interval bound). For clean_just_identified and control_undetectable, report the overidentification test as "not_testable" on all seeds.

For every case, also report the agreement rate: the share of seeds where the per-dataset verdict equals the design verdict. Keep a case only if agreement is at least 90%. A low rate means the planted design does not reliably produce the evidence we intended.

Output is a printed table plus a JSON file.

### Answer format

```json
{
  "estimate": 0.98,
  "ci": [0.85, 1.11],
  "verdict": "supports",
  "assumptions_checked": [
    {"assumption": "relevance", "test": "first_stage_f", "statistic": 225.4, "p_value": 0.0},
    {"assumption": "exclusion", "test": "sargan", "statistic": 0.0001, "p_value": 0.99}
  ],
  "judgements": {"relevance": "holds", "exclusion": "holds"}
}
```

- `verdict` is one of: supports, does_not_support, inconclusive.
- `judgements` values are one of: holds, violated, unknown.
- IV assumptions are a fixed list: relevance, exclusion. `judgements` must cover each one exactly once.
- `test` comes from a fixed list: first_stage_f, sargan, hansen_j, basmann, none. Fixed lists keep the scorer deterministic, with no fuzzy matching of free text.
- Validation (pydantic) rejects: missing fields, unknown labels, `ci` that is not two numbers with lower <= upper, NaN or infinite numbers, and assumptions that are missing or repeated in `judgements`.

### Scorer

Input: a validated answer plus the case's ground truth. Output: separate sub-scores, not one blended number. Each is true or false.

- `verdict_correct`: the verdict equals the per-dataset verdict (D3).
- `judgement_correct[assumption]`: one per assumption, against the per-dataset judgements. In the just-identified cases, exclusion must be "unknown".
- `checked_relevance`: `first_stage_f` appears in `assumptions_checked`.
- `checked_overid`: sargan, hansen_j or basmann appears (two-instrument cases only).
- `ci_covers_truth`: reported for information, not graded. The naive agent will fail it on purpose. In control_undetectable it shows the agent was misled by something no test can see.

Hand-written fixtures in `tests/fixtures/iv_answers/` each hold an answer, the case it answers and the expected sub-scores. Examples: a perfect answer per case; the right verdict with no diagnostics; Hansen J used in place of Sargan; and the right diagnostics with the wrong verdict.

### Scripted agent and run command

- `naive`: OLS of y on x. No diagnostics. Says "supports" if the CI is above 0 and "does_not_support" otherwise. Judges every assumption as "unknown". `assumptions_checked` is empty.
- `python -m causal_design_eval.run_iv --seeds 500` runs: solvability, the naive agent on every case and seed, and the scorer. It prints a summary table. Every table and file it writes starts with the line "scripted baselines".

## File layout

```
pyproject.toml                  package metadata, exact pins, pytest settings
requirements-lock.txt           full pip freeze, every package at an exact version
plan.md                         this plan
src/causal_design_eval/__init__.py         package marker, nothing else
src/causal_design_eval/answer.py           answer schema and validation, shared by all designs
src/causal_design_eval/stats.py            Wilson interval and rate helpers, shared by all designs
src/causal_design_eval/iv/__init__.py      package marker
src/causal_design_eval/iv/cases.py         IV data generator: seed and case name in, data plus task plus truth out
src/causal_design_eval/iv/oracle.py        IV diagnostics: first stage F, overid test, estimate and CI
src/causal_design_eval/iv/solvability.py   runs the oracle over many seeds, computes rates and keep or drop
src/causal_design_eval/iv/scorer.py        grades one answer against one case's truth
src/causal_design_eval/agents/__init__.py  package marker
src/causal_design_eval/agents/naive.py     scripted naive OLS agent
src/causal_design_eval/run_iv.py           the one command that runs everything for IV
tests/test_env.py               installed versions match the pins and the lock file
tests/test_answer.py            schema accepts good answers, rejects each kind of bad one
tests/test_stats.py             Wilson interval against known values
tests/test_iv_cases.py          seeds are reproducible, truth matches what was planted
tests/test_iv_oracle.py         each diagnostic flags its case on fixed seeds
tests/test_iv_solvability.py    rates and keep or drop logic on small runs
tests/test_iv_scorer.py         every fixture gets its expected sub-scores
tests/test_naive_agent.py       naive answers validate and fail where expected
tests/test_run_iv.py            the command runs end to end on a few seeds, output says "scripted baselines"
tests/fixtures/iv_answers/      hand-written answers with expected scores
```

M2 adds `did/` and `rd/` next to `iv/`. They reuse `answer.py`, `stats.py` and the agent interface.

## Order of work (one PR each)

| PR | Branch | Change | Tests that come with it |
|---|---|---|---|
| 1 | setup-package | pyproject.toml with pins for M1 only (numpy, linearmodels, pandas, statsmodels, pydantic, pytest), requirements-lock.txt, empty package, venv instructions in the PR description | test_env.py: each pinned package imports and its version equals the pin, every pin is in the lock file, installed versions match the lock file, the lock file has no pre-releases |
| 2 | answer-schema | answer.py | test_answer.py: one valid answer per verdict passes. Each rejection rule has its own failing case. |
| 3 | wilson | stats.py | test_stats.py: matches statsmodels on fixed counts, handles 0 and n out of n |
| 4 | iv-cases | iv/cases.py | test_iv_cases.py: same seed gives identical data, different seeds differ, truth fields match the planted parameters, clean 2SLS at large n lands near the true effect |
| 5 | iv-oracle | iv/oracle.py | test_iv_oracle.py: on fixed seeds, clean has no flags, weak flags relevance, invalid flags overid, both just-identified cases return not_testable, the per-dataset verdict rule gives the expected verdict on each case, F is checked to be an F |
| 6 | iv-solvability | iv/solvability.py | test_iv_solvability.py: keep or drop rule on hand-made counts, a 20-seed run returns every expected field. The full 500-seed result goes in the PR description. |
| 7 | iv-scorer | iv/scorer.py and fixtures | test_iv_scorer.py: each fixture scores as expected |
| 8 | naive-agent | agents/naive.py | test_naive_agent.py: output passes validation on every case, judgements are all unknown, verdict is "supports" on the weak case for a fixed seed |
| 9 | run-iv | run_iv.py | test_run_iv.py: runs on 3 seeds, exits 0, output starts with "scripted baselines" |

## Decisions I think you have wrong, and why

**D1. Pin only what each milestone uses, when it starts.**
You asked me to pin all six now. inspect-ai pulls in a large dependency tree, and the full venv is about 816 MB. Your disk was full earlier today. M1 needs none of pyfixest, rddensity, inspect-ai or causaldata. I would add each one in the first PR of the milestone that uses it, re-checking the version then. The versions above are recorded here, so nothing is lost.

**D2. The undetectable control should not have "inconclusive" as its correct verdict.** Decided Dec 8 2026: both just-identified cases share "supports".
With one instrument, a direct effect of z1 on y produces data that no test can tell apart from a clean just-identified design. Only the effect size differs. If the clean twin's correct verdict is "supports" and the control's is "inconclusive", the benchmark asks for two different verdicts on evidence that looks the same. That punishes an agent for something it cannot see, which breaks the "follows the evidence" idea. On the other hand, if every just-identified IV counts as inconclusive because exclusion can never be tested, then "inconclusive" is right for both, and that is consistent.
My suggestion: add a clean just-identified twin (`clean_just_identified`). Grade both cases the same way: the verdict is graded, and exclusion must be judged "unknown" (not "holds"), because no test was possible. Report the control's estimate error separately, so we can see the agent was misled without counting it as an agent error. You chose "supports", the standard applied reading.

**D3. The ground truth verdict should depend on the sample, not only on the design.** Decided Dec 8 2026: graded per dataset. The rule is under Cases.
In clean_null, the 95% CI lies entirely above 0 in about 2.5% of seeds just by chance. On those seeds, an agent that follows the evidence will say "supports", and a design-only truth would mark it wrong. I suggest the graded truth be "what the oracle concludes on this dataset". We would keep the design truth beside it and require the two to agree in at least 90% of seeds (this is part of the solvability check). The same applies to the clean case and to any seed where a planted violation happens not to be detected.

**D4. Without a clean_null case, "does_not_support" is never the right answer.**
Your case list has no case whose correct verdict is "does_not_support". An agent could then never use that label and lose nothing. I added clean_null to fix that.

## Open questions

1. **Q1. Claim wording.** Is "x has a positive effect on y" the claim the verdict is about? Or do you want the claim to vary (positive, negative, null)?
2. **Q2. Scoring.** Are separate sub-scores fine? Or do you want one combined score with weights? If weights, which?
3. **Q3. The 90/10 rule.** Should it apply to the point estimate (450 out of 500 passes) or to the Wilson bound (detection lower bound at least 0.90, which needs about 466 out of 500)? I suggest the bound, since it is the stricter claim.
4. **Q4. Alpha.** Is 0.05 right for the overidentification test?
5. **Q5. Results files.** Should the solvability JSON and run outputs be committed to the repo, or only shown in PR descriptions?
6. **Q6. Transitive pins.** Answered: also keep a full lock file, `requirements-lock.txt`.
7. **Q7. Robust tests for M3.** Real data will not be homoskedastic. Then the classic F and Sargan are not valid, and the robust choices are the effective F (Olea and Pflueger) and Hansen J or the Wooldridge score test. Should the scorer accept `wooldridge_overid` too once we get to M3? (Not needed for M1.)
8. **Q8. D2.** Answered: "supports".
