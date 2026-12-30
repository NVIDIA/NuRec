# Skill Benchmark: nurec

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `nurec`
- Validation status: `passed`
- Evaluation date: 2026-12-16
- Evaluator version: `1.6.16`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 4 evaluation tasks (3 positive, 1 negative)
- Dataset digest: `sha256:58498c7bb79ad07f3f8388aa2779c2dae982463b8d41b09910857cf6a36876ae` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261216_213339_276_5f6cae8ee8de`
- Source digest: `sha256:3bb845c176c106ac2e50dbdfef7a6c1355f9378af0fc3c1066d8bdeb0a04206a` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| nurec | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nurec | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nurec | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nurec | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| nurec | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `nurec`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 87.9% — baseline ran, but no comparable score was available; uplift unavailable | 81.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 87.5% → 100.0% (+12.5 points) | 87.5% → 100.0% (+12.5 points) |
| Correctness | 55.0% → 95.0% (+40.0 points) | 75.0% → 100.0% (+25.0 points) |
| Discoverability | 90.0% — baseline ran, but no comparable score was available; uplift unavailable | 88.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 26.9% → 67.5% (+40.6 points) | 74.4% → 54.4% (-20.0 points) |
| Efficiency | 87.0% — baseline ran, but no comparable score was available; uplift unavailable | 64.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 93.8% → 88.8% (-5.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 74.9% → 79.2% (+4.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 874,033 | 607,955 | +266,078 | +43.77% | skill 4/4; base 4/4 |
| claude-code | nurec-001 | 241,396 | 74,497 | +166,899 | +224.03% | skill 1/1; base 1/1 |
| claude-code | nurec-002 | 234,198 | 75,312 | +158,886 | +210.97% | skill 1/1; base 1/1 |
| claude-code | nurec-003 | 347,614 | 408,108 | -60,494 | -14.82% | skill 1/1; base 1/1 |
| claude-code | nurec-004 | 50,825 | 50,038 | +787 | +1.57% | skill 1/1; base 1/1 |
| codex | All cases | 612,548 | 340,184 | +272,364 | +80.06% | skill 4/4; base 4/4 |
| codex | nurec-001 | 174,440 | 115,098 | +59,342 | +51.56% | skill 1/1; base 1/1 |
| codex | nurec-002 | 203,925 | 82,212 | +121,713 | +148.05% | skill 1/1; base 1/1 |
| codex | nurec-003 | 202,997 | 111,818 | +91,179 | +81.54% | skill 1/1; base 1/1 |
| codex | nurec-004 | 31,186 | 31,056 | +130 | +0.42% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 1,486,581 | 948,139 | +538,442 | +56.79% | skill 8/8; base 8/8 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 146 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 9 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 4 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cli-reference.md and references/grpc-api.md:
  "### `render-grpc`" in references/cli-reference.md (lines 351-359)
  vs "## 6. `render-grpc` CLI helper" in references/grpc-api.md (lines 487-495) (`references/cli-reference.md:351`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cli-reference.md and references/grpc-api.md:
  "### `render` (in-container, no gRPC)" in references/cli-reference.md (lines 192-213)
  vs "### `serve-grpc`" in references/cli-reference.md (lines 276-297)
  vs "### `render-grpc`" in references/cli-reference.md (lines 332-349)
  vs "## 1. Server" in references/grpc-api.md (lines 37-58)
  vs "## 6. `render-grpc` CLI helper" in references/grpc-api.md (lines 468-485) (`references/cli-reference.md:192`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cli-reference.md and references/configuration.md:
  "## 3. Hydra recipe paths shipped in the source checkout" in references/cli-reference.md (lines 947-962)
  vs "# Physical AI Autonomous Vehicles (PAI) — Hyperion-8.1" in references/cli-reference.md (lines 973-1011)
  vs "### Picking the right recipe by source dataset" in references/configuration.md (lines 31-41) (`references/cli-reference.md:947`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cli-reference.md and references/configuration.md and references/cookbook.md:
  "# Waymo Open Dataset (Waymo-only)" in references/cli-reference.md (lines 963-972)
  vs "### AV — Waymo (Waymo Open Dataset only)" in references/configuration.md (lines 42-64)
  vs "## Train + validate (Waymo Open Dataset, dynamic 3DGUT)" in references/cookbook.md (lines 15-36) (`references/cli-reference.md:963`)
- **HIGH** DUPLICATE/duplicate: Duplicate content found across references/cli-reference.md and references/configuration.md and references/workflows.md:
  "#### Resuming a prior run" in references/cli-reference.md (lines 156-171)
  vs "## Resuming a training run" in references/configuration.md (lines 578-590)
  vs "## Workflow E — Resume training" in references/workflows.md (lines 91-107) (`references/cli-reference.md:156`)
- 150 additional finding(s) are available in the full evaluation artifacts.

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
