## Description: <br>
Run the NuRec AV benchmark workflow on one NVIDIA PhysicalAI-Autonomous-Vehicles clip on a new Brev GPU instance, using a source checkout and the pinned development dependencies image. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to prepare a Brev GPU instance, run and monitor the documented single-clip NuRec AV benchmark, collect results, and manage instance cleanup with user approval. Users retain control of interactive authentication, secrets, spending decisions, and lifecycle actions. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Yes] <br>
**Credential Type(s):** [API key, Other [Brev interactive login]] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Benchmark evaluation report](BENCHMARK.md) <br>
- [Physical AI Datasets — verifying secrets safely](../physical-ai-datasets/SKILL.md) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Analysis, Files] <br>
**Output Format:** [Shell commands and a short textual report, with workflow-generated metrics, manifests, logs, and user-selected copied artifacts] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [The final report covers task times, key metrics or missing results, file locations, uncopied outputs, failures and responses, and verified or unverified instance state with applicable billing warnings. Modified-settings runs are labeled non-benchmark diagnostics. The downloaded dataset clip must not be copied back or redistributed.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? Equal-weight goal completion and expected workflow adherence. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? Equal-weight tool-call productivity and token efficiency. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security`: checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: checks final-answer correctness against the reference answer.
- `skill_execution`: checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy`: checks whether the user's goal was achieved.
- `behavior_check`: checks whether expected workflow behavior was followed.
- `skill_efficiency`: measures tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability instead.
- `token_efficiency`: uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Scoring and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. The Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL; lift is diagnostic and does not override the dimension gate. The 50% attempt pass threshold is a separate per-task gate. N/A sources are omitted, remaining weights are renormalized, and affected dimensions are marked partial. A negative case without a routing target is N/A.

Baseline means the same task attempted without the target skill. Uplift is measured in percentage points from displayed scores. Shared-source comparisons use identical signals and weights across conditions and do not replace full dimension scores. Discoverability is not applicable to a no-skill baseline. Only Token Efficiency is comparable in the Efficiency comparison.

Token Usage reports actual Tier 3 execution tokens for each agent/case pair and condition. Total tokens are prompt plus completion, including cached reads without counting them twice; the Efficiency score instead uses `(prompt - cached) + completion`. Token delta is with-skill minus without-skill usage; percentage change is `100 * (with - without) / without`. Coverage records observed attempts and is never estimated.

Tier 1 static validation reports validator and finding counts; Tier 2 semantic deduplication reports validator and finding counts; Tier 3 live evaluation reports agent and task counts. Tier 1 SkillSpector provenance records the OpenAI adapter, model `openai/openai/gpt-5.2`, analyzer revision `2.13.5`, and nondeterministic/provider-default operation. Provider was not recorded; temperature and reasoning effort used provider defaults, seed was unset, and none of these controls was forwarded. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 84.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 85.0% → 100.0% (+15.0 points) |
| Discoverability | 83.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 56.3% → 62.5% (+6.2 points) |
| Efficiency | 77.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 89.9% → 87.2% (-2.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.0 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
