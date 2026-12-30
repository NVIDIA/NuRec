## Description: <br>
Helps users find, evaluate, select, and download NVIDIA Physical AI datasets on Hugging Face for autonomous-vehicle, robotics, spatial-intelligence, manipulation, and neural-reconstruction workflows, then routes them to the consuming skill or tool. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and engineers use this catalog to select NVIDIA Physical AI datasets by task, check formats, storage requirements, gating, and dataset-specific licenses, and prepare bounded downloads with a concrete downstream workflow. It is a catalog and routing skill, not a pipeline runtime; the skill's Apache-2.0 license does not replace individual dataset restrictions. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Optional] <br>
**Credential Type(s):** [API key] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Dataset catalog, download recipes, and workflow handoffs](SKILL.md) <br>
- [Physical AI Datasets benchmark](BENCHMARK.md) <br>
- [NuRec consuming skill](../nurec/SKILL.md) <br>
- [Physical AI AV benchmark companion skill](../physical-ai-av-benchmark/SKILL.md) <br>


## Skill Output: <br>
**Output Type(s):** [Dataset recommendations, Shell commands, Code, Configuration instructions] <br>
**Output Format:** [Markdown with dataset tables, links, bash commands, and Python examples] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Recommendations specify the exact repository and selected subset, format, current license, public or gated access, bounded download procedure, estimated storage budget, and consuming workflow with a next action. Verify companion-skill availability before routing; default bulk raw-AV downloads to hyperion_8.1 unless the user explicitly opts out or supplies a specific clip UUID.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions

- **Security:** Is it safe to use? Scored entirely by `security`.
- **Correctness:** Is the answer correct? Scored entirely by `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely by `skill_execution`; not applicable to the no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity (`skill_efficiency`, 50%) and `token_efficiency` (50%). Positive-case routing belongs to Discoverability; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The report includes an overall score; its aggregation formula is not specified. The overall verdict is PASS only when every configured dimension passes for at least one supported agent.

### Underlying signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `skill_execution`: Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether expected workflow behavior was followed.
- `skill_efficiency`: Measures tool-call productivity; this is a legacy wire identifier, not a routing score.
- `token_efficiency`: Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and contributes 50% of Efficiency.

### Comparisons, usage, and thresholds

Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Only Token Efficiency is comparable in the Efficiency comparison.

Token Usage reports actual Tier 3 prompt plus completion tokens, including cached reads without double counting; Delta is with-skill minus without-skill usage, Change is `100 * (with - without) / without`, and Coverage records observed attempts without estimation.

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift is diagnostic and does not override the overall verdict gate. The 50% attempt pass threshold is a separate per-task gate. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 77.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 87.5% (-12.5 points) |
| Correctness | 80.0% → 85.0% (+5.0 points) |
| Discoverability | 91.7% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 40.6% → 67.7% (+27.1 points) |
| Efficiency | 57.3% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 81.4% → 72.5% (-8.9 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
0.1.1 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
