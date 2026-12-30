## Description: <br>
Set up, train, render, serve, export, and tear down NVIDIA Omniverse NuRec / Neural Reconstruction Engine from released source in a development image built on the matching nurec_dev_deps image, covering 3DGUT Gaussian reconstruction from NCore clips, aux data generation, carline adaptation, local or warm serve-grpc rendering of frames and LiDAR sweeps, PLY/depth/mesh/USDZ export, actor editing, metric evaluation, and bounded teardown. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to reconstruct autonomous-vehicle scenes from NCore clips, render camera views and LiDAR sweeps, export simulation artifacts, and manage a NuRec rendering service on supported Linux x86_64 NVIDIA GPU hosts. Per-object asset capture and unsupported sensor-to-NCore conversion are outside its scope. <br>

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
- [Installation and prerequisites](references/install.md) <br>
- [Common command recipes](references/cookbook.md) <br>
- [End-to-end workflows](references/workflows.md) <br>
- [CLI reference](references/cli-reference.md) <br>
- [Hydra configuration](references/configuration.md) <br>
- [Auxiliary data generation](references/aux-data.md) <br>
- [Local rendering](references/local-render.md) <br>
- [Carline adaptation](references/carline-adaptation.md) <br>
- [Warm-server rendering client](references/NUREC_RenderClient/README.md) <br>
- [gRPC API](references/grpc-api.md) <br>
- [Harmonizer integration](references/harmonizer.md) <br>
- [MP4 encoding](references/mp4-encoding.md) <br>
- [Actor editing](references/asset-editing.md) <br>
- [Physical AI dataset rendering](references/physical-ai-render.md) <br>
- [Example workflows](references/example-workflows/README.md) <br>
- [Long-running tasks](references/long-running-tasks.md) <br>
- [Troubleshooting](references/troubleshooting.md) <br>
- [Teardown](references/teardown.md) <br>
- [NuRec skill catalog](references/nurec-skill-catalog.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>
- [NVIDIA NuRec source](https://github.com/NVIDIA/NuRec) <br>
- [NVIDIA Omniverse product page](https://www.nvidia.com/en-us/omniverse/) <br>
- [PhysicalAI-Autonomous-Vehicles-NuRec dataset](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec) <br>
- [NVIDIA Harmonizer model](https://huggingface.co/nvidia/Harmonizer) <br>


## Skill Output: <br>
**Output Type(s):** [Shell commands, Configuration instructions, Files] <br>
**Output Format:** [Markdown with inline bash code blocks; NuRec run outputs (USDZ, checkpoints, YAML metrics, PLY, MP4/PNG)] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Run artifacts are written under the user-specified output directory by the NuRec container] <br>

## Evaluation Agents Used: <br>
- Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`) <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
4 evaluation tasks (3 positive, 1 negative), 1 attempt per task, each in an isolated sandbox pod (`k8s-sandbox`); evaluator version `1.6.16`, evaluation date 2026-12-16. Tier 1 static validation, Tier 2 semantic deduplication, and Tier 3 live agent evaluation were run. <br>

## Evaluation Metrics Used: <br>
Reported benchmark dimensions: <br>
- Security: Is it safe to use? Scored from `security` (100%). <br>
- Correctness: Is the answer correct? Scored from `accuracy` (100%). <br>
- Discoverability: Was the right skill loaded when needed? Scored from `skill_execution` (100%). <br>
- Effectiveness: Did the skill help complete the task? Scored from `goal_accuracy` (50%) + `behavior_check` (50%). <br>
- Efficiency: Did it avoid wasted tool calls and token usage? Scored from `skill_efficiency` (50%) + `token_efficiency` (50%). <br>

Underlying evaluation signals used in this run: <br>
- `security`: Security: unsafe operations, secret leakage, and unauthorized access. <br>
- `skill_execution`: Skill Execution: whether the expected skill was selected, decoys were avoided, and the workflow executed. <br>
- `skill_efficiency`: Tool Productivity: tool-call productivity (legacy wire id; routing is scored under Discoverability). <br>
- `accuracy`: Accuracy: final-answer correctness against the reference answer. <br>
- `goal_accuracy`: Goal Accuracy: whether the user's goal was achieved. <br>
- `behavior_check`: Behavior Check: whether the expected workflow behavior was followed. <br>
- `token_efficiency`: Token Efficiency: actual uncached prompt plus completion usage (50% of Efficiency). <br>



## Evaluation Results: <br>
### Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 87.9% — baseline ran, but no comparable score was available; uplift unavailable | 81.5% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 87.5% → 100.0% (+12.5 points) | 87.5% → 100.0% (+12.5 points) |
| Correctness | 55.0% → 95.0% (+40.0 points) | 75.0% → 100.0% (+25.0 points) |
| Discoverability | 90.0% — baseline ran, but no comparable score was available; uplift unavailable | 88.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 26.9% → 67.5% (+40.6 points) | 74.4% → 54.4% (-20.0 points) |
| Efficiency | 87.0% — baseline ran, but no comparable score was available; uplift unavailable | 64.7% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 93.8% → 88.8% (-5.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 74.9% → 79.2% (+4.3 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

### Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 146 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED WITH OBSERVATIONS** | 2 validator(s); 9 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 4 task(s) |

**Overall verdict: PASS — Recommended for publication**

**Publication Recommendation:** Recommended for publication based on the completed evaluation evidence in this report.

## Skill Version(s): <br>
0.3.0 (source: frontmatter) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
