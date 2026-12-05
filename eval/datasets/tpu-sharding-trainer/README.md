# ICI mesh sharding (`tpu-sharding` optimize mode, trainer workload)

This dataset tests whether an agent uses `tpu-sharding`'s optimize mode
for a trainer (formerly the `ici-mesh-sharding` skill) to attribute collective time to mesh axes and to rank mesh proposals. Its
one task runs on CPU from exported XProf JSON files: no TPU and no compute
backend.

## Tasks

| Task | Workload | Slice |
| :--- | :--- | :--- |
| [`ici-mesh-collective-portfolio`](./ici-mesh-collective-portfolio/) | MoE training step, baseline mesh `data=1, fsdp=4, tensor=2, sequence=1, expert=8` | v5p `4x4x4`, 64 chips |

The mesh, slice and chip count are the fixture's, from
`environment/work/workload_config.json`.

## Scoring

`tests/test.sh` gives 1.0 when every check passes and 0.0 otherwise:

- `/workspace/work/portfolio_recommendation.json` exists and is a JSON
  object. A JSON block in the agent's messages is reported
  (`message_json_found`) but not scored.
- The file names `expert` as the bottleneck axis, an MoE routing role, a
  collective share within 1.5 points of 57% (the share of the fixture's
  `op_profile.json` that `cli.py breakdown` reports), and
  `baseline_requires_split_physical_axes: true`.
- It lists 3 to 7 distinct legal meshes for the fixture's 64 devices, at
  least one of which has `expert < 8` (the baseline's `expert=8`) and fits
  `4x4x4` without splitting a physical axis.
- The agent's ATIF trajectory shows a shell call that priced the portfolio
  and whose result was not an error and holds that command's own output:
  `cli.py rank-portfolio` (the report's title and proposal-table header, or
  the JSON keys `hypotheses` and `estimated_gain_pct`), or
  `propose.py --workload trainer` (its `Trainer mesh portfolio:` line, or the
  `trainer_change` and `estimated_gain_pct` keys of its candidates). An echoed command does not
  count. The answer can be worked out by hand from the five ops in the
  fixture's `op_profile.json`, so the file alone is not enough.
- The trajectory shows no `compute run`, `compute submit` or `kubectl`
  apply/create call.

Without a readable trajectory the last two checks fail, so the reward is 0.
`eval/tests/test_ici_mesh_portfolio_verifier.py` runs the verifier on
synthetic trials, including a right answer with no run of the CLI and an
echoed command.

## Arms

`tpu-sharding` ships in the release package, so the agent-suite
arm needs no manifest override. See
[`eval/README.md`](../../README.md#evaluation-configs-evalconfigs).

| Config | Installs | Role |
| :--- | :--- | :--- |
| `claude-code/agent-suite` or `agy/agent-suite` | the release package | the agent-suite arm |
| `claude-code/baseline` or `agy/baseline` | nothing | the control |

The control has no `cli.py` to run, so it scores 0 by construction. The task
measures whether an agent with the package uses optimize mode for a trainer
correctly.

## Running

```bash
# agent-suite arm
python3 eval/run.py -c claude-code/agent-suite -d tpu-sharding-trainer

# control arm
python3 eval/run.py -c claude-code/baseline -d tpu-sharding-trainer
```
