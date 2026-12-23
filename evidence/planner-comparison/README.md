# Planner comparison: one `move_to`, two planners

personalrobotics/ssrobot#261 asks that an application can change its planner without
changing what it asks for. This is Geodude's slice of that claim: one `GeodudeArm.move_to`
planned with sscbirrt or with ssompl, OMPL's planners behind ssrobot's contract, on the
same snapshot, compared by what the two runs mean. It mirrors ssrobot's
`examples/planner_comparison/` for the `ur5_like` arm.

## The application

`Geodude(ctx, package, motion_planner=NAME)` chooses the planner `move_to` uses, and so
`go_to` and `go_home`. `geodude.robot.MOTION_PLANNERS` maps each name, once per arm, to
the planner and the processor its results need, with every option stated:

| Name | Planner | Processor |
| --- | --- | --- |
| `sscbirrt` (default) | the arm's skill planner, `recycling.planners(...)[0]`: `CBiRRT` with ssik kinematics and `CBiRRTConfig(edge_resolution=0.01)` | none: sscbirrt times its own motion |
| `ssompl` | `OmplPlanner(description, OmplOptions(planner="RRTConnect", simplify="reduce", resolution=0.01))` | `RestToRestProcessor()`: ssompl returns a geometric path |

That map is the only code that knows which planner runs. `move_to` unpacks the pair and
passes both to `plan_to_configuration` and `ctx.execute`; it never branches on it. The
skills (grasp, place, drop, recovery) always plan with sscbirrt.

## The run

`scripts/planner_comparison.py run --planner NAME --out DIR`:

1. Stages the recycling demo's scene at seed 0, one can and both bins, as
   `geodude-recycling --seed 0` does, and opens it with `recycling.runtime`.
2. Builds `Geodude(ctx, package, motion_planner=NAME)`, with both arms at `ready`.
3. Captures one snapshot and builds, through the manipulator view, the request
   `right.move_to(GOAL)` builds: a configuration goal for the right arm, with every other
   option the request's default (no clearance, seed 0, a 10 s budget, full speed). `GOAL`
   is a valid configuration from a seeded sample around `ready`. The joint-space
   straight line to it sweeps the right wrist and gripper through the left arm: 37 of
   101 samples along it are in collision. So each planner must search.
4. In the same snapshot, asks the planner for a pose goal: the right hand's pose at
   `GOAL`. It records the goal kinds the planner declares for that request, what
   `ctx.plan` does with it, and what the adapter's own `plan` returns.
5. Plans and prepares the configuration request with the arm's `motion`, then calls
   `right.move_to(GOAL)`, which plans, prepares and executes it. The run requires that
   what `move_to` compiled and submitted is that preparation, of that request, on that
   snapshot.
6. Writes the trace, a run bundle, the snapshot, the request and the result, as
   ssrobot's wire JSON, and `run.json`, which summarizes them.

`compare RUN RUN --out DIR` requires both runs' `snapshot.json` and `request.json` to be
byte-identical, and their staged scenes (seed, objects, fixtures) equal. It verifies each
bundle with `ssrobot.open_bundle` and reads its trace back. It writes `comparison.json`
with the shared snapshot and request beside it. It compares only meaning: each result's
planner, backend and recorded options; its status and whether it holds a path, a
trajectory or both; each validation report's subject, verdict, validator, policy and
guarantee; the processor, the readiness checks, and the validity of the source and the
compiled command; that `move_to` ran exactly this preparation; the end state, and whether
every joint ended within the runtime's 0.01 rad goal tolerance; what the bundle records;
and the pose-goal outcomes. It never compares paths, durations, waypoint counts or
planning times. Neither the request nor ssrobot's contract asks two planners to agree on
those.

## What it shows

- **The same request reaches both planners.** Both runs used the same snapshot and the
  same request, fingerprint for fingerprint, and in each run `move_to` compiled and
  submitted exactly the motion planned for that request.
- **Both succeed through the same path.** Each plan succeeded with a valid report from
  its own validator. The same six readiness checks passed, `move_to` returned
  `succeeded`, and the arm ended within tolerance of the goal. Each bundle verifies and
  records the chain from snapshot to terminal state.
- **Differences are each planner's declared behavior.** sscbirrt returns a path and a
  timed trajectory, validated under `joint_l2_subdivision`, and needs no processor.
  ssompl returns a path alone, validated under `joint_max_subdivision`, and records its
  options in an `ompl.options` diagnostic; `RestToRestProcessor` times it. sscbirrt
  records its options in an `sscbirrt.options` diagnostic (ssrobot 0.1.3,
  personalrobotics/ssrobot#327).
- **A backend-specific refusal is typed.** For the pose goal, sscbirrt declares
  configuration, offset, pose and TSR goals, and plans it. ssompl declares configuration
  goals only: `ctx.plan` refuses the request before planning with a `CapabilityError`
  whose code is `unsupported_goal`, and the adapter, asked directly, returns a
  `PlanResult` with status `invalid_input` and the same code. Nothing else is raised, and
  nothing substitutes another planner or goal.

## Files

- **`comparison.json`, `snapshot.json`, `request.json`:** the comparison and the inputs
  both runs shared, from the first of two passes in
  `20261223T031533Z-planner-comparison.log`.
- **`20261223T031533Z-planner-comparison.sh`** and **`.log`:** the script that ran it
  and its log: the commit (efe131d, clean), the host's load, the installed versions
  (ssrobot 0.1.3, ssompl 0.1.0, ompl 2.0.1, sscbirrt 4.0.0, MuJoCo 4.0.1), each run's
  outcome, the repeat check, and the files' SHA-256.

The run bundles, about 40 MB each, are not committed. CI's `planner-comparison` job
uploads both runs, bundles included, as its `planner-comparison` artifact.

## How it ran, and reproducing it

On Linux x86-64 (kernel 7.0.0-38-generic), Python 3.13.3, `OPENBLAS_CORETYPE=Haswell`, from a
clean worktree at the commit, after `uv sync --locked --extra ssompl`. From the
repository root:

```sh
uv sync --locked --extra ssompl
uv run python scripts/planner_comparison.py run --planner sscbirrt --out runs/sscbirrt
uv run python scripts/planner_comparison.py run --planner ssompl --out runs/ssompl
uv run python scripts/planner_comparison.py compare runs/sscbirrt runs/ssompl --out runs/comparison
for f in comparison.json snapshot.json request.json; do
  diff "evidence/planner-comparison/$f" "runs/comparison/$f"
done
```

Each run takes a few seconds. On that host, two passes gave byte-identical traces,
results, `run.json`s, bundle manifests and comparisons. CI's `planner-comparison` job
runs exactly these commands on a clean runner and fails unless the three files are
byte-identical to the committed ones.

On macOS arm64 the snapshot, the request and every outcome are the same, and two passes
are byte-identical. Only `pose_request` differs: the pose goal is the forward kinematics
of `GOAL`, whose last bits depend on the platform's floating point.
