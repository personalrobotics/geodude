"""One Geodude ``move_to``, planned by sscbirrt or by ssompl on the same snapshot
(ssrobot#261).

``python scripts/planner_comparison.py run --planner NAME --out DIR`` stages the
recycling demo's scene at seed 0, one can and both bins, and builds a ``Geodude`` whose
``motion_planner`` is ``NAME`` (``geodude.robot.MOTION_PLANNERS``). With the robot at its
start, it captures one snapshot and builds, through the manipulator view, the request
``right.move_to(GOAL)`` builds. In the same snapshot it asks the planner for a pose goal,
the backend-specific refusal a comparison needs. It plans and prepares the request with
the arm's ``motion``, the planner and processor ``move_to`` uses, and then calls
``right.move_to(GOAL)``, Geodude's own configuration-goal motion, which plans, prepares
and executes it. The run requires that what ``move_to`` compiled and submitted is exactly
that preparation, of that request, on that snapshot. It writes the trace, a run bundle,
the snapshot, the request, the result, and ``run.json`` to the new directory ``DIR``.

``python scripts/planner_comparison.py compare RUN RUN --out DIR`` reads two such runs,
one per planner, verifies each run bundle, and writes their semantic comparison,
``comparison.json``, beside the snapshot and request both runs used: the same scene,
snapshot and request, and for each planner its result's provenance, status, evidence,
preparation and execution, never its path or timings. ssompl needs the
``geodude[ssompl]`` extra. See ``evidence/planner-comparison/README.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import ssrobot
from ssrobot import (
    CapabilityError,
    ConfigurationGoal,
    ContactKind,
    ExecutionState,
    JsonlTrace,
    PlanResult,
    PoseGoal,
    RobotContext,
    TraceKind,
    load_installed_package,
)
from ssrobot.planning_contracts import planned

from geodude import recycling
from geodude.robot import MOTION_PLANNERS, Geodude
from geodude.scene import stage_scene

SEED = 0
"""The recycling demo's seed: ``geodude-recycling --seed 0`` stages this scene."""
OBJECTS = {"can": 1}
SIDE = "right"
"""The arm that moves: the one on can_0's side of the worktop."""
GOAL = (3.389, -2.145, -1.315, -0.98, 1.787, 0.038)
"""The right arm's goal: a valid configuration, from a seeded sample around the start,
whose joint-space straight line from the start sweeps the right wrist and gripper through
the left arm, at rest at ``ready``, so each planner must search around it."""
LINE_SAMPLES = 101
"""Configurations checked along the straight line, ends included."""
GOAL_TOLERANCE = 0.01
"""The runtime's goal tolerance, rad (``MujocoRuntime``'s default, which
``recycling.runtime`` keeps): how close each joint must end to the goal for
``reached_goal``."""
POSE_TOLERANCES = (1e-3, 1e-2)
"""The pose goal's position (m) and rotation (rad) tolerances."""
SHARED = ("snapshot.json", "request.json")
"""The files every run writes that must be byte-identical: the snapshot and the request."""


def run(name: str, out: Path) -> dict[str, Any]:
    """Stage the scene and ``move_to`` ``GOAL`` with the planner ``name``, into the new
    directory ``out``, and return ``run.json``."""
    package = load_installed_package("geodude_assets")
    out.mkdir(parents=True)
    scene = stage_scene(out / "scene", package, objects=OBJECTS, fixtures=recycling.BINS, seed=SEED)
    trace_path = out / "trace.jsonl"
    with (
        JsonlTrace(trace_path) as trace,
        RobotContext(
            package.description,
            recycling.runtime(package, scene),
            sinks=[trace],
            object_poses=recycling.OBJECT_POSES,
        ) as ctx,
    ):
        robot = Geodude(ctx, package, motion_planner=name)
        arm = robot.arm(SIDE)
        planner, processor = arm.motion
        view = ctx.manipulator(arm.arm.manipulator)
        snapshot = ctx.snapshot()
        # move_to's request: its configuration goal, and every other option the default.
        request = view.request(ConfigurationGoal(configurations=(GOAL,)), snapshot=snapshot)
        # The request keeps no clearance, so neither does this scene.
        planning = ctx.planning_scene(snapshot, view.group)
        start = arm.joint_positions()
        line = [
            tuple(s + (g - s) * i / (LINE_SAMPLES - 1) for s, g in zip(start, GOAL, strict=True))
            for i in range(LINE_SAMPLES)
        ]
        blocked = [q for q in line if not planning.is_valid(q)]
        blockers = sorted(
            {
                c.first
                for q in blocked
                for c in planning.contacts(q)
                if c.kind is ContactKind.ROBOT_ENVIRONMENT
            }
        )

        # The backend-specific refusal, asked before anything moves, in the same snapshot:
        # the goal configuration's hand pose, as a pose goal.
        assert view.frame is not None  # each Geodude arm has a hand
        pose_goal = PoseGoal(
            pose=planning.forward_kinematics(GOAL, view.frame),
            position_tolerance=POSE_TOLERANCES[0],
            rotation_tolerance=POSE_TOLERANCES[1],
        )
        pose_request = view.request(pose_goal, snapshot=snapshot)
        pose_probe = {
            "request": pose_request.fingerprint(),
            "declared_goals": sorted(str(g) for g in planner.capabilities(pose_request).goals),
            "context_plan": _attempt(
                lambda: ctx.plan(
                    pose_request, snapshot=snapshot, planner=planner, processor=processor
                )
            ),
            "adapter_plan": _attempt(lambda: planned(planner, pose_request, planning)),
        }

        result = ctx.plan(request, snapshot=snapshot, planner=planner, processor=processor)
        if not result.succeeded:
            raise SystemExit(f"{name}: the plan {result.status.value}")
        prepared = ctx.prepare(result, planner=planner, processor=processor)
        state = arm.move_to(GOAL)
        final = arm.joint_positions()

    bundle_path = out / "bundle"
    ssrobot.write_bundle(bundle_path, trace=trace_path, package=package, model="mjcf", scene=scene)
    compiled, submission = _motion(ssrobot.open_bundle(bundle_path).records)
    (out / "snapshot.json").write_text(ssrobot.dumps(snapshot) + "\n", encoding="utf-8")
    (out / "request.json").write_text(ssrobot.dumps(request) + "\n", encoding="utf-8")
    (out / "result.json").write_text(ssrobot.dumps(result) + "\n", encoding="utf-8")
    reached = max(abs(f - g) for f, g in zip(final, GOAL, strict=True))
    manifest = json.loads((scene.parent / "manifest.json").read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "planner": name,
        "robot": package.description.name,
        "scene": {k: manifest[k] for k in ("seed", "objects", "fixtures")},
        "snapshot": snapshot.fingerprint(),
        "request": {
            "fingerprint": request.fingerprint(),
            "arm": SIDE,
            "group": request.group,
            "goal": list(GOAL),
            "clearance_m": request.clearance_m,
            "seed": request.seed,
            "timeout_s": request.timeout_s,
        },
        "straight_line": {
            "samples": LINE_SAMPLES,
            "blocked": len(blocked),
            "blocked_by": blockers,
        },
        "result": _result(result),
        "processor": None if processor is None else type(processor).__name__,
        "preparation": {
            "fingerprint": _fingerprint(prepared),
            "checks": [{"name": c.name, "passed": c.passed} for c in prepared.checks],
            "source_valid": prepared.source_validation.valid,
            "command_valid": prepared.compiled_validation.valid,
            "geometry_preserved": prepared.geometry_preserved,
        },
        "move_to": {
            "request_is_this": compiled.request.fingerprint() == request.fingerprint(),
            "compiled_this_preparation": _fingerprint(compiled) == _fingerprint(prepared),
            "on_this_snapshot": submission.snapshot == snapshot.fingerprint(),
        },
        "execution": {
            "state": state,
            "goal_tolerance": GOAL_TOLERANCE,
            "largest_joint_error": reached,
            "reached_goal": reached <= GOAL_TOLERANCE,
        },
        "pose_goal": pose_probe,
        "trace_sha256": _sha256(trace_path),
        "bundle_manifest_sha256": _sha256(bundle_path / "bundle.json"),
    }
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _motion(
    records: Sequence[ssrobot.TraceRecord],
) -> tuple[ssrobot.PreparedTrajectory, ssrobot.Submission]:
    """The run's one compiled motion, and the submission naming it."""
    compiled = [r.payload for r in records if r.kind is TraceKind.COMPILED]
    submitted = [r.payload for r in records if r.kind is TraceKind.SUBMITTED]
    if len(compiled) != 1 or len(submitted) != 1:
        raise SystemExit("expected one compiled and one submitted record")
    prepared, submission = compiled[0], submitted[0]
    assert isinstance(prepared, ssrobot.PreparedTrajectory)
    assert isinstance(submission, ssrobot.Submission)
    return prepared, submission


def _attempt(plan: Callable[[], PlanResult]) -> dict[str, Any]:
    """How one planning call ended: a result's status and first diagnostic, or the
    refusal the contract raises before planning."""
    try:
        result = plan()
    except CapabilityError as e:
        return {"outcome": "refused", "error": type(e).__name__, "code": e.code}
    first = result.diagnostics[0].code if result.diagnostics else None
    return {"outcome": "result", "status": result.status.value, "code": first}


def _result(result: PlanResult) -> dict[str, Any]:
    """What a result records about itself, without its motion's shape."""
    return {
        "planner": result.planner,
        "backend": result.backend,
        "status": result.status.value,
        "diagnostics": [{"code": d.code, "message": d.message} for d in result.diagnostics],
        "path": result.path is not None,
        "trajectory": result.trajectory is not None,
        "validation": [
            {
                "subject": v.subject.value,
                "valid": v.valid,
                "validator": v.validator.implementation,
                "policy": v.validator.policy.name,
                "guarantee": v.validator.policy.guarantee.value,
            }
            for v in result.validation
        ],
    }


def compare(runs: Sequence[Path]) -> dict[str, Any]:
    """The semantic comparison of one run per planner. Each run's bundle is verified, and
    its trace must show the run's own snapshot and request compiled, submitted, and
    succeeded."""
    reports = [json.loads((r / "run.json").read_text(encoding="utf-8")) for r in runs]
    names = sorted(r["planner"] for r in reports)
    if names != sorted(MOTION_PLANNERS):
        raise SystemExit(f"expected one run per planner, {sorted(MOTION_PLANNERS)}; got {names}")
    for name in SHARED:
        if len({(r / name).read_bytes() for r in runs}) != 1:
            raise SystemExit(f"the runs' {name} differ")
    common = ("robot", "scene", "snapshot", "request", "straight_line")
    first = reports[0]
    per_planner: dict[str, Any] = {}
    for path, report in sorted(zip(runs, reports, strict=True), key=lambda p: p[1]["planner"]):
        for key in common:
            if report[key] != first[key]:
                raise SystemExit(f"{path}: its {key} differs from {runs[0]}'s")
        result = report["result"]
        per_planner[report["planner"]] = {
            "planner": result["planner"],
            "backend": result["backend"],
            "options": [d for d in result["diagnostics"] if "." in d["code"]],
            "status": result["status"],
            "motion": {"path": result["path"], "trajectory": result["trajectory"]},
            "validation": result["validation"],
            "processor": report["processor"],
            "preparation": {k: v for k, v in report["preparation"].items() if k != "fingerprint"},
            "move_to": report["move_to"],
            "execution": {
                k: v for k, v in report["execution"].items() if k != "largest_joint_error"
            },
            "bundle": _bundle(path / "bundle", report),
            "pose_goal": {k: v for k, v in report["pose_goal"].items() if k != "request"},
        }
    return {
        "robot": first["robot"],
        "scene": first["scene"],
        "snapshot": first["snapshot"],
        "request": first["request"],
        "pose_request": _same([r["pose_goal"]["request"] for r in reports], "pose request"),
        "straight_line": first["straight_line"],
        "planners": per_planner,
    }


def _bundle(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    """What the run bundle itself shows, read back after verifying it."""
    bundle = ssrobot.open_bundle(path)
    prepared, submission = _motion(bundle.records)
    snapshots = [r.payload for r in bundle.records if r.kind is TraceKind.SNAPSHOT]
    statuses = [
        r.payload
        for r in bundle.records
        if r.kind is TraceKind.STATUS and isinstance(r.payload, ssrobot.ExecutionStatus)
    ]
    return {
        "verifies": True,  # open_bundle raises otherwise
        "snapshot_recorded": any(
            isinstance(s, ssrobot.SceneSnapshot) and s.fingerprint() == report["snapshot"]
            for s in snapshots
        ),
        "compiled_request_matches": prepared.request.fingerprint()
        == report["request"]["fingerprint"],
        "compiled_is_the_preparation": _fingerprint(prepared)
        == report["preparation"]["fingerprint"],
        "submission_names_it": submission.prepared == _fingerprint(prepared)
        and submission.snapshot == report["snapshot"],
        "terminal_state": statuses[-1].state.value,
    }


def _same(values: list[str], what: str) -> str:
    if len(set(values)) != 1:
        raise SystemExit(f"the runs' {what}s differ: {values}")
    return values[0]


def _fingerprint(record: ssrobot.PreparedTrajectory) -> str:
    """A record's fingerprint as ssrobot computes it, for a record that has no
    ``fingerprint()``: SHA-256 of its canonical JSON, keys sorted, no spaces."""
    canonical = json.dumps(json.loads(ssrobot.dumps(record)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="planner_comparison.py", description=(__doc__ or "").split("\n\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="move_to and record with one planner")
    run_parser.add_argument("--planner", choices=sorted(MOTION_PLANNERS), required=True)
    run_parser.add_argument("--out", type=Path, required=True, help="a new directory")
    compare_parser = commands.add_parser("compare", help="compare one run per planner")
    compare_parser.add_argument("runs", type=Path, nargs=2)
    compare_parser.add_argument(
        "--out", type=Path, required=True, help="the directory for the comparison"
    )
    args = parser.parse_args(argv)

    if args.command == "run":
        report = run(args.planner, args.out)
        execution = report["execution"]
        print(
            f"{args.planner}: {report['result']['status']}, move_to {execution['state']}, "
            f"reached the goal: {execution['reached_goal']}; see {args.out}"
        )
        ok = execution["state"] == ExecutionState.SUCCEEDED.value and execution["reached_goal"]
        return 0 if ok and all(report["move_to"].values()) else 1

    comparison = compare(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    for name in SHARED:
        (args.out / name).write_bytes((args.runs[0] / name).read_bytes())
    print(f"wrote {', '.join(['comparison.json', *SHARED])} to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
