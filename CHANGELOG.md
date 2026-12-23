# Changelog

## Unreleased

- **ssrobot 0.1.3 and ssgrasping 0.1.1** (personalrobotics/ssrobot#338). ssrobot's `CBiRRT` now keeps a path constraint exactly: it plans each straight line narrowed by 2 mm and refuses one too thin for that, so Geodude's 2 mm line no longer plans.
  - `recycling.LINE_TOLERANCE_M` is 4 mm, from 2 mm: narrowed, it plans the corridor 2 mm planned before, now guaranteed inside the declared line.
  - On the `catalog` corpus, 176 of 300 objects are recycled, from 174 at 88fe6b3, and 2 of 60 rounds cleared, from 1. Nine objects change verdict, netting +2: master_chef_can (3006) and bleach_cleanser (3019) no longer fail at `drop.transfer`; pudding_box fails at `drop.release` in 3037 instead of 3012 and 3019; bleach_cleanser (3033) is recycled without recovery; mustard_bottle (3037) is `grasp.obstructed:missed` instead of recycled at its retry; and power_drill, unsupported, finds no plan for a different stage in 3002 and 3026.
  - On the `development` corpus, 197 of 200 are recycled and 38 of 40 rounds cleared, as at 88fe6b3. Three pop_tarts_case objects change verdict, netting zero (19, 24, 34).
  - No line is refused as too thin and no plan fails the exact check. Every round's plans and timing differ, so the changes are not attributed to the line or to planning separately.
  - The planner comparison's `comparison.json` now records sscbirrt's `sscbirrt.options` diagnostic (ssrobot#327); nothing else in it changes.
- **`move_to` with either sscbirrt or ssompl** (ssrobot#261). `Geodude(..., motion_planner="ssompl")` plans `GeodudeArm.move_to`, and `go_to` and `go_home` through it, with ssompl 0.1.0, OMPL's RRTConnect behind ssrobot's planner contract, and times its paths with ssrobot's `RestToRestProcessor`. `motion_planner="sscbirrt"`, the default, is the arm's skill planner, as before. The skills always plan with sscbirrt.
  - `geodude.robot.MOTION_PLANNERS` maps each name to the planner and processor it builds; nothing else branches on the planner.
  - ssompl is the optional `ssompl` extra, not a dependency: ompl 2.0.1 has wheels only for Linux x86-64 and macOS 15 or later.
  - `scripts/planner_comparison.py` plans one `move_to` with each on the same snapshot and request, and compares the runs by meaning. CI's `planner-comparison` job checks it against [`evidence/planner-comparison/`](evidence/planner-comparison/).
- **ssrobot 0.1.2**, which ssompl requires. Behaviour is unchanged: besides the planner conformance kit, which Geodude does not import, 0.1.2 adds `PlannerCapabilities.cancellation`, which ssrobot never reads at run time and sscbirrt now declares, and rewords two field descriptions.

- **ssrobot and ssgrasping from PyPI** (ssgrasping#62): ssrobot moves from c012b5c to the 0.1.1 release, and ssgrasping from 0fc4870 to the 0.1.0 release, instead of Git commits. prl_assets and geodude_assets stay pinned by commit.
  - Behaviour is unchanged: ssgrasping's source is identical at both, and ssrobot's differs only in `ssrobot.demo`, which Geodude does not import.
- **Dependencies:** sstsr 4.5.0, ssgrasping cdab288 and ssmjviser 1.0.1.
  - sstsr 4.5.0 adds enveloping grips for the JACO2 only.
  - ssgrasping cdab288 adds an opt-in `assume_unobserved` for hands whose opening can't show a grasp (ssgrasping#59).
  - ssmjviser 1.0.1 types its render adapter (mj_viser#62).
  - The Robotiq hands' behaviour is unchanged: the `catalog` development corpus gives the same outcomes at both pins.
- **Gripper commands go through ssrobot's checked `grip`** (#289). ssrobot moves to 402b9c2 and ssgrasping to 4d4ebda, where every gripper command is checked against the planning scene.
  - `GeodudeArm.open`, `GeodudeArm.close` and the recycling release call `ctx.grip`, naming what the fingers may touch, instead of checking with ssgrasping's `obstructing` and then submitting. `close` allows the object the hand holds.
  - A refused command's detail is now ssrobot's message, naming each contact as `first/second`.
  - The outcomes are unchanged: the `catalog` and `development` corpora give the same verdict for every object, and the same simulated time, as at 80edf9d.
- **MuJoCo 4.0.1** (#287): ssrobot moves to c012b5c (MuJoCo 4.0.1, sscbirrt 4.0.0), ssgrasping to 0fc4870, ssmjviser to 1.2.0, prl_assets to 5838b06 and geodude_assets to 9b53f79.
  - The totals are unchanged. On the `catalog` corpus, 174 of 300 objects are recycled, as at f4144bb on MuJoCo 3.14. On the `development` corpus, 197 of 200 are, with 38 of 40 rounds cleared, and every object's verdict is the same.
  - On `catalog`, 9 objects change verdict, netting to zero:
    - herring_tin (3004) and mustard_bottle (3037) are no longer missed;
    - pudding_box stays attached after its release in rounds 3012 and 3019, and no longer in 3037;
    - bleach_cleanser slips in its transfer in 3019, where the opening guard stops it.
- **`RecyclingRun` version 5, evaluation format 11:** outcomes may carry ssgrasping's new reason `transition_unobserved`, which a version 4 decoder rejects. Geodude's hands never produce it.

## v4.0.0 (2026-11-12)

Geodude 4.0, on ssrobot and ssgrasping, becomes `geodude` (#212).
- **The project moves to the root.** The application developed in `v4/` (#208 onward) is now the repository's project. The 3.x sources, tests, docs and dependencies (mj_manipulator, mj_environment, the old mj-viser) are removed; 3.x remains at `v3.1.0`.
- **What it does:**
  - **Recycling:** seeded scenes, both arms raced for each object, bin drops and worktop placement.
  - **Recovery** by the failed stage's rule (#210).
  - **The robot API**, `geodude.robot` (#209).
  - **Typed, versioned outcomes and run bundles.**
- **Evidence:**
  - the frozen cutover corpus, 199 of 200 objects (#213);
  - the frozen catalog corpus: 18 of 30 kinds supported, 174 of their 180 instances recycled (#267).
- **Classification:** #213's ledger classifies every 3.x capability as preserved, replaced, removed or deferred. The README's "From 3.x" maps the calls.
- **CI:** one `test` job from the root lock. The installed-wheel check refuses any 3.x module by name (`check_installed.LEGACY`).

## v3.1.0 (2026-11-12)

The last 3.x release. Geodude 4.0, on ssrobot and ssgrasping, replaces it (#212). The 3.x console, chat, and teleoperation remain available from this tag through its lock: `UV_NO_SOURCES=true uv sync --locked` in a clone of it. Its git dependencies are unpinned in `pyproject.toml`, so installing the tag without the lock resolves them at their current branches, which no longer agree with it (prl_assets now requires sstsr 4). No behavior changes beyond those listed:

- `reset` cleans up through `ctx.reset_state()` and `ctx.reset_to_keyframe()`, and re-syncs the controller after `setup_scene` (ef2377e, 921c249, 95a2578, dec2e35).
- `request_abort` also deactivates teleoperation (45b6a78).
- viser and mj-viser are declared as direct dependencies (#195).
- sstsr from PyPI, `>=3.4,<4` (322a3ee, #203).
- UR5e IK from ssik, built from the live model, not EAIK (#204); mj_manipulator at #180 in `uv.lock` (#205).

## v3.0.0 (2026-04-17)

203 commits since v2.0.0. Near-total rewrite of internals; public API stable but behavior and architecture transformed. Coordinated with mj_manipulator v2.0.0.

### New features

- **Natural language chat** — IPython console with integrated LLM (Anthropic Claude) for robot control via natural language. Browser chat panel in Viser with thinking indicator, timestamps, collapsible tool calls, cost tracking. `run_python` tool lets the LLM execute arbitrary robot API. (#96, #139, #142)

- **Browser-based viewer** — `--viser` flag launches mj_viser web viewer with teleop tab, F/T sensor panels, tabbed layout (Chat + Sensors), status HUD, and Stop button. Replaces mjpython for daily use. (#131, #144, #152)

- **Unified arm scope** — `robot.left` / `robot.right` provide a single interface with all arm, gripper, and planning methods. Tab completion works in IPython. Replaces the split `robot.left_arm` / `robot.left_base` API. `robot.left.close()` / `robot.left.open()` for gripper control. (#108, #104, #125, #129)

- **Demo system** — `python -m geodude --demo recycling` with scenario discovery, `--list-demos`, and `save_demo`. IPython console as the primary interface. Removed standalone example scripts. (#101)

- **Generalized placement** — `robot.place()` works on surfaces (boxes, cylinders), not just containers. Derives placement surfaces from destination geometry via face enumeration. Drop clearance adapts to held object size. (#110)

- **LiftBase BT node** — moves the Vention base up after grasp, checks surface clearance as the post-condition (not contact inspection). Writes `grasp_confirmed` to blackboard. (#173, #106)

- **Perception integration** — `SimPerceptionService` wired; `robot.perception.refresh()` before planning cycles. (#175)

- **Wrist F/T sensors** — both arms report 6-axis wrench via mj_manipulator's F/T infrastructure. `tare_ft()` forwarding, auto-clear on reset. (#94)

- **Recycling demo expansion** — pool of 11 object types (cans, spam cans, pop-tarts, sugar boxes, wooden blocks, etc.), 5 random per run. Herring tin removed (too flat for reliable grasping).

### Architecture changes

- **Primitives rewrite** — `pickup` / `place` / `go_home` reduced from 581 → 315 LOC. Delegates to mj_manipulator primitives with Geodude-specific additions (VentionBase homing, geodude_pickup/place BT subtrees). (#170)

- **BT recovery removed** — centralized `_recover` in primitives replaces per-subtree recovery. Simpler, more predictable failure handling. (#109)

- **Fork-based planning** — `_plan_single` uses `env.fork()` for isolated planning instead of teleporting the Vention base. No side effects during plan exploration. (#187)

- **GraspSource delegation** — `PrlAssetsGraspSource` from mj_manipulator replaces Geodude's copy. (#162)

- **Console delegation** — generic console infrastructure from mj_manipulator. (#161)

- **StatusHud delegation** — uses mj_manipulator's `StatusHud`, deleted Geodude's copy. (#168, #169)

- **Scoped teleop** — per-arm ownership via `OwnershipRegistry`; `_arm_preempted` skips unavailable arms. (#159, #164, #165)

### Bug fixes

- **Robotiq 2F-140 grip force** — applied `fix_robotiq_grip_force` to both arms. Kills the menagerie position-actuator bug where grip force → 0 at full close. (#190)

- **E-Stop persistence** — `clear_abort()` no longer called automatically in primitives; user must explicitly release. Per-arm abort separate from global E-Stop. (#186)

- **Object visibility on reset** — move all freejoints to hide position; fix inactive objects not disappearing after recycle in kinematic mode. (#148)

- **Violent motion after reset** — fixed by syncing controller targets. (#d20fa48)

- **Pickup failure detection** — distinguish plan vs grasp failure, use `plan_failure_reason` from blackboard, surface in diagnostics and LLM context. (#116-#121)

- **Chat panel fixes** — Enter-to-send removed (Viser fires per keystroke), Send button only, scrollable history, light theme, markdown rendering. (#139, #140)

- **TSR generation** — fix non-upright objects (shift along local Z, not world Z), fix container drop orientation, fix grasp offset using site frame. (#110)

- **Reset scene** — use demo `spawn_count`, support custom objects, restore fixtures to original positions. (#114)

### Diagnostics

- **Gripper validation** — `scripts/validate_2f140.py` runs mj_manipulator's collision sweep on the geodude_assets 2F-140. (#191)

- **PD gain tuning** — `scripts/tune_ur5e_gains.py` headless harness for the UR5e. (#b8d94cd)

### Breaking changes

- `robot.clear_abort()` no longer called automatically in primitives — user must explicitly release E-Stop.
- `robot.left_arm` / `robot.left_base` removed; use `robot.left` unified scope.
- Geodude BT recovery subtree removed; recovery handled in primitives layer.
- `_find_scene_objects` replaced with `robot.find_objects()`.
- `GenerateDropZone` alias removed; use `GeneratePlaceTSRs`.

### Internal

- 140 tests (was 74 in v2.0.0)
- Open-source prep: MIT relicense, SPDX headers, issue/PR templates (#153)
- `pyproject.toml` version corrected: was `0.1.0`, now `3.0.0`
- `__init__.py` `__version__` corrected: was `0.2.0`, now `3.0.0`

### Known limitations

- Chat panel Enter-to-send doesn't work due to Viser firing `on_update` per keystroke (#140). Use the Send button.
- Browser panels (BT viz, planning diagnostics, scene state, drag-to-place) are scoped for v3.1 (#134-#138).
- HardwareContext for real UR5e + Robotiq is scoped separately (#91).
