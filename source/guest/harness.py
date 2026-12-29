"""Record and verify the paused-game observation, decision, action loop."""

import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Protocol

from PIL import Image


@dataclass(frozen=True)
class Observation:
    state: dict
    width: int
    height: int
    rgb: bytes


@dataclass(frozen=True)
class PolicyInput:
    frame_png: bytes
    objective: str
    actions: tuple[str, ...]
    history: tuple[str, ...]


class Engine(Protocol):
    def observe(self) -> Observation: ...
    def advance(self, action: str, tics: int) -> None: ...


class EvidenceError(ValueError):
    """A run or its artifacts disagree with the recording contract."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def state_digest(state: dict) -> str:
    return sha256(json.dumps(state, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode())


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def journal(stream, event: str, **fields) -> None:
    stream.write(json.dumps({"event": event, **fields}, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def persist_frame(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def save_observation(root: Path, index: int, observation: Observation) -> tuple[dict, bytes]:
    rgb_path = f"frames/{index:03d}.rgb"
    png_path = f"frames/{index:03d}.png"
    image = Image.frombytes("RGB", (observation.width, observation.height), observation.rgb)
    encoded = io.BytesIO()
    image.save(encoded, format="PNG")
    png = encoded.getvalue()
    persist_frame(root / rgb_path, observation.rgb)
    persist_frame(root / png_path, png)
    return {
        "state": observation.state,
        "state_sha256": state_digest(observation.state),
        "frame": {
            "rgb_path": rgb_path,
            "rgb_sha256": sha256(observation.rgb),
            "png_path": png_path,
            "png_sha256": sha256(png),
            "width": observation.width,
            "height": observation.height,
        },
    }, png


def door_opened(state: dict, door: dict) -> bool:
    return state["door_ceiling"] > door["closed_ceiling"]


def door_crossed(state: dict, door: dict) -> bool:
    return (state["x"] >= door["crossing_x"]
            and door["crossing_y"][0] <= state["y"] <= door["crossing_y"][1]
            and state["door_ceiling"] - state["door_floor"] >= door["passable_height"])


def run_loop(engine: Engine, policy, config: dict, root: Path) -> dict:
    with (root / "events.jsonl").open("x", encoding="utf-8") as events:
        journal(events, "run_started", schema="door-events/v1")
        return record_loop(engine, policy, config, root, events)


def record_loop(engine: Engine, policy, config: dict, root: Path, events) -> dict:
    """Pass just the image, objective, action menu, and history to the player."""
    elapsed = perf_counter_ns()
    history = []
    actions = tuple(config["actions"])
    tics = config["tics_per_action"]
    door = config["door"]
    observed_at = perf_counter_ns()
    try:
        before, png = save_observation(root, 0, engine.observe())
        write_json(root / "initial.json", before)
    except BaseException as error:
        journal(events, "run_aborted", phase="initial_observation",
                action_state="not_dispatched", error=type(error).__name__)
        raise
    observation_ns = perf_counter_ns() - observed_at
    journal(events, "initial_observation", observation=before)
    opened_at = None
    crossed_at = None
    with (root / "steps.jsonl").open("x", encoding="utf-8") as trace:
        for index in range(config["max_decisions"]):
            step_start = perf_counter_ns()
            observed = PolicyInput(png, config["objective"], actions, tuple(history))
            step = {
                "index": index,
                "before": before,
                "policy_input": {
                    "png_sha256": sha256(observed.frame_png),
                    "objective": observed.objective,
                    "actions": list(observed.actions),
                    "history": list(observed.history),
                },
            }
            journal(events, "policy_request", index=index, request=step["policy_input"])
            decision_at = perf_counter_ns()
            try:
                decision = policy(observed)
            except BaseException as error:
                journal(events, "run_aborted", index=index, phase="policy",
                        action_state="not_dispatched", error=type(error).__name__)
                raise
            decision_ns = perf_counter_ns() - decision_at
            raw = decision if type(decision) is str else None
            journal(events, "policy_response", index=index, response=raw,
                    response_type=type(decision).__name__)
            step.update(decision=raw, decision_ns=decision_ns)
            if type(decision) is not str or decision not in actions:
                step["status"] = "rejected_action"
                trace.write(json.dumps(step, allow_nan=False) + "\n")
                trace.flush()
                journal(events, "run_aborted", index=index, phase="action_validation",
                        action_state="not_dispatched", error="EvidenceError")
                raise EvidenceError("Policy returned an action outside the configured menu.")

            journal(events, "action_requested", index=index, decision=decision, tics=tics)
            advance_at = perf_counter_ns()
            try:
                engine.advance(decision, tics)
            except BaseException as error:
                journal(events, "run_aborted", index=index, phase="advance",
                        action_state="unknown", error=type(error).__name__)
                raise
            advance_ns = perf_counter_ns() - advance_at
            journal(events, "action_acknowledged", index=index, decision=decision, tics=tics)
            observed_at = perf_counter_ns()
            try:
                after, next_png = save_observation(root, index + 1, engine.observe())
            except BaseException as error:
                journal(events, "run_aborted", index=index, phase="observation",
                        action_state="acknowledged", error=type(error).__name__)
                raise
            next_observation_ns = perf_counter_ns() - observed_at
            journal(events, "observation_recorded", index=index, observation=after)
            if after["state"]["tic"] != before["state"]["tic"] + tics:
                step.update(status="wrong_tic", after=after)
                trace.write(json.dumps(step, allow_nan=False) + "\n")
                trace.flush()
                journal(events, "run_aborted", index=index, phase="tic_check",
                        action_state="acknowledged", error="EvidenceError")
                raise EvidenceError("Engine advanced by a different number of tics than requested.")
            if opened_at is None and door_opened(after["state"], door):
                opened_at = after["state"]["tic"]
            if opened_at is not None and door_crossed(after["state"], door):
                crossed_at = after["state"]["tic"]
            step.update(
                status="applied", tics=tics, after=after,
                opened=opened_at is not None, crossed=crossed_at is not None,
                before_observation_and_write_ns=observation_ns, advance_ns=advance_ns,
                after_observation_and_write_ns=next_observation_ns,
                step_ns=perf_counter_ns() - step_start,
            )
            trace.write(json.dumps(step, allow_nan=False) + "\n")
            trace.flush()
            history.append(decision)
            before, png, observation_ns = after, next_png, next_observation_ns
            if crossed_at is not None:
                break

    write_json(root / "final.json", before)
    result = {
        "outcome": "pass" if crossed_at is not None else "decision_limit",
        "decisions": len(history),
        "door_opened_tic": opened_at,
        "door_crossed_tic": crossed_at,
        "wall_ns": perf_counter_ns() - elapsed,
    }
    journal(events, "run_finished", outcome=result["outcome"], decisions=len(history))
    return result


def check_observation(root: Path, index: int, observation: dict, resolution: list[int]) -> None:
    frame = observation["frame"]
    if [frame["width"], frame["height"]] != resolution:
        raise EvidenceError(f"Frame {index} has an unexpected resolution.")
    if observation["state_sha256"] != state_digest(observation["state"]):
        raise EvidenceError(f"State digest mismatch at observation {index}.")
    if frame["rgb_path"] != f"frames/{index:03d}.rgb" or frame["png_path"] != f"frames/{index:03d}.png":
        raise EvidenceError(f"Frame paths do not match observation {index}.")
    rgb = (root / frame["rgb_path"]).read_bytes()
    png = (root / frame["png_path"]).read_bytes()
    if len(rgb) != frame["width"] * frame["height"] * 3 or sha256(rgb) != frame["rgb_sha256"]:
        raise EvidenceError(f"RGB digest or size mismatch at observation {index}.")
    if sha256(png) != frame["png_sha256"]:
        raise EvidenceError(f"PNG digest mismatch at observation {index}.")
    with Image.open(io.BytesIO(png)) as image:
        if image.mode != "RGB" or list(image.size) != resolution or image.tobytes() != rgb:
            raise EvidenceError(f"Policy image differs from the raw RGB at observation {index}.")


def verify_journal(path: Path, initial: dict, steps: list[dict], result: dict) -> None:
    expected = [
        {"event": "run_started", "schema": "door-events/v1"},
        {"event": "initial_observation", "observation": initial},
    ]
    for index, step in enumerate(steps):
        action = {"index": index, "decision": step["decision"], "tics": step["tics"]}
        expected.extend((
            {"event": "policy_request", "index": index, "request": step["policy_input"]},
            {"event": "policy_response", "index": index, "response": step["decision"], "response_type": "str"},
            {"event": "action_requested", **action},
            {"event": "action_acknowledged", **action},
            {"event": "observation_recorded", "index": index, "observation": step["after"]},
        ))
    expected.append({"event": "run_finished", "outcome": result["outcome"],
                     "decisions": result["decisions"]})
    recorded = [json.loads(line) for line in path.read_text().splitlines()]
    if recorded != expected:
        raise EvidenceError("The durable event journal disagrees with the completed steps.")


def verify(root: Path) -> dict:
    """Check the recorded stream using the saved run config and artifacts."""
    config = json.loads((root / "config" / "native-door.json").read_text())
    initial = json.loads((root / "initial.json").read_text())
    final = json.loads((root / "final.json").read_text())
    result = json.loads((root / "result.json").read_text())
    steps = [json.loads(line) for line in (root / "steps.jsonl").read_text().splitlines()]
    if not 0 < len(steps) <= config["max_decisions"]:
        raise EvidenceError("Unexpected number of decisions.")
    if door_opened(initial["state"], config["door"]) or door_crossed(initial["state"], config["door"]):
        raise EvidenceError("The initial state must be in front of a closed door.")
    check_observation(root, 0, initial, config["resolution"])
    before = initial
    actions = []
    opened_at = None
    crossed_at = None
    for index, step in enumerate(steps):
        decision = step["decision"]
        if step["index"] != index or step["before"] != before:
            raise EvidenceError(f"Observation chain mismatch at step {index}.")
        if step["status"] != "applied" or decision not in config["actions"]:
            raise EvidenceError(f"Unapplied or invalid action at step {index}.")
        policy_input = step["policy_input"]
        if policy_input != {
            "png_sha256": before["frame"]["png_sha256"], "history": actions,
            "objective": config["objective"], "actions": config["actions"],
        }:
            raise EvidenceError(f"Policy input mismatch at step {index}.")
        after = step["after"]
        if (step["tics"] != config["tics_per_action"]
                or after["state"]["tic"] != before["state"]["tic"] + step["tics"]):
            raise EvidenceError(f"Tic discontinuity at step {index}.")
        check_observation(root, index + 1, after, config["resolution"])
        if opened_at is None and door_opened(after["state"], config["door"]):
            opened_at = after["state"]["tic"]
        if opened_at is not None and door_crossed(after["state"], config["door"]):
            crossed_at = after["state"]["tic"]
            if index != len(steps) - 1:
                raise EvidenceError("The trace continued after the goal was reached.")
        if step["opened"] != (opened_at is not None) or step["crossed"] != (crossed_at is not None):
            raise EvidenceError(f"Goal flags disagree with the recorded state at step {index}.")
        actions.append(decision)
        before = after

    expected = {
        "outcome": "pass" if crossed_at is not None else "decision_limit",
        "decisions": len(steps),
        "door_opened_tic": opened_at,
        "door_crossed_tic": crossed_at,
    }
    if before != final or any(result[key] != value for key, value in expected.items()):
        raise EvidenceError("The terminal observation or result disagrees with the trace.")
    if crossed_at is None and len(steps) != config["max_decisions"]:
        raise EvidenceError("The run stopped before reaching the goal or exhausting its limit.")
    event_path = root / "events.jsonl"
    if event_path.exists():
        verify_journal(event_path, initial, steps, result)
    return {"status": "verified", "frames": len(steps) + 1, **expected}
