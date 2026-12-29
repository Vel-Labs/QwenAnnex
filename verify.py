"""Check the archived observations with Python 3.9+. No inference or network."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
E = ROOT / "evidence"


def read(name):
    return json.loads((E / (name + ".json")).read_text())


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def guest():
    dense = read("dense/prefill")
    trace = read("guest/trace")
    vision = trace["primary"]["prefill"]
    check(vision["image_sha256"] == dense["input_image_sha256"], "different image")
    check(vision["cache_before"] == vision["cache_after"], "cache changed")
    for key, byte in [("primary", 42), ("changed_immediate_control", 43)]:
        run = trace[key]
        outputs = [step["output"] for step in run["steps"]]
        check(outputs == run["oracle"] == [f"F0({byte})", "F0(1)", f"BYTE({byte})"], key)
        check(run["layer_calls"] == list(range(11)) * 3, "layer order")
    check(dense["guest_tokens_across_vision"] == trace["primary"]["oracle"], "resume")
    for name in ["020", "025"]:
        expected = [t for row in read("guest/" + name + "-rv32") for t in row["tokens"]]
        check(len(expected) == 24 and ["GO"] + expected == read("guest/" + name + "-prefix"), name)
    disk = read("guest/disk-produced")
    ref = read("guest/disk-reference")
    check(disk["tokens"] == [t for row in ref["records"] for t in row["tokens"]], "disk")
    check(disk["final_mailbox"] == disk["bus"][0]["after"], "mailbox")
    check(ref["output"] == [78] and "BYTE(78)" in disk["tokens"], "disk response")
    print("Resume   Same image, same byte on both hosts. Changed input produced 43.")


def crossing():
    trace = read("crossing/trace")
    reference = read("crossing/oracle")
    calls = []
    for i in range(3):
        msg = read(f"crossing/response-{i}")["choices"][0]["message"]
        calls.append(msg["tool_calls"][0]["function"]["name"])
    check(calls == ["press_use", "wait_for_door", "walk_forward"], "tool choices")
    check([x["key"] for x in trace["decisions"]] == ["USE", "WAIT", "WALK"], "decisions")
    ticks = trace["ticks"]
    check("".join(r["key"] for r in ticks) == "e" + "."*32 + "w"*16, "input sequence")
    first = next(i for i, row in enumerate(ticks, 1) if row["depth"] > trace["depth"])
    check(first == reference["recorded"]["first_crossing"][0] == 43, "crossing")
    check(reference["without_use"]["first_crossing"] is None, "control crossed")
    print("Door     Crossed on tick 43 of 49. Removing USE prevented the crossing.")

    transfer = read("crossing/transfer-trace")
    other = read("crossing/transfer-oracle")
    starts = [t["decisions"][0]["start"] for t in (trace, transfer)]
    check([(r["x"], r["y"]) for r in starts] == [(704, 2136), (2256, 280)], "door locations")
    check(transfer["line"] == 345, "second door ID")
    check([x["key"] for x in transfer["decisions"]] == ["USE", "WAIT", "WALK"], "transfer")
    first = next(i for i, row in enumerate(transfer["ticks"], 1) if row["depth"] > transfer["depth"])
    check(first == other["recorded"]["first_crossing"][0] == 45, "second crossing")
    check(other["without_use"]["first_crossing"] is None, "second control crossed")
    opened = read("crossing/open-control")["decisions"][0]
    check(opened["start"]["height"] == 68 and opened["key"] == "USE", "open door")
    print("Transfer Second door crossed on tick 45. Qwen also chose USE at the open door.")


def steering():
    screen = read("steering/sampling-audit")
    check([r["seed"] for r in screen] == list(range(36)), "seed list")
    wins = {r["seed"]: r["first_intermission"] for r in screen if r["first_intermission"] is not None}
    check(wins == {20: 645, 23: 693, 27: 736}, "sampled finishes")
    for seed, finish in wins.items():
        base = f"steering/visual-seed{seed}/"
        hybrid = f"steering/hybrid-seed{seed}/"
        run, rerun = read(base + "run"), read(hybrid + "run")
        check(run["seed"] == rerun["seed"] == seed, "paired seed")
        for k in ("head_sha256", "card_sha256", "temperature"):
            check(run[k] == rerun[k], f"{k} changed on seed {seed}")
        alone, mixed = read(base + "oracle"), read(hybrid + "oracle")
        check(alone["first_intermission"] == alone["matched_ticks"] == finish, "finish")
        check(mixed["first_intermission"] is None and mixed["matched_ticks"] == 1150, "handoff")
    check(read("steering/frozen-seed20/run")["frozen_frame"] is True and
          read("steering/frozen-seed20/oracle")["first_intermission"] is None, "frozen control")

    def journal(mode):
        path = E / "steering" / (mode + "-seed20") / "turns.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        check(all(row["turn"] == i for i, row in enumerate(rows, 1)), "tick order")
        return rows

    a, b = journal("visual"), journal("hybrid")
    check(len(a) == 645 and len(b) == 1150, "journal lengths")
    for i in range(500):
        for key in ("before", "key", "sha256"):
            check(a[i][key] == b[i][key], f"mismatch at tick {i+1} in {key}")
        check(len(a[i]["sha256"]) == 5, "state hashes")
    gates = [(r["turn"], r["sampled"], r["key"]) for r in b if r["source"] == "native Qwen 4 screenshot"]
    check(gates == [(49, "d", "d"), (204, "d", "d"), (353, "d", "d"), (501, "a", "w")], "handoffs")
    check(a[500]["before"] == b[500]["before"] == a[499]["sha256"]["frame"], "scene at 501")
    check(a[500]["key"] == "a" and a[500]["scores"] == b[500]["scores"], "specialist at 501")
    reply = read("steering/hybrid-seed20/steer-501-response")["choices"][0]["message"]
    check(reply["content"] == "FORWARD", "Qwen at 501")
    check(read("steering/hybrid-seed20/oracle")["first_death"] == 804, "death")
    print("Steering 3/36 finishes. No finishes with handoffs on the three selected seeds.")
    print("Seed 20  First 500 keys and states agree. LEFT vs FORWARD at 501. Exit 645 vs death 804.")


def assisted():
    events = read("assisted/assisted-key-journal")["events"]
    ticks = [r for r in events if r["action"] == "tick"]
    lines = (E / "assisted/transferred.jsonl").read_text().splitlines()
    check(len(ticks) == len(lines) == read("assisted/assisted-verification")["verified_ticks"] == 723, "count")
    for i, (row, line) in enumerate(zip(ticks, lines), 1):
        ref = json.loads(line)
        check(ref["turn"] == i and row["key"] == ref["key"], f"key at {i}")
        check(row["hashes"] == ref["after"] and len(ref["after"]) == 5, f"hashes at {i}")
        check(ref["gamestate"] == int(i >= 722), f"game state at {i}")
        check(row["source"] == ("manual" if i == 723 else "transferred navigator"), f"control at {i}")
    check(events[-3]["action"] == "handback" and events[-3]["turn"] == 722, "handback")
    check(events[-2] == ticks[-1] and ticks[-1]["key"] == "d", "external key")
    native = read("native/forward-loop")
    check(native["actions"] == {"FORWARD": 38} and native["first_intermission"] is None, "stall")
    check(read("native/early-stop")["native_ticks"] == 0, "early stop")
    print("Level    722 navigator keys + 1 external key. All 723 records agree.")
    print("Failure  One model-only run stopped immediately. Another chose FORWARD 38 times.")


def door_frame():
    frame = read("doorway/frame-verified")
    check(read("doorway/choice-2-response") == read("doorway/first-choice"), "first choice")
    for name, action, clearance in [("live", "USE", 2), ("wait-control", "WAIT", 0)]:
        branch = read("doorway/" + name)
        check(branch["choice"] == action and branch["clearance"] == clearance, name)
        check(branch["tokens"] == 55083 and branch["tokens_match"] and branch["disk_match"], name)
    lcd = (E / "doorway/guest-lcd.bin").read_bytes()
    check(len(lcd) == 320*240, "display size")
    small = bytes(lcd[y*320+x] for y in range(5,240,10) for x in range(5,320,10))
    dense = read("dense/verification")["use"]
    check(hashlib.sha256(lcd).hexdigest() == dense["lcd_sha256"] == frame["lcd_sha256"], "LCD")
    check(hashlib.sha256(small).hexdigest() == dense["small_sha256"] == frame["compact_sha256"], "sample")
    outcome = read("doorway/outcome")
    check(read("doorway/counts")["use"]["frame_tokens"] == frame["tokens"] == 2759852, "frame")
    reply = read("doorway/next-response")["choices"][0]["message"]["content"]
    check(reply == outcome["choice"] == "USE" and outcome["second_tokens"] == 119545, "second input")
    check(frame["position"] == outcome["before"] == outcome["after"] and not outcome["crossed_this_tick"], "pose")
    print("Frame    Full LCD and 32 x 24 sample match the earlier run. Second USE moved 0 units.")


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    guest()
    crossing()
    assisted()
    steering()
    door_frame()
