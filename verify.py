"""Check the archived observations with Python 3.9+. No inference or network."""
import argparse
import contextlib
import hashlib
import io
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


def journal(folder, length):
    path = E / folder / "turns.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    check(len(rows) == length, folder + " length")
    for i, row in enumerate(rows, 1):
        check(row["turn"] == i, folder + " tick order")
        check(set(row["sha256"]) == {"ram", "state", "frame", "console", "disk"}, "state hashes")
        if i > 1:
            check(rows[i-2]["sha256"]["frame"] == row["before"], f"{folder} frame at {i}")
    return rows


def compare_pair(seed, base, hybrid, alone, mixed):
    a = journal(base, alone["matched_ticks"])
    b = journal(hybrid, mixed["matched_ticks"])
    # The first visual-only recording predates the explicit source and sampled fields.
    check(all(r.get("source", "trained visual head") == "trained visual head" and
              r.get("sampled", r["key"]) == r["key"] for r in a), "specialist controls")
    thresholds = iter([49, 201, 351, 501])
    threshold = next(thresholds)
    gates = []
    for r in b:
        due = threshold is not None and r["turn"] >= threshold and r["sampled"] in ("a", "d")
        if due:
            check(r["source"] == "native Qwen 4 screenshot" and r["key"] in ("a", "d", "w"), "handoff")
            gates.append((r["turn"], r["sampled"], r["key"]))
            threshold = next(thresholds, None)
        else:
            check(r["source"] == "trained visual head" and r["key"] == r["sampled"], "unexpected override")
    check(len(gates) == 4, "handoff count")
    first = next((x["turn"] for x, y in zip(a, b) if x["key"] != y["key"]), None)
    check(first == {20: 501, 23: 202, 27: 49}[seed], "first different action")
    for x, y in zip(a[:first-1], b[:first-1]):
        check(x["before"] == y["before"] and x["sha256"] == y["sha256"], "different prefix")
    x, y = a[first-1], b[first-1]
    check(x["before"] == y["before"] and x["scores"] == y["scores"], "different decision inputs")
    check(x["key"] == y["sampled"] and x["sha256"] != y["sha256"], "first override")
    check(first == next(t for t, sampled, accepted in gates if sampled != accepted), "wrong gate")
    names = {"w": "forward", "a": "left", "d": "right"}
    return dict(seed=seed, matched_prefix=first-1, first_difference=first,
                specialist=names[x["key"]], qwen=names[y["key"]],
                specialist_exit=alone["first_intermission"], hybrid_exit=mixed["first_intermission"],
                hybrid_first_death=mixed["first_death"], handoff_ticks=[t for t, _, _ in gates],
                agreements=sum(u == v for _, u, v in gates))


def steering():
    screen = read("steering/sampling-audit")
    check([r["seed"] for r in screen] == list(range(36)), "seed list")
    wins = {r["seed"]: r["first_intermission"] for r in screen if r["first_intermission"] is not None}
    check(wins == {20: 645, 23: 693, 27: 736}, "sampled finishes")
    pairs = []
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
        pairs.append(compare_pair(seed, base, hybrid, alone, mixed))
    check(read("steering/frozen-seed20/run")["frozen_frame"] is True and
          read("steering/frozen-seed20/oracle")["first_intermission"] is None, "frozen control")

    reply = read("steering/hybrid-seed20/steer-501-response")["choices"][0]["message"]
    check(reply["content"] == pairs[0]["qwen"].upper() == "FORWARD", "Qwen at 501")
    check(pairs[0]["specialist"] == "left" and pairs[0]["hybrid_first_death"] == 804, "seed 20")
    print("Steering 3/36 finishes. No finishes with handoffs on the three selected seeds.")
    for row in pairs:
        print("Seed {seed}  First difference at {first_difference}, {specialist} vs {qwen}. "
              "Exit {specialist_exit} vs first death {hybrid_first_death}.".format(**row))
    return dict(screened=len(screen), finished=len(wins), selection="specialist winners only", pairs=pairs)


def level_history():
    def rows(name):
        return [json.loads(line) for line in (E / (name + ".jsonl")).read_text().splitlines()]

    personal = read("qwen38/personal-grades")
    check(personal["exact"]["first_intermission"] == personal["tape-exact"]["first_intermission"] == 824,
          "original save control")
    check(all(personal[name]["first_intermission"] is None for name in ("fire", "three")), "early perturbations")
    summary, cert = read("qwen38/summary"), read("qwen38/certificate")
    creation, finish, interrupt = (rows("qwen38/" + x) for x in ("create", "finish", "interrupt"))
    check(sum(r.get("event") == "opening" for r in creation) == cert["cold"]["intervals"] == 84, "boot and opening")
    manual = [r["action"] for r in creation if r.get("authority") == "human"]
    check(manual == ["back", "back", "right", "right", "forward", "forward", "left"], "release inputs")
    check(creation[-1]["output_frame"] == finish[0]["frame"] == interrupt[0]["frame"], "restored screen")
    check(finish[0]["mode"] == interrupt[0]["mode"] == "resume", "resume")
    check([r["authority"] for r in interrupt[1:]] == ["QwenAuto"] * 3 + ["human"], "early takeover")
    auto, stop, handback = finish[1:-2], finish[-2], finish[-1]
    check(len(auto) == summary["finish"]["auto"] == 722 and summary["finish"]["gs"] == 1, "dense exit")
    check(stop["event"] == "auto_stop" and stop["skill"] == "visual-exit" and stop["turn"] == 722, "visual exit")
    check(handback["authority"] == "human" and handback["action"] == "right" and handback["turn"] == 723,
          "dense handback")
    check(auto[-1]["output_frame"] == stop["input_frame"] == handback["input_frame"], "exit frame")
    progress = read("qwen38/grades")["progress"]
    wins = {k: v["atlas-expanded"][2] for k, v in progress.items() if v["atlas-expanded"][1] == 1}
    check(len(progress) == 10 and wins == {"f": 738, "df": 736, "ssddwwa": 722}, "ten-start screen")
    controls = read("qwen38/ablations")
    check(set(controls) == set(wins) and all(not controls[k][arm]["intermission"]
          for k in wins for arm in ("frozen", "tape")), "3.8 visual controls")

    transferred = rows("assisted/transferred")
    check(len(transferred) == 723, "transferred length")
    key = {"forward": "w", "right": "d", "left": "a", "use": "e", "wait": "."}
    frame = finish[0]["frame"]
    for t, (a, b) in enumerate(zip(auto + [handback], transferred), 1):
        check(a["turn"] == b["turn"] == t and key[a["action"]] == b["key"], f"transfer key {t}")
        check(a["input_frame"] == frame and a["output_frame"] == b["after"]["frame"], f"transfer frame {t}")
        if t <= 722:
            check(a["authority"] == "QwenAuto" and a["policy"]["skill"] == "compiled-navigation", "3.8 policy")
        frame = a["output_frame"]
    check(read("assisted/transfer-check")["transferred_exact_keys_and_frames"] == len(auto), "port receipt")

    card = read("exit-switch/run")["card_sha256"]
    pilots = {}
    for name in ("paired-views", "raw-keys", "self-notes", "fresh-views"):
        path = "native/steering/" + name
        config, result = read(path + "-run"), read(path)
        check(config["card_sha256"] == card and config["mode"] == "live-screen", name + " card")
        check(result["first_intermission"] is None and result["final_gamestate"] == 0, name + " outcome")
        pilots[name] = result["matched_ticks"]
    check(sum(pilots.values()) == 6135, "native ticks")

    switches = rows("exit-switch/turns")
    check(len(switches) == 722 and switches[0]["before"] == finish[0]["frame"], "switch start")
    check(sum(r["sha256"]["ram"] != t["after"]["ram"] for r, t in zip(switches, transferred)) == 149,
          "switch state differences")
    choices = {r["turn"]: r["choice"] for r in switches if r["source"] == "Qwen 4 independent visual key"}
    check(choices == {574: "WAIT", 620: "USE", 668: "USE", 715: "USE", 721: "USE"}, "model decisions")
    check(sum(r["source"] == "compiled navigator" for r in switches) == 717, "navigator decisions")
    check([r["turn"] for r, t in zip(switches, transferred) if r["key"] != t["key"]] == [574], "switch difference")
    check(all(r["turn"] == i and r["sha256"]["frame"] == transferred[i-1]["after"]["frame"]
              for i, r in enumerate(switches, 1)), "switch frames")
    check(read("exit-switch/key-720-response")["choices"][0]["message"]["content"] == "USE"
          and switches[720]["key"] == "e", "exit decision")
    oracle = read("exit-switch/oracle")
    check(oracle["omitted_use_tick"] == 721 and oracle["first_intermission"] == 722 and
          oracle["without_last_use_gamestate_at_original_finish"] == 0, "exit switch control")

    package = read("qwen38/package-audit")
    check(package["identity"] == finish[0]["identity"]["checkpoint"], "shared checkpoint")
    doc = package["document"]
    check(doc["added"] == 9 and doc["correct_revisits"] == doc["revisits"] == 16, "3.8 documents")
    probes = doc["probes"]
    check([len(probes[k]["keys"]) for k in ("same-memory", "same-blank", "changed-memory", "changed-blank")]
          == [2, 3, 4, 4] and all(v["advances"] == 2 for v in probes.values()), "remapped control")
    suite = read("assisted/module-verification")["documents"]
    pages, revisits = sum(v["entries"] for v in suite.values()), sum(v["correct"] for v in suite.values())
    check(len(suite) == 5 and (pages, revisits) == (45, 87), "4 document suite")
    print("Qwen 3.8 Original save 824. Expanded controller 3/10 starts. Release exit 722, manual Right 723.")
    print("Port     All 723 keys and frames match the original. Qwen 4 alone finished 0/4 in run 007.")
    print("Switch   717 navigator inputs + 5 Qwen 4 choices. Removing USE at 721 prevented the exit at 722.")
    print("Memory   3.8 indexed 9 pages with 16 correct revisits. Qwen 4 indexed 45 with 87 correct revisits.")
    return dict(qwen38=dict(original_save=personal["exact"]["steps"], starts=len(progress),
                            finishes=wins, automatic=len(auto), stop=stop["turn"], handback=handback["turn"]),
                port=dict(matched_keys_and_frames=len(transferred), native_run_007_ticks=pilots,
                          native_run_007_finishes=0, switch_pilot_choices=choices,
                          switch_pilot_exit=oracle["first_intermission"]),
                documents=dict(qwen38_revisits=doc["correct_revisits"], qwen4_pages=pages, qwen4_revisits=revisits))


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


def verify():
    manifest = (ROOT / "SHA256SUMS").read_text().splitlines()
    paths = set()
    for line in manifest:
        digest, name = line.split("  ", 1)
        check(name not in paths and name.startswith("evidence/") and ".." not in Path(name).parts, name)
        paths.add(name)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    check(paths == {p.relative_to(ROOT).as_posix() for p in E.rglob("*")
                    if p.is_file() and not p.name.startswith(".")}, "evidence manifest coverage")
    guest()
    crossing()
    history = level_history()
    assisted()
    results = steering()
    door_frame()
    return dict(status="passed", scope="archive consistency only", evidence_files=len(paths), history=history, steering=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print a machine-readable archive report")
    if parser.parse_args().json:
        with contextlib.redirect_stdout(io.StringIO()):
            report = verify()
        print(json.dumps(report, indent=2))
    else:
        verify()
