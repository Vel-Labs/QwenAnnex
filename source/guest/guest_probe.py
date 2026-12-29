"""Prepare, run, and compare a real QwenOS guest frame with local CPU backends."""

import argparse
import json
import struct
import sys
from pathlib import Path

from elftools.elf.elffile import ELFFile
from PIL import Image

from harness import EvidenceError, journal, persist_frame, sha256, write_json

ROOT = Path(__file__).resolve().parent
QWENOS = ROOT / ".deps" / "qwen-os"
QWENPUTER = ROOT / ".deps" / "qwenputer" / "experimental" / "riscv"
FB_ADDRESS = 0x270
FB_SIZE = 32 * 24
WIDTH, HEIGHT = 320, 240
CPU_BACKEND = "qwenputer_reference_cpu"


def symbols(path: Path) -> dict[str, int]:
    with path.open("rb") as stream:
        elf = ELFFile(stream)
        return {symbol.name: symbol["st_value"]
                for symbol in elf.get_section_by_name(".symtab").iter_symbols()}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return sha256(path.read_bytes())


def ram_bytes(words) -> bytes:
    return struct.pack(f"<{len(words)}I", *words)


def machine_and_device(elf_path: Path, disk_path: Path, kernel_path: Path):
    for source in (str(QWENPUTER), str(QWENOS / "tools")):
        if source not in sys.path:
            sys.path.insert(0, source)
    from chipformer.rv import elf, ref
    from upstream_ref import ReferenceDiskDevice

    machine = ref.Machine.from_program(elf.program(elf_path))
    kernel_symbols = symbols(kernel_path)
    if kernel_symbols["qos_framebuffer"] != FB_ADDRESS:
        raise EvidenceError("The kernel disagrees with the expected framebuffer address.")
    return machine, ReferenceDiskDevice(machine, kernel_symbols["qos_disk_mailbox"],
                                        disk_path.read_bytes())


def execute(machine, device, max_instructions, stop_pc=None):
    end = machine.steps + max_instructions
    while not machine.halted and machine.steps < end:
        if machine.pc == stop_pc:
            return
        machine.record()
        device.tick()
    if machine.fault is not None:
        raise EvidenceError(f"Guest fault {machine.fault} at instruction {machine.steps}.")
    if stop_pc is not None or not machine.halted or machine.exit_code != 0:
        raise EvidenceError(f"Guest missed its completion boundary at PC {machine.pc:#x}.")


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=False)
    app_symbols = symbols(args.app_elf)
    stop_pc = app_symbols["qwen_probe_before_render"]
    machine, device = machine_and_device(args.guest_elf, args.disk, args.kernel_elf)
    execute(machine, device, args.max_instructions, stop_pc)
    ram = ram_bytes(machine.ram)
    persist_frame(args.output / "pre-render.ram", ram)
    state = {
        "schema": "qwenos-pre-render/v2",
        "guest_elf_sha256": digest(args.guest_elf),
        "kernel_elf_sha256": digest(args.kernel_elf),
        "app_elf_sha256": digest(args.app_elf),
        "disk_sha256": digest(args.disk),
        "ram_sha256": sha256(ram),
        "pc": machine.pc,
        "end_pc": app_symbols["qwen_probe_after_render"],
        "anchor": machine.anchor,
        "n": machine.n,
        "registers": machine.x,
        "digits": machine.bn,
        "steps": machine.steps,
        "disk_request": device.last_request,
        "prior_disk_reads": len(device.reads),
        "framebuffer_address": FB_ADDRESS,
        "framebuffer_bytes": FB_SIZE,
    }
    write_json(args.output / "snapshot.json", state)
    print(json.dumps({"snapshot_pc": hex(machine.pc), "steps": machine.steps,
                      "prior_disk_reads": len(device.reads)}))


def restore(args):
    snapshot_path = args.snapshot / "snapshot.json"
    state = read_json(snapshot_path)
    ram = (args.snapshot / "pre-render.ram").read_bytes()
    for path, key in ((args.guest_elf, "guest_elf_sha256"), (args.kernel_elf, "kernel_elf_sha256"),
                      (args.app_elf, "app_elf_sha256"), (args.disk, "disk_sha256")):
        if digest(path) != state[key]:
            raise EvidenceError(f"The snapshot does not bind the selected {path.name}.")
    machine, device = machine_and_device(args.guest_elf, args.disk, args.kernel_elf)
    if len(ram) != 4 * len(machine.ram) or sha256(ram) != state["ram_sha256"]:
        raise EvidenceError("The pre-render RAM image is inconsistent.")
    app_symbols = symbols(args.app_elf)
    if (state["schema"] != "qwenos-pre-render/v2"
            or app_symbols["qwen_probe_before_render"] != state["pc"]
            or app_symbols["qwen_probe_after_render"] != state["end_pc"]
            or state["framebuffer_address"] != FB_ADDRESS or state["framebuffer_bytes"] != FB_SIZE):
        raise EvidenceError("The snapshot does not point to the guest pre-render hook.")
    original = bytearray(ram)
    original[FB_ADDRESS:FB_ADDRESS + FB_SIZE] = bytes([args.sentinel]) * FB_SIZE
    machine.ram[:] = struct.unpack(f"<{len(machine.ram)}I", original)
    machine.x[:] = state["registers"]
    machine.anchor, machine.n = state["anchor"], state["n"]
    machine.bn = state["digits"]
    machine.steps = state["steps"]
    device.last_request = state["disk_request"]
    if machine.pc != state["pc"] or machine.out:
        raise EvidenceError("The restored producer must begin at the hook with an empty output stream.")
    return machine, device, digest(snapshot_path)


def produce(args):
    args.output.mkdir(parents=True, exist_ok=False)
    machine, device, snapshot_sha = restore(args)
    first_instruction = machine.steps
    end_pc = symbols(args.app_elf)["qwen_probe_after_render"]
    with (args.output / "events.jsonl").open("x", encoding="utf-8") as events:
        journal(events, "producer_started", snapshot_sha256=snapshot_sha,
                renderer=CPU_BACKEND, sentinel=args.sentinel)
        try:
            execute(machine, device, args.max_instructions, end_pc)
            console = bytes(machine.out)
            indexed, palette = decode(console)
            framebuffer = ram_bytes(machine.ram)[FB_ADDRESS:FB_ADDRESS + FB_SIZE]
            if framebuffer != sampled_framebuffer(indexed):
                raise EvidenceError("RAM framebuffer does not match the guest LCD frame at frame end.")
            persist_frame(args.output / "guest-console.bin", console)
            persist_frame(args.output / "frame-indexed.bin", indexed)
            persist_frame(args.output / "guest-framebuffer.bin", framebuffer)
            seal = {
                "backend": CPU_BACKEND,
                "snapshot_sha256": snapshot_sha,
                "sentinel": args.sentinel,
                "framebuffer_before_sha256": sha256(bytes([args.sentinel]) * FB_SIZE),
                "console_sha256": sha256(console),
                "indexed_sha256": sha256(indexed),
                "framebuffer_sha256": sha256(framebuffer),
                "palette": palette,
                "frame_end_pc": hex(machine.pc),
                "instruction_count": machine.steps - first_instruction,
                "disk_reads": len(device.reads),
                "colab_compute_units": 0,
            }
            if seal["framebuffer_before_sha256"] == seal["framebuffer_sha256"]:
                raise EvidenceError("The guest left the sentinel framebuffer unchanged.")
            write_json(args.output / "sealed.json", seal)
            journal(events, "producer_finished", seal_sha256=digest(args.output / "sealed.json"))
            print(json.dumps(seal))
        except BaseException as error:
            journal(events, "producer_aborted", error=type(error).__name__)
            raise


def circuit_check(args):
    """Load the frozen guest into the circuit and compare a freely generated prefix."""
    args.output.mkdir(parents=True, exist_ok=False)
    proposal = read_json(ROOT / "configs" / "colab-preliminary.json")
    target_model = proposal["two_instance_door_stage"]
    config_sha = digest(args.model_config)
    if config_sha != target_model["local_actor_config_sha256"]:
        raise EvidenceError("The config is different from the pinned Qwen target.")
    config = read_json(args.model_config)["text_config"]
    machine, _, snapshot_sha = restore(args)

    from chipformer.q35 import ir
    from chipformer.rv import core, spec

    if (config["linear_key_head_dim"], config["linear_value_head_dim"]) != (ir.HD, ir.HD):
        raise EvidenceError("The Qwen target uses incompatible DeltaNet head dimensions.")
    target = ir.Target(config["linear_num_key_heads"], config["linear_num_value_heads"],
                       config["intermediate_size"])
    circuit = core.build(target)
    core.snapshot(circuit, machine)
    carry = {}
    tokens = [spec.tok("GO")]
    count = 24
    for _ in range(count):
        residual = ir.evaluate(circuit, tokens[-1:], check=True, carry=carry)
        next_token = core.predictions(circuit, residual)[0]
        if not 0 <= next_token < spec.VOCAB:
            raise EvidenceError("The circuit predicted an invalid guest token.")
        tokens.append(next_token)
    seal_path = args.output / "circuit-prefix.json"
    persist_frame(seal_path, (json.dumps({
        "backend": "qwenputer_circuit_ir_cpu", "target": target_model["local_actor_checkpoint"],
        "target_revision": target_model["local_actor_revision"], "target_config_sha256": config_sha,
        "snapshot_sha256": snapshot_sha, "sentinel": args.sentinel, "dimensions": vars(target),
        "circuit": circuit.stats(), "tokens": [spec.name(token) for token in tokens],
    }, indent=2) + "\n").encode())

    reference, device, _ = restore(args)
    expected = [spec.tok("GO")]
    while len(expected) < len(tokens) and not reference.halted:
        expected.extend(reference.record())
        device.tick()
    expected = expected[:len(tokens)]
    persist_frame(args.output / "reference-prefix.json",
                  (json.dumps([spec.name(token) for token in expected], indent=2) + "\n").encode())
    if tokens != expected:
        raise EvidenceError("The circuit's generated guest tokens differ from the CPU reference.")
    result = {"status": "verified_target_shaped_circuit_prefix", "exact_next_tokens": count,
              "circuit_prefix_sha256": digest(seal_path), "model_weights_loaded": False,
              "colab_compute_units": 0}
    write_json(args.output / "comparison.json", result)
    print(json.dumps(result))


def decode(console: bytes) -> tuple[bytes, int]:
    """Decode one uncompressed QwenOS LCD stream with a complete canvas."""
    index = 0
    canvas = bytearray(WIDTH * HEIGHT)
    covered = bytearray(WIDTH * HEIGHT)
    window = None
    palette = frame_palette = None
    completed = False

    def take(size: int) -> bytes:
        nonlocal index
        part = console[index:index + size]
        if len(part) != size:
            raise EvidenceError("Truncated LCD frame packet.")
        index += size
        return part

    while index < len(console):
        if take(1) != b"\x01":
            continue
        if completed:
            raise EvidenceError("Unexpected display packet after the one-frame boundary.")
        packet = take(1)
        if packet == b"P":
            palette = take(1)[0]
            if palette >= 14:
                raise EvidenceError("Unknown PLAYPAL entry.")
        elif packet == b"W":
            x0, x1, y0, y1, flags = struct.unpack("<5H", take(10))
            if not (0 <= x0 <= x1 < WIDTH and 0 <= y0 <= y1 < HEIGHT) or flags & 0x100:
                raise EvidenceError("Invalid or compact LCD window.")
            window = (x0, x1, y0, y1)
            column = x0
        elif packet == b"D":
            count, = struct.unpack("<H", take(2))
            data = take(count)
            if window is None or palette is None:
                raise EvidenceError("LCD data has no window or palette.")
            if frame_palette is None:
                frame_palette = palette
            if frame_palette != palette:
                raise EvidenceError("Palette changed within the one-frame capture.")
            x0, x1, y0, y1 = window
            height = y1 - y0 + 1
            if not count or count % height:
                raise EvidenceError("LCD data is not a whole number of columns.")
            for offset in range(0, count, height):
                for row in range(height):
                    pixel = (y0 + row) * WIDTH + column
                    canvas[pixel] = data[offset + row]
                    covered[pixel] = 1
                column = x0 if column == x1 else column + 1
        elif packet == b"E":
            take(2)
            completed = True
        else:
            raise EvidenceError(f"Unknown LCD packet type {packet!r}.")

    if not completed or frame_palette is None or not all(covered):
        raise EvidenceError(f"The guest did not emit a complete frame ({sum(covered)} pixels covered).")
    return bytes(canvas), frame_palette


def sampled_framebuffer(indexed: bytes) -> bytes:
    # QwenOS qlcd.c records the pixel at the center of each 10x10 cell.
    return bytes(indexed[y * WIDTH + x]
                 for y in range(5, HEIGHT, 10) for x in range(5, WIDTH, 10))


def palette_rgb(wad: Path, number: int) -> bytes:
    data = wad.read_bytes()
    count, offset = struct.unpack_from("<II", data, 4)
    for index in range(count):
        start, size, name = struct.unpack_from("<II8s", data, offset + index * 16)
        if name.rstrip(b"\0") == b"PLAYPAL" and size >= (number + 1) * 768:
            return data[start + number * 768:start + (number + 1) * 768]
    raise EvidenceError("The WAD does not contain the requested palette.")


def verify(args):
    if len(args.producers) != 2:
        raise EvidenceError("Exactly two distinct sentinel runs are required.")
    seal_info = []
    frames = []
    low_res = []
    snapshot_path = args.snapshot / "snapshot.json"
    snapshot = read_json(snapshot_path)
    snapshot_sha = digest(snapshot_path)
    if (snapshot["schema"] != "qwenos-pre-render/v2"
            or digest(args.snapshot / "pre-render.ram") != snapshot["ram_sha256"]):
        raise EvidenceError("Verification requires an intact frozen snapshot.")
    wad_sha = digest(args.wad)
    if wad_sha != read_json(ROOT / "configs" / "native-door.json")["wad_sha256"]:
        raise EvidenceError("The display palette must come from the pinned Freedoom WAD.")
    for root in args.producers:
        seal_path = root / "sealed.json"
        seal = read_json(seal_path)
        sentinel = seal["sentinel"]
        if (seal["backend"] != CPU_BACKEND or seal["snapshot_sha256"] != snapshot_sha
                or seal["frame_end_pc"] != hex(snapshot["end_pc"])
                or type(sentinel) is not int or not 0 <= sentinel < 256
                or seal["framebuffer_before_sha256"] != sha256(bytes([sentinel]) * FB_SIZE)):
            raise EvidenceError("The local producer or framebuffer sentinel was relabeled.")
        event_rows = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
        if (len(event_rows) != 2 or event_rows[0]["event"] != "producer_started"
                or event_rows[0]["snapshot_sha256"] != seal["snapshot_sha256"]
                or event_rows[0]["renderer"] != seal["backend"]
                or event_rows[0]["sentinel"] != seal["sentinel"]
                or event_rows[1] != {"event": "producer_finished", "seal_sha256": digest(seal_path)}):
            raise EvidenceError("The producer did not seal a matching completion event.")
        console = (root / "guest-console.bin").read_bytes()
        frame = (root / "frame-indexed.bin").read_bytes()
        framebuffer = (root / "guest-framebuffer.bin").read_bytes()
        if (sha256(console) != seal["console_sha256"] or sha256(frame) != seal["indexed_sha256"]
                or len(framebuffer) != FB_SIZE or sha256(framebuffer) != seal["framebuffer_sha256"]
                or decode(console) != (frame, seal["palette"])):
            raise EvidenceError("A producer file disagrees with its seal or decoded frame.")
        if framebuffer != sampled_framebuffer(frame):
            raise EvidenceError("A RAM framebuffer disagrees with the sampled guest LCD pixels.")
        seal_info.append(seal)
        frames.append((frame, seal["palette"]))
        low_res.append(framebuffer)
    first, second = seal_info
    if first["snapshot_sha256"] != second["snapshot_sha256"] or first["sentinel"] == second["sentinel"]:
        raise EvidenceError("The runs must use the same snapshot and distinct sentinels.")
    if (frames[0] != frames[1] or low_res[0] != low_res[1]
            or any(seal["framebuffer_sha256"] == seal["framebuffer_before_sha256"] for seal in seal_info)):
        raise EvidenceError("The rendered result depends on the initial framebuffer sentinel.")

    oracle_frame = decode(args.oracle_console.read_bytes())
    oracle_ram = args.oracle_ram.read_bytes()
    if len(oracle_ram) != len((args.snapshot / "pre-render.ram").read_bytes()):
        raise EvidenceError("The independent emulator returned an invalid RAM extent.")
    oracle_fb = oracle_ram[FB_ADDRESS:FB_ADDRESS + FB_SIZE]
    if frames[0] != oracle_frame or low_res[0] != oracle_fb:
        raise EvidenceError("The guest frame differs from the independent emulator result.")
    indexed, palette = frames[0]
    rgb = Image.frombytes("P", (WIDTH, HEIGHT), indexed)
    rgb.putpalette(palette_rgb(args.wad, palette))
    png_path = args.output / "verified-frame.png"
    with png_path.open("xb") as stream:
        rgb.convert("RGB").save(stream, format="PNG")
    result = {"status": "verified_local_cpu_guest", "width": WIDTH, "height": HEIGHT,
              "indexed_sha256": sha256(indexed), "palette": palette,
              "png_sha256": digest(png_path), "wad_sha256": wad_sha, "snapshot_sha256": snapshot_sha,
              "framebuffer_sha256": sha256(low_res[0]), "matched_sampled_ram_bytes": FB_SIZE,
              "oracle_console_sha256": digest(args.oracle_console),
              "oracle_ram_sha256": digest(args.oracle_ram),
              "check": "two different framebuffer sentinels and an independent emulator",
              "colab_compute_units": 0}
    write_json(args.output / "comparison.json", result)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "produce", "circuit-check"):
        entry = sub.add_parser(command)
        for name in ("guest_elf", "kernel_elf", "app_elf", "disk", "output"):
            entry.add_argument(name, type=Path)
        if command in ("prepare", "produce"):
            entry.add_argument("--max-instructions", default=25_000_000, type=int)
        if command in ("produce", "circuit-check"):
            entry.add_argument("--snapshot", required=True, type=Path)
            entry.add_argument("--sentinel", required=True, choices=range(256), type=int,
                               metavar="BYTE")
        if command == "circuit-check":
            entry.add_argument("--model-config", required=True, type=Path)
    entry = sub.add_parser("verify")
    entry.add_argument("oracle_console", type=Path)
    entry.add_argument("oracle_ram", type=Path)
    entry.add_argument("wad", type=Path)
    entry.add_argument("output", type=Path)
    entry.add_argument("producers", nargs=2, type=Path)
    entry.add_argument("--snapshot", required=True, type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "produce": produce, "circuit-check": circuit_check,
     "verify": verify}[args.command](args)


if __name__ == "__main__":
    main()
