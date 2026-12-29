"""Local model mailbox smoke test and complete firmware transport rehearsal."""

import argparse
import json
import sys
from array import array
from pathlib import Path

from checkpoint_frame import DISK_SIGNAL, FRAME_SIGNAL, serve_disk
from checkpoint_merge import digest, import_circuit
from guest_probe import FB_ADDRESS, FB_SIZE, decode, ram_bytes, restore, symbols
from harness import EvidenceError, persist_frame, sha256, write_json

MAILBOX = 0x100
DISK = b"abcNOVA123xyz"


class ReferenceRam:
    """Test double for the model's RAM. Use only when checking the reference path."""

    def __init__(self, state):
        self.ram = state.ram

    def read_words(self, address, count):
        return self.ram[address // 4:address // 4 + count]

    def write_words(self, address, words):
        self.ram[address // 4:address // 4 + len(words)] = words


def model_mailbox(args):
    import torch

    from checkpoint_model import GuestSession, load_guest_only
    from chipformer.rv import asm, ref, spec

    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    image = asm.assemble("""_start:
    sw a1, 0(a2)
    ecall
    lw a0, 20(a2)
    andi a0, a0, 255
    ecall
    addi a0, zero, 259
    ecall
    """)
    snapshot = ref.Machine.from_program(image)
    snapshot.x[10], snapshot.x[11], snapshot.x[12], snapshot.x[17] = DISK_SIGNAL, 1, MAILBOX, 1
    snapshot.ram[MAILBOX // 4:MAILBOX // 4 + 7] = [0, 3, 7, 0, 0, 0, 0xAA000000]
    decoder = load_guest_only(args.guest)
    projection_sizes = decoder.compact()
    session = GuestSession(decoder, snapshot)
    token = spec.tok("GO")
    trace = []
    reads = 0
    for _ in range(128):
        token = session.step(token)
        trace.append(spec.name(token))
        family, value = spec.family(token)
        if family == "BYTE" and value == DISK_SIGNAL:
            reads = serve_disk(session, MAILBOX, DISK, reads)
        elif family == "BYTE" and value == FRAME_SIGNAL:
            break
    persist_frame(args.output / "model-tokens.json", (json.dumps(trace) + "\n").encode())
    got = session.read_words(MAILBOX + 12, 4)
    expected = [1, 1, int.from_bytes(b"NOVA", "little"), int.from_bytes(b"123\xAA", "little")]
    if reads != 1 or trace[-3:] != ["BYTE(78)", "F0(259)", "BYTE(259)"] or got != expected:
        raise EvidenceError(f"The checkpoint's emitted byte or mailbox state was incorrect: {trace}, {got}")
    result = {"status": "verified_compiled_checkpoint_disk_round_trip", "disk_reads": reads,
              "model_emitted_byte": "N", "tokens": len(trace), "projection_sizes": projection_sizes,
              "guest_weights_sha256": decoder.metadata["weights_sha256"]}
    write_json(args.output / "comparison.json", result)
    print(json.dumps(result))


def firmware_transport(args):
    """Execute the real frame with a reference CPU and signal-driven disk transport."""
    from chipformer.rv import spec

    args.output.mkdir(parents=True, exist_ok=False)
    machine, device, snapshot_sha = restore(args)
    view = ReferenceRam(machine)
    mailbox = symbols(args.kernel_elf)["qos_disk_mailbox"]
    initial_sequence = sequence = device.last_request
    generated = array("I")
    done = False
    while not machine.halted and len(generated) < 10_000_000:
        record = machine.record()
        generated.extend(record)
        name, value = spec.family(record[-1])
        if name == "BYTE" and value == DISK_SIGNAL:
            sequence = serve_disk(view, mailbox, device.data, sequence)
        elif name == "BYTE" and value == FRAME_SIGNAL:
            done = True
            break
    if not done:
        raise EvidenceError("The reference did not reach the checkpoint's frame-end marker.")
    if sys.byteorder != "little":
        generated.byteswap()
    persist_frame(args.output / "reference-tokens.u32le", generated.tobytes())
    persist_frame(args.output / "console.bin", machine.out)
    ram = ram_bytes(machine.ram)[FB_ADDRESS:FB_ADDRESS + FB_SIZE]
    persist_frame(args.output / "framebuffer.bin", ram)
    candidate = decode(machine.out)
    oracle = decode(args.oracle_console.read_bytes())
    oracle_ram = args.oracle_ram.read_bytes()[FB_ADDRESS:FB_ADDRESS + FB_SIZE]
    if candidate != oracle or ram != oracle_ram:
        raise EvidenceError("Explicit model mailbox markers changed the reference frame.")
    result = {"status": "verified_firmware_checkpoint_transport_on_cpu_reference",
              "snapshot_sha256": snapshot_sha, "tokens_to_first_frame": len(generated),
              "disk_requests": sequence - initial_sequence, "frame_sha256": sha256(candidate[0]),
              "framebuffer_sha256": sha256(ram), "oracle_console_sha256": digest(args.oracle_console)}
    write_json(args.output / "comparison.json", result)
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    model = commands.add_parser("model")
    model.add_argument("guest", type=Path)
    model.add_argument("output", type=Path)
    ref = commands.add_parser("firmware")
    for field in ("guest_elf", "kernel_elf", "app_elf", "disk", "output",
                  "oracle_console", "oracle_ram"):
        ref.add_argument(field, type=Path)
    ref.add_argument("--snapshot", type=Path, required=True)
    ref.set_defaults(sentinel=85)
    args = parser.parse_args()
    import_circuit()
    (model_mailbox if args.action == "model" else firmware_transport)(args)


if __name__ == "__main__":
    main()
