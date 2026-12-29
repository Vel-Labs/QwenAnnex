"""Pack the pinned Qwen VLM and compiled RV32 layers into one checkpoint."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from harness import EvidenceError, write_json

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / ".deps" / "qwenputer" / "experimental" / "riscv"
TARGET = json.loads((ROOT / "configs" / "colab-preliminary.json").read_text())["two_instance_door_stage"]
BASE_ID = TARGET["local_actor_checkpoint"]
REVISION = TARGET["local_actor_revision"]
INDEX = "model.safetensors.index.json"
INDEX_SHA256 = "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df"
SHARD_MANIFEST_SHA256 = "6330e8c4094790f9842a6e96a8220c74b158aa7761553686ff07f07093395b45"
GUEST_SHARD = "rv32-guest.safetensors"
PREFIX = "model.language_model.guest."
PROCESSOR_FILES = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e",
    "chat_template.jinja": "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
    "LICENSE": "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
}


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_circuit():
    if not UPSTREAM.is_dir():
        raise EvidenceError("The pinned Qwenputer checkout is required in code/.deps/qwenputer.")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))


def target_config(base):
    config_path, index_path = base / "config.json", base / INDEX
    if digest(config_path) != TARGET["local_actor_config_sha256"] or digest(index_path) != INDEX_SHA256:
        raise EvidenceError("The base config or index differs from the pinned Qwen3.8-27B revision.")
    config = read_json(config_path)
    weights = read_json(index_path)["weight_map"]
    if (config["architectures"] != ["Qwen3_5ForConditionalGeneration"]
            or config["tie_word_embeddings"] or config["text_config"]["tie_word_embeddings"]
            or config["vision_config"]["out_hidden_size"] != config["text_config"]["hidden_size"]
            or "lm_head.weight" not in weights or not any(k.startswith("model.visual.") for k in weights)):
        raise EvidenceError("The checkpoint must have native vision and a separate output head.")
    return config


def guest_graph(config):
    import_circuit()
    from chipformer.q35.emit import Layout, allocate
    from chipformer.q35.ir import HD, Target as CircuitTarget
    from chipformer.q35.merge import pick_hidden
    from chipformer.rv import core, spec

    text = config["text_config"]
    if (text["linear_key_head_dim"], text["linear_value_head_dim"]) != (HD, HD):
        raise EvidenceError("The circuit requires matching key and value head dimensions.")
    target = CircuitTarget(text["linear_num_key_heads"], text["linear_num_value_heads"],
                           text["intermediate_size"])
    graph = core.build(target)
    keep = set(graph.keep)
    allocation = allocate(graph, None, keep, target.intermediate)
    width, ballast = pick_hidden(0, allocation.n_slots + 1)
    layout = Layout(hidden=width, m=ballast, slots=allocation.slots)
    settings = {
        "hidden_size": width,
        "layer_types": ["linear_attention"] * graph.n_layers(),
        "num_hidden_layers": graph.n_layers(),
        "vocab_size": spec.VOCAB,
        "intermediate_size": target.intermediate,
        "linear_num_key_heads": target.key_heads,
        "linear_num_value_heads": target.value_heads,
        "linear_key_head_dim": HD,
        "linear_value_head_dim": HD,
        "linear_conv_kernel_dim": text["linear_conv_kernel_dim"],
        "rms_norm_eps": text["rms_norm_eps"],
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    }
    metadata = {"schema": "qwen-rv32-guest/v1", "base_id": BASE_ID, "base_revision": REVISION,
                "decoder": settings, "code_columns": [layout.dim(d) for d in graph.keep],
                "graph_stats": graph.stats(), "ballast_dims": ballast}
    return graph, layout, allocation, metadata


def compile_guest(base, output):
    import torch
    from safetensors.torch import save_file

    torch.set_num_threads(min(torch.get_num_threads(), 6))
    graph, layout, allocation, guest = guest_graph(target_config(base))
    from chipformer.q35.emit import emit_layers
    from chipformer.rv.tiny import embedding_matrix

    output.mkdir(parents=True, exist_ok=False)
    print(json.dumps(guest), flush=True)
    tensors = emit_layers(graph, layout, guest["decoder"], 0, PREFIX, allocation, set(graph.keep))
    for name in tensors:
        tensors[name] = tensors[name].to(torch.bfloat16)
    print("Compiled DeltaNet and MLP weights to BF16.", flush=True)
    tensors[PREFIX + "embed_tokens.weight"] = embedding_matrix(
        graph, layout, guest["decoder"]["vocab_size"]).to(torch.bfloat16)
    path = output / GUEST_SHARD
    save_file(tensors, path, metadata={"format": "pt"})
    guest["weights_sha256"] = digest(path)
    guest["weight_bytes"] = sum(t.numel() * t.element_size() for t in tensors.values())
    write_json(output / "guest.json", guest)
    print(json.dumps({"guest_weight_bytes": guest["weight_bytes"],
                      "guest_weights_sha256": guest["weights_sha256"]}), flush=True)


def base_shards(base):
    """Validate every base shard against the pinned source's blob manifest before packing."""
    meta = read_json(base / "source-blobs.json")
    if meta["id"] != BASE_ID or meta["sha"] != REVISION:
        raise EvidenceError("The source-blob manifest is from a different model revision.")
    index = read_json(base / INDEX)
    siblings = {row["rfilename"]: row for row in meta["siblings"]}
    files = {name: {key: siblings[name]["lfs"][key] for key in ("size", "sha256")}
             for name in sorted(set(index["weight_map"].values()))}
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != SHARD_MANIFEST_SHA256:
        raise EvidenceError("The source blob manifest disagrees with the pinned shard sizes and hashes.")
    for name, blob in files.items():
        path = base / name
        if not path.is_file() or path.stat().st_size != blob["size"]:
            raise EvidenceError(f"The full pinned base shard {name} is missing or incomplete.")
        if digest(path) != blob["sha256"]:
            raise EvidenceError(f"The base shard {name} failed its upstream SHA-256 check.")
    return {name: blob["sha256"] for name, blob in files.items()}


def assemble(base, guest_path, output, verified_base=None):
    """Create a single loadable index. Existing base weight files are immutable."""
    from safetensors import safe_open

    config = read_json(base / "config.json")
    index = read_json(base / INDEX)
    guest = read_json(guest_path / "guest.json")
    weights = guest_path / GUEST_SHARD
    if digest(weights) != guest["weights_sha256"]:
        raise EvidenceError("Guest weights differ from the compiled artifact.")
    with safe_open(weights, framework="pt") as shard:
        names = list(shard.keys())
        if not names or any(not key.startswith(PREFIX) for key in names):
            raise EvidenceError("The guest shard contains unscoped weight keys.")
    if set(names) & index["weight_map"].keys() or GUEST_SHARD in index["weight_map"].values():
        raise EvidenceError("The guest weights would overwrite a base tensor or shard.")
    # Transformers prefers a monolithic model.safetensors to an index if both exist.
    source_files = {name: name for name in set(index["weight_map"].values())}
    if "model.safetensors" in source_files:
        if "base-model.safetensors" in source_files:
            raise EvidenceError("The base shard names collide with the packed index.")
        source_files["base-model.safetensors"] = source_files.pop("model.safetensors")
        for key, name in index["weight_map"].items():
            if name == "model.safetensors":
                index["weight_map"][key] = "base-model.safetensors"
    source_files[GUEST_SHARD] = weights
    config["rv32_guest"] = guest
    index["weight_map"].update({key: GUEST_SHARD for key in names})
    index["metadata"]["total_size"] = int(index["metadata"]["total_size"]) + guest["weight_bytes"]

    output.mkdir(parents=True, exist_ok=False)
    for name, original in sorted(source_files.items()):
        source = weights if name == GUEST_SHARD else base / original
        try:
            os.link(source, output / name)
        except OSError:
            shutil.copy2(source, output / name)
    for name in PROCESSOR_FILES:
        if (base / name).is_file():
            shutil.copy2(base / name, output / name)
    write_json(output / "config.json", config)
    write_json(output / INDEX, index)
    manifest = {
        "schema": "qwen-vision-rv32-checkpoint/v1",
        "base_id": guest["base_id"], "base_revision": guest["base_revision"],
        "base_shards_sha256": verified_base,
        "guest_sha256": guest["weights_sha256"],
        "preserved_processor_files": {name: digest(output / name) for name in PROCESSOR_FILES
                                      if (output / name).is_file()},
        "weight_bytes": index["metadata"]["total_size"],
    }
    write_json(output / "merge.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "compile", "pack"):
        entry = commands.add_parser(command)
        entry.add_argument("base", type=Path)
        if command == "pack":
            entry.add_argument("guest", type=Path)
        if command != "plan":
            entry.add_argument("output", type=Path)
    args = parser.parse_args()
    config = target_config(args.base)
    if args.command == "plan":
        _, _, _, guest = guest_graph(config)
        print(json.dumps(guest, indent=2))
    elif args.command == "compile":
        compile_guest(args.base, args.output)
    else:
        guest = read_json(args.guest / "guest.json")
        _, _, _, expected_guest = guest_graph(config)
        if any(guest.get(k) != v for k, v in expected_guest.items()):
            raise EvidenceError("The guest shard was built for a different architecture.")
        if any(not (args.base / name).is_file() or digest(args.base / name) != expected
               for name, expected in PROCESSOR_FILES.items()):
            raise EvidenceError("The tokenizer, processor and generation files must match the base revision.")
        print(json.dumps(assemble(args.base, args.guest, args.output, base_shards(args.base)), indent=2))


if __name__ == "__main__":
    main()
