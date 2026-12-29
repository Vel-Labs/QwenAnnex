"""Validate a small complete pack and the pinned Qwen vision tensors on the Mac."""

import argparse
import json
import shutil
import struct
import time
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5TextRotaryEmbedding,
    Qwen3_5VisionRotaryEmbedding,
)

from checkpoint_merge import (
    GUEST_SHARD, INDEX, PREFIX, PROCESSOR_FILES, assemble, digest, import_circuit, read_json,
    target_config,
)
from checkpoint_model import GuestSession, VisionGuestModel
from harness import EvidenceError, sha256, write_json

VISION_HEADER_SHA256 = "7bdeb03df566aa804dca2cb48e420908cb1864e5222858ad04918299883287e0"
VISION_RANGE_SHA256 = "c623c5ec68429f48689a011872157782c85508517faaa66de38250e0ad4b145b"


def start_guest(model):
    import_circuit()
    from chipformer.rv import asm, ref, spec

    model.guest.compact()
    state = ref.Machine.from_program(asm.assemble("""_start:
    addi a0, zero, 42
    addi a7, zero, 1
    ecall
    """))
    session = GuestSession(model.guest, state)
    return session, session.step(spec.tok("GO"))


def check_guest_resume(session, first):
    from chipformer.rv import spec

    second = session.step(first)
    third = session.step(second)
    emitted = [spec.name(token) for token in (first, second, third)]
    if emitted != ["F0(42)", "F0(1)", "BYTE(42)"]:
        raise EvidenceError("The guest failed to resume after the vision call.")
    return emitted


def tiny_pack(guest, output):
    """Exercise checkpoint serialization and model routing with a small randomized base."""
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(733)
    config = Qwen3_5Config(
        image_token_id=91, video_token_id=92, vision_start_token_id=93,
        vision_end_token_id=94, tie_word_embeddings=False,
        text_config={
            "hidden_size": 64, "vocab_size": 96, "intermediate_size": 128,
            "head_dim": 16, "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_hidden_layers": 1, "layer_types": ["full_attention"],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0,
                                "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
            "tie_word_embeddings": False,
        },
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2,
                       "out_hidden_size": 64, "patch_size": 16,
                       "spatial_merge_size": 2, "temporal_patch_size": 2,
                       "num_position_embeddings": 16, "deepstack_visual_indexes": []},
    )
    original = Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).eval()
    base = output / "base"
    original.save_pretrained(base)
    with safe_open(base / "model.safetensors", framework="pt") as shard:
        write_json(base / INDEX, {
            "metadata": {"total_size": sum(t.numel() * t.element_size()
                                          for t in original.state_dict().values())},
            "weight_map": {key: "model.safetensors" for key in shard.keys()},
        })
    packed = output / "packed"
    assemble(base, guest, packed)
    model, info = VisionGuestModel.from_pretrained(
        packed, local_files_only=True, output_loading_info=True, dtype=torch.bfloat16)
    model.eval()
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise EvidenceError(f"Failed to load the synthetic merged checkpoint: {info}")
    if (model.lm_head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
            or not all(torch.equal(parameter, original.state_dict()[name])
                       for name, parameter in model.state_dict().items()
                       if not name.startswith("model.language_model.guest."))):
        raise EvidenceError("A base weight changed during checkpoint packing.")
    ids = torch.tensor([[2, 3, 4, 5]])
    image_ids = torch.tensor([[2, 93, 91, 94, 5]])
    grid = torch.tensor([[1, 2, 2]])
    image = torch.linspace(-1, 1, 4 * 3 * 2 * 16 * 16).reshape(4, -1)
    image_inputs = {"input_ids": image_ids, "pixel_values": image, "image_grid_thw": grid,
                    "mm_token_type_ids": torch.tensor([[0, 0, 1, 0, 0]])}
    guest_session, first = start_guest(model)
    with torch.inference_mode():
        ref_text = original(input_ids=ids, use_cache=False).logits
        ref_image = original(**image_inputs, use_cache=False).logits
        merged_text = model(input_ids=ids, use_cache=False).logits
        merged_image = model(**image_inputs, use_cache=False).logits
        other_image = model(**{**image_inputs, "pixel_values": -image}, use_cache=False).logits
    check_guest_resume(guest_session, first)
    if (not torch.equal(ref_text, merged_text) or not torch.equal(ref_image, merged_image)
            or torch.equal(merged_image, other_image)):
        raise EvidenceError("The packed model lost text, vision or image sensitivity parity.")
    result = {"status": "verified_synthetic_complete_pack", "text_logits_exact": True,
              "image_logits_exact": True, "image_sensitive": True, "output_head_untied": True,
              "compiled_guest_loaded": True, "guest_resumed_after_vision": True,
              "base_weights": "randomized small Qwen architecture"}
    write_json(output / "comparison.json", result)
    print(json.dumps(result))


def extract_vision(base, header_path, range_path, output):
    """Make a local safetensors file from the contiguous published vision byte range."""
    config = target_config(base)
    if digest(header_path) != VISION_HEADER_SHA256 or digest(range_path) != VISION_RANGE_SHA256:
        raise EvidenceError("The vision range or shard header differs from the pinned sample.")
    header = read_json(header_path)
    expected = {key for key in read_json(base / INDEX)["weight_map"] if key.startswith("model.visual.")}
    entries = [(key, header[key]) for key in expected]
    entries.sort(key=lambda item: item[1]["data_offsets"][0])
    start = entries[0][1]["data_offsets"][0]
    cursor = start
    rebased = {"__metadata__": {"format": "pt"}}
    for key, tensor in entries:
        first, end = tensor["data_offsets"]
        if first != cursor or end <= first:
            raise EvidenceError("The upstream vision tensors are not a contiguous shard range.")
        rebased[key] = {**tensor, "data_offsets": [first - start, end - start]}
        cursor = end
    if cursor - start != range_path.stat().st_size:
        raise EvidenceError("The vision tensor byte range is incomplete.")
    data = json.dumps(rebased, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 8)
    with output.open("xb") as stream, range_path.open("rb") as source:
        stream.write(struct.pack("<Q", len(data)))
        stream.write(data)
        shutil.copyfileobj(source, stream, 4 * 1024 * 1024)
    return config


def real_vision(base, guest, header, data, image, output):
    output.mkdir(parents=True, exist_ok=False)
    path = output / "qwen38-vision.safetensors"
    cfg = extract_vision(base, header, data, path)
    base_config = Qwen3_5Config.from_dict(cfg)
    merged_config = Qwen3_5Config.from_dict({**cfg, "rv32_guest": read_json(guest / "guest.json")})
    with torch.device("meta"):
        reference = Qwen3_5ForConditionalGeneration(base_config)
        merged = VisionGuestModel(merged_config)
    visual = {key.removeprefix("model.visual."): value for key, value in load_file(path).items()}
    reference.model.visual.load_state_dict(visual, strict=True, assign=True)
    merged.model.visual.load_state_dict(visual, strict=True, assign=True)
    # The nonpersistent RoPE buffer is built at init, outside the saved weight tensors.
    for model in (reference, merged):
        rotary = model.model.visual.rotary_pos_emb
        model.model.visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(rotary.dim, rotary.theta)
    reference.eval()
    merged.eval()
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    picture = Image.open(image).convert("RGB")
    message = [{"role": "user", "content": [{"type": "image", "image": picture},
                                           {"type": "text", "text": "What is ahead?"}]}]
    inputs = processor.apply_chat_template(message, add_generation_prompt=True, tokenize=True,
                                          return_dict=True, return_tensors="pt")
    if not (inputs.input_ids == cfg["image_token_id"]).any():
        raise EvidenceError("The shipped processor did not emit the pinned image token.")
    kwargs = {"pixel_values": inputs.pixel_values, "image_grid_thw": inputs.image_grid_thw}
    with torch.inference_mode():
        first = reference.get_image_features(**kwargs, return_dict=True).pooler_output[0]
        second = merged.get_image_features(**kwargs, return_dict=True).pooler_output[0]
        different = merged.get_image_features(
            **{**kwargs, "pixel_values": -inputs.pixel_values}, return_dict=True).pooler_output[0]
    if (not torch.isfinite(first).all() or not torch.equal(first, second) or torch.equal(second, different)
            or first.shape[0] != (inputs.input_ids == cfg["image_token_id"]).sum()):
        raise EvidenceError("The merged architecture changed the pinned vision tower output.")
    result = {"status": "verified_pinned_vision_features", "vision_tensors": len(visual),
              "shape": list(first.shape), "dtype": str(first.dtype), "exact_features": True,
              "image_sensitive": True, "processor_class": type(processor).__name__,
              "vision_range_sha256": digest(data),
              "vision_sha256": digest(path), "original_frame_sha256": digest(image),
              "features_sha256": sha256(first.contiguous().view(torch.uint8).numpy().tobytes()),
              "text_weights_loaded": False}
    write_json(output / "comparison.json", result)
    print(json.dumps(result))


def full_structure(base, checkpoint, output, image=None):
    """Validate actual shard shapes without allocating the whole BF16 checkpoint in RAM."""
    output.mkdir(parents=True, exist_ok=False)
    config = target_config(base)
    merged = read_json(checkpoint / "config.json")
    guest = merged.pop("rv32_guest")
    if config != merged:
        raise EvidenceError("Packing changed the original multimodal configuration.")
    if any(digest(checkpoint / name) != expected for name, expected in PROCESSOR_FILES.items()):
        raise EvidenceError("A packed processor or tokenizer file changed.")
    table = read_json(checkpoint / INDEX)["weight_map"]
    base_table = read_json(base / INDEX)["weight_map"]
    if {key: path for key, path in table.items() if not key.startswith(PREFIX)} != base_table:
        raise EvidenceError("Packing changed a base tensor's shard assignment.")
    with torch.device("meta"):
        model = VisionGuestModel(Qwen3_5Config.from_dict({**merged, "rv32_guest": guest}))
    expected = {key: tuple(tensor.shape) for key, tensor in model.state_dict().items()}
    retained = set(table) - expected.keys()
    if expected.keys() - table.keys() or any(not key.startswith("mtp.") for key in retained):
        raise EvidenceError("The packed tensor names disagree with the multimodal runtime.")
    state = {}
    for name in sorted(set(table.values())):
        path = checkpoint / name
        with safe_open(path, framework="pt") as shard:
            keys = {key for key, location in table.items() if location == name}
            if keys != set(shard.keys()):
                raise EvidenceError(f"The packed index disagrees with shard {name}.")
            for key in keys & expected.keys():
                handle = shard.get_slice(key)
                allowed_dtypes = {"BF16"} if name == GUEST_SHARD else {"BF16", "F32"}
                if tuple(handle.get_shape()) != expected[key] or handle.get_dtype() not in allowed_dtypes:
                    raise EvidenceError(f"Unexpected shape or dtype for {key}.")
                if image is not None:
                    state[key] = shard.get_tensor(key)
    result = {
        "status": "verified_full_checkpoint_structure", "base_tensors": len(base_table),
        "guest_tensors": sum(name == GUEST_SHARD for name in table.values()),
        "runtime_tensors": len(expected), "retained_mtp_tensors": len(retained),
        "all_runtime_tensor_shapes_match": True, "vision_tensors": sum(
            key.startswith("model.visual.") for key in table),
        "output_head_untied": not merged["tie_word_embeddings"],
    }
    write_json(output / "comparison.json", result)
    print(json.dumps(result), flush=True)
    if image is not None:
        prefill_mapped(model, state, checkpoint, image, output)


def prefill_mapped(model, state, checkpoint, image, output):
    """Demand-page BF16 weights and run one complete Mac vision-language prefill."""
    model.load_state_dict(state, assign=True, strict=True)
    model.model.language_model.rotary_emb = Qwen3_5TextRotaryEmbedding(model.config.text_config)
    rotary = model.model.visual.rotary_pos_emb
    model.model.visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(rotary.dim, rotary.theta)
    model.eval()
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    message = [{"role": "user", "content": [
        {"type": "image", "image": Image.open(image).convert("RGB")},
        {"type": "text", "text": "Describe this scene."},
    ]}]
    inputs = processor.apply_chat_template(message, add_generation_prompt=True, tokenize=True,
                                          return_dict=True, return_tensors="pt")
    guest_session, first = start_guest(model)
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
    elapsed = time.perf_counter() - start
    guest_tokens = check_guest_resume(guest_session, first)
    if (not torch.isfinite(logits).all()
            or not (inputs.input_ids == model.config.image_token_id).any()):
        raise EvidenceError("Real checkpoint prefill failed its image and finite-logit checks.")
    result = {"status": "verified_full_checkpoint_image_prefill", "model_device": str(logits.device),
              "logit_shape": list(logits.shape), "image_tokens": int(
                  (inputs.input_ids == model.config.image_token_id).sum()),
              "input_image_sha256": digest(image), "checkpoint_manifest_sha256": digest(checkpoint / "merge.json"),
              "greedy_token_id": int(logits[0, -1].argmax()), "prefill_seconds": elapsed,
              "guest_tokens_across_vision": guest_tokens}
    write_json(output / "prefill.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("tiny", "vision", "full"):
        item = sub.add_parser(action)
        fields = {"tiny": ("guest", "output"), "full": ("base", "checkpoint", "output"),
                  "vision": ("base", "guest", "header", "data", "image", "output")}[action]
        for field in fields:
            item.add_argument(field, type=Path)
        if action == "full":
            item.add_argument("--image", type=Path)
    args = vars(parser.parse_args())
    action = args.pop("action")
    torch.set_num_threads(6)
    {"tiny": tiny_pack, "vision": real_vision, "full": full_structure}[action](**args)


if __name__ == "__main__":
    main()
