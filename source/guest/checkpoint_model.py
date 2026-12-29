"""A Qwen VLM with a separately routed RV32 decoder inside its language module."""

import torch
from torch import nn
from transformers import Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

from checkpoint_merge import GUEST_SHARD, PREFIX, digest, import_circuit, read_json
from harness import EvidenceError


class GuestDecoder(nn.Module):
    """The circuit has its own vocabulary and recurrent cache."""

    def __init__(self, metadata):
        super().__init__()
        self.metadata = metadata
        self.config = Qwen3_5TextConfig(**metadata["decoder"])
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.layers = nn.ModuleList(Qwen3_5DecoderLayer(self.config, index)
                                    for index in range(self.config.num_hidden_layers))

    def step(self, ids, cache):
        hidden = self.embed_tokens(ids)
        for layer in self.layers:
            hidden = layer(hidden, position_embeddings=None, past_key_values=cache)
        return hidden

    @torch.inference_mode()
    def compact(self):
        """Trim zero rows and columns from guest projections while keeping cache addressing."""
        import_circuit()
        from chipformer.q35.fast import SparseLinear

        before = after = 0
        for layer in self.layers:
            for parent in list(layer.modules()):
                for name, child in list(parent.named_children()):
                    if isinstance(child, nn.Linear) and child.bias is None:
                        compacted = SparseLinear(child.weight)
                        before += child.weight.numel()
                        after += compacted.weight.numel()
                        setattr(parent, name, compacted)
        return {"dense_projection_elements": before, "compact_projection_elements": after}


class VisionGuestModel(Qwen3_5ForConditionalGeneration):
    """Load one packed model. Native forward and generation retain Qwen's original path."""

    def __init__(self, config):
        super().__init__(config)
        guest = getattr(config, "rv32_guest", None)
        if guest is None or guest.get("schema") != "qwen-rv32-guest/v1":
            raise EvidenceError("The multimodal config has no compatible compiled guest.")
        self.model.language_model.guest = GuestDecoder(guest)

    @property
    def guest(self):
        return self.model.language_model.guest


def load_guest_only(path):
    """Load the identical compiled tensors on the Mac without loading the base VLM."""
    from safetensors.torch import load_file

    metadata = read_json(path / "guest.json")
    weights = path / GUEST_SHARD
    if digest(weights) != metadata["weights_sha256"]:
        raise EvidenceError("Guest weights differ from the compiled artifact.")
    with torch.device("meta"):
        decoder = GuestDecoder(metadata)
    decoder.load_state_dict({key.removeprefix(PREFIX): weight
                             for key, weight in load_file(weights).items()},
                            strict=True, assign=True)
    return decoder.eval()


class GuestSession:
    """Read and write guest device memory directly in the model's recurrent state."""

    @torch.inference_mode()
    def __init__(self, decoder, snapshot=None, *, saved_cache=None):
        import numpy as np

        import_circuit()
        from chipformer.q35.ir import A_BIT, A_REF, HD, REF_COLS, Head, Target
        from chipformer.rv import core

        self.decoder = decoder
        config = decoder.config
        self.device = decoder.embed_tokens.weight.device
        dtype = decoder.embed_tokens.weight.dtype
        if dtype != torch.bfloat16:
            raise EvidenceError("The compiled circuit is qualified only in BF16.")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            torch.backends.cuda.matmul.allow_tf32 = False
        target = Target(config.linear_num_key_heads, config.linear_num_value_heads,
                        config.intermediate_size)
        graph = core.build(target)
        if (snapshot is None) == (saved_cache is None):
            raise EvidenceError("Provide one guest snapshot or one saved decoder cache.")
        if snapshot is not None:
            core.snapshot(graph, snapshot)
        elif set(saved_cache) != {f"{i}.{name}" for i in range(graph.n_layers())
                                  for name in ("conv", "recurrent")}:
            raise EvidenceError("Memory card layer inventory differs from the guest.")
        self.cache = DynamicCache(config=config)
        self.ram = {}
        self.bit, self.ref, self.ref_cols = A_BIT, A_REF, list(REF_COLS)
        self.code_columns = torch.tensor(decoder.metadata["code_columns"], device=self.device)
        self.token_mask = torch.tensor([1 << i for i in range(32)], device=self.device)
        self.group = target.value_heads // target.key_heads
        self.core = core
        for layer in range(graph.n_layers()):
            heads = [node for node in graph.nodes
                     if isinstance(node, Head) and node.level == 2 * layer + 1]
            recurrent = np.zeros((1, target.value_heads, HD, HD), dtype=np.float32)
            for group, head in enumerate(heads):
                head_index = group * self.group
                for value_index, rows in enumerate(head.init or []):
                    for row, values in rows.items():
                        recurrent[0, head_index + value_index, row] = values
                if head.name.startswith("ram") and head.name[3:].isdigit():
                    self.ram[int(head.name[3:])] = (layer, head_index)
            conv = torch.zeros((1, (2 * target.key_heads + target.value_heads) * HD,
                                config.linear_conv_kernel_dim), device=self.device, dtype=dtype)
            rec = torch.from_numpy(recurrent).to(self.device, dtype)
            if saved_cache is not None:
                def restore(name, expected):
                    tensor = saved_cache[f"{layer}.{name}"]
                    if tensor.shape != expected.shape or tensor.dtype != dtype:
                        raise EvidenceError(f"Memory card tensor mismatch at {layer}.{name}.")
                    return tensor.to(self.device)
                conv = restore("conv", conv)
                rec = restore("recurrent", rec)
            self.cache.update_conv_state(conv, layer)
            self.cache.update_recurrent_state(rec, layer)
        expected_words = len(snapshot.ram) if snapshot is not None else core.S.RAM_WORDS
        if len(self.ram) != expected_words // 256:
            raise EvidenceError("The emitted graph has an unexpected RAM layout.")
        self.ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.graph = None

    @torch.inference_mode()
    def capture_cuda(self):
        """Capture the one-token decoder with stable handles for the live RAM and token."""
        if self.device.type != "cuda":
            raise EvidenceError("CUDA graph capture requires a CUDA checkpoint.")
        state = [(layer.conv_states.clone(), layer.recurrent_states.clone())
                 for layer in self.cache.layers]
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.decoder.step(self.ids, self.cache)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.graph_output = self.decoder.step(self.ids, self.cache)
        for layer, (conv, recurrent) in zip(self.cache.layers, state, strict=True):
            layer.conv_states.copy_(conv)
            layer.recurrent_states.copy_(recurrent)

    @torch.inference_mode()
    def step(self, token):
        self.ids.fill_(token)
        if self.graph is None:
            output = self.decoder.step(self.ids, self.cache)
        else:
            self.graph.replay()
            output = self.graph_output
        values = output[0, 0, self.code_columns].float().tolist()
        if any(abs(value) != self.core.KAPPA for value in values):
            raise EvidenceError(f"The model emitted a non-exact guest code after token {token}.")
        bits = [int(value > 0) for value in values]
        fam = sum(b << i for i, b in enumerate(bits[:self.core.NFAM]))
        payload = sum(b << i for i, b in enumerate(bits[self.core.NFAM:]))
        result = self.core.decode_code(fam, payload)
        if result < 0:
            raise EvidenceError(f"The model emitted an invalid token family or payload after {token}.")
        return result

    def positions(self, address, count):
        if address % 4 or address < 0 or address + 4 * count > 0x8000:
            raise EvidenceError("Guest device I/O lies outside aligned RAM.")
        for word in range(address // 4, address // 4 + count):
            bank = word & 15 | (word >> 12) << 4
            layer, first_head = self.ram[bank]
            state = self.cache.layers[layer].recurrent_states
            yield state[0, first_head + (word >> 4 & 1), word >> 5 & 127]

    @torch.inference_mode()
    def read_words(self, address, count):
        rows = torch.stack(list(self.positions(address, count)))
        # Word and byte/halfword stores are written to separate DeltaNet columns.
        bits = rows[:, 2:34] + rows[:, 34:66]
        if not bool(((bits == 0) | (bits == self.bit)).all()):
            raise EvidenceError("The model's guest RAM contains a non-binary data bit.")
        return ((bits > 0).long() * self.token_mask).sum(dim=1).tolist()

    @torch.inference_mode()
    def write_words(self, address, words):
        bits = ((torch.tensor(words, device=self.device)[:, None] & self.token_mask) != 0)
        for index, row in enumerate(self.positions(address, len(words))):
            row.zero_()
            row[self.ref_cols] = self.ref
            row[2:34] = bits[index] * self.bit
