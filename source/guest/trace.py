"""Run the original compiled BF16 guest and Qwen 4 multimodal prefill in one model."""
import ctypes as ct
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / "2026-11-27-qwen-doom-colab"
INSTALL = Path.home() / "Applications/QwenAnnex-baseline-1/QwenAnnex"
sys.path.insert(0, str(OLD / "code"))
from checkpoint_model import GuestSession, load_guest_only
from checkpoint_merge import digest, import_circuit

import_circuit()
from chipformer.rv import asm, ref, spec

class Qwen4WithGuest(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.guest = load_guest_only(OLD / "code/.deps/qwen38-rv32-guest")
        self.guest.compact()
        self.api = ct.CDLL(str(HERE / "native.dylib"))
        ptr = ct.c_void_p
        for name, args, result in [
            ("open_native", [ct.c_char_p, ct.c_char_p], ptr),
            ("prefill", [ptr,ptr,ct.c_int,ct.c_int,ptr], ct.c_int),
            ("vocab_size", [ptr], ct.c_int), ("close_native", [ptr], None)
        ]:
            func = getattr(self.api,name)
            func.argtypes, func.restype = args, result
        roles = json.loads((INSTALL/"components.json").read_text())["components"]
        self.native = self.api.open_native(*(os.fsencode(INSTALL/"weights"/roles[k])
                                             for k in ("language","vision")))
        if not self.native:
            raise RuntimeError("Could not initialize Qwen 4")

    def forward(self, image):
        rgb = np.ascontiguousarray(image.convert("RGB"))
        logits = np.empty(self.api.vocab_size(self.native), np.float32)
        n = self.api.prefill(self.native, rgb.ctypes.data, image.width, image.height, logits.ctypes.data)
        assert n > 0 and np.isfinite(logits).all()
        return n, logits

    def close(self):
        self.api.close_native(self.native)
        self.native = None

def cache_hash(session):
    h = hashlib.sha256()
    for layer in session.cache.layers:
        for tensor in (layer.conv_states,layer.recurrent_states):
            h.update(tensor.contiguous().view(torch.uint8).numpy())
    return h.hexdigest()

def trial(model, value, image=None):
    source = f"_start:\naddi a0, zero, {value}\naddi a7, zero, 1\necall\n"
    program = asm.assemble(source)
    session = GuestSession(model.guest, ref.Machine.from_program(program))
    token = spec.tok("GO")
    trace = []
    calls = []
    hooks = [layer.register_forward_hook(lambda m,a,o,i=i: calls.append(i))
             for i,layer in enumerate(model.guest.layers)]
    result = dict(source=source)
    try:
        for index in range(3):
            if index == 1 and image:
                before = cache_hash(session)
                native_start = time.perf_counter()
                with Image.open(image) as pixels:
                    count, logits = model(pixels)
                seconds = time.perf_counter()-native_start
                after = cache_hash(session)
                assert before == after and calls == list(range(11))
                result["prefill"] = dict(image_sha256=digest(image),image_tokens=count,
                    finite_logits=len(logits),argmax=int(logits.argmax()),seconds=seconds,
                    logits_sha256=hashlib.sha256(logits.tobytes()).hexdigest(),
                    cache_before=before,cache_after=after)
            start = time.perf_counter()
            output = session.step(token)
            trace.append(dict(input=spec.name(token),output=spec.name(output),
                              seconds=time.perf_counter()-start))
            token = output
    finally:
        for hook in hooks:
            hook.remove()
    oracle = ref.Machine.from_program(program)
    expected = [spec.name(t) for _ in range(3) for t in oracle.record()]
    assert [row["output"] for row in trace] == expected
    assert list(oracle.out) == [value] and expected[-1] == f"BYTE({value})"
    assert calls == list(range(11))*3
    result.update(steps=trace, layer_calls=calls, oracle=expected, oracle_bytes=list(oracle.out))
    return result

if __name__ == "__main__":
    torch.set_num_threads(4)
    model = Qwen4WithGuest().eval()
    try:
        frame = next((OLD/"runs").glob("025-*/verified-frame.png"))
        main = trial(model,42,frame)
        control = trial(model,43)
        baseline = json.loads(next((OLD/"runs").glob("033-*/image-prefill/prefill.json")).read_text())
        assert main["oracle"] == baseline["guest_tokens_across_vision"]
        assert main["prefill"]["image_sha256"] == baseline["input_image_sha256"]
        record = dict(pid=os.getpid(),torch=torch.__version__,guest_sha256=model.guest.metadata["weights_sha256"],
                      primary=main,changed_immediate_control=control)
        (HERE/"trace.json").write_text(json.dumps(record,indent=2)+"\n")
        print(json.dumps(record),flush=True)
    finally:
        model.close()
