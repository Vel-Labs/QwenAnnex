import ctypes as ct
import json
from pathlib import Path
import numpy as np
from PIL import Image
from safetensors.numpy import load_file
ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT / "checkpoint"
class Guest:
    def __init__(self):
        self.dll = ct.CDLL(str(ROOT / "runtime/backend.dylib"))
        ptr, size = ct.c_void_p, ct.c_size_t
        signatures = {
            "create": (ptr, [ptr, size, ptr, ptr, ptr, ptr, size]),
            "destroy": (None, [ptr]), "restore": (None, [ptr, ptr, ptr]),
            "advance": (ct.c_int, [ptr, ct.c_char]), "ram_ptr": (ptr, [ptr]),
            "state_copy": (None, [ptr, ptr]), "output": (ptr, [ptr, ct.c_int, ct.POINTER(size)]),
            "last_error": (ct.c_char_p, []),
        }
        for name, (result, args) in signatures.items():
            fn = getattr(self.dll, name)
            fn.restype, fn.argtypes = result, args
        roles = json.loads((PACKAGE / "manifest.json").read_text())["components"]
        tensors = load_file(PACKAGE / roles["guest"])
        graph, gates, addresses = [tensors["guest." + k].tobytes() for k in
                                   ["graph", "gates_bf16_bits", "address_bf16_bits"]]
        self.palette = tensors["policy.palette"]
        disk = (PACKAGE / roles["disk"]).read_bytes()
        self.handle = self.dll.create(graph, len(graph), gates, addresses,
                                      (PACKAGE / roles["drom"]).read_bytes(), disk, len(disk))
        if not self.handle:
            raise RuntimeError(self.dll.last_error())

    def restore(self, path):
        ram, state = [(path / (k + ".bin")).read_bytes() for k in ("ram", "state")]
        assert (len(ram), len(state)) == (32768, 136)
        self.dll.restore(self.handle, ram, state)

    def advance(self, key):
        if self.dll.advance(self.handle, key.encode()):
            raise RuntimeError(self.dll.last_error())
        ram = ct.string_at(self.dll.ram_ptr(self.handle), 32768)
        state = ct.create_string_buffer(136)
        self.dll.state_copy(self.handle, state)
        record = dict(ram=ram, state=state.raw, frame=ram[624:1392])
        for idx, name in enumerate(["console", "disk"]):
            n = ct.c_size_t()
            data = self.dll.output(self.handle, idx, ct.byref(n))
            record[name] = ct.string_at(data, n.value)
        return record

    def screenshot(self, record, dest):
        rgb = self.palette[np.frombuffer(record["frame"], np.uint8)].reshape(24,32,3)
        Image.fromarray(rgb.astype(np.uint8)).resize((256,192), Image.Resampling.NEAREST).save(dest)
