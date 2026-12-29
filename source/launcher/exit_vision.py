"""Qwen 4 visual embedding of the current guest framebuffer for intermission recognition."""
import ctypes as ct
import json
import os
import sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"assisted_assets"
PACKAGE=Path(os.environ.get("ANNEX_WEIGHTS",ROOT/"weights"))
class Vision:
    def __init__(self):
        lib = self.lib = ct.CDLL(str(OUT/"encoder.dylib"))
        lib.start_encoder.argtypes=[ct.c_char_p,ct.c_char_p]
        lib.start_encoder.restype=ct.c_void_p
        lib.encode.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int]
        lib.stop_encoder.argtypes=[ct.c_void_p]
        roles=json.loads((ROOT/"components.json").read_text())["components"]
        self.handle=lib.start_encoder(*[str(PACKAGE/roles[k]).encode() for k in ["language","vision"]])
        if not self.handle:
            raise RuntimeError("Qwen 4 visual encoder initialization failed")

    def features(self,frame,palette):
        indexed=np.frombuffer(frame,np.uint8).reshape(24,32)
        rgb=np.ascontiguousarray(palette[indexed].repeat(8,0).repeat(8,1),dtype=np.uint8)
        buf=np.empty((1024,2049),np.float32)
        count=self.lib.encode(self.handle,rgb.ctypes.data,buf.ctypes.data,len(buf))
        if count < 1: raise RuntimeError("Visual token encoding failed")
        xs=buf[:count,0].astype(int)
        values=buf[:count,1:]
        width=int(xs.max())+1
        assert width>2 and np.isfinite(values).all()
        masks=[xs>=0,xs<=width//3,(xs>=width//3)&(xs<width-width//3),xs>=width-width//3-1]
        pools=[values[m].mean(0) for m in masks]
        return np.concatenate([v/np.linalg.norm(v) for v in pools])
