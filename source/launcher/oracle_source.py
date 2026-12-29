"""Independently execute the journal in an RV32 instruction interpreter."""
import argparse
import math
import ctypes as ct
import hashlib
import json
import struct
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent/"compact"
def sha(b):return hashlib.sha256(b).hexdigest()
def state_flag(ram):return struct.unpack_from("<I",ram,1464)[0]

class Oracle:
    def __init__(self):
        self.dll=ct.CDLL(str(ROOT/"oracle/ref.dylib"))
        self.step=self.dll.advance
        self.step.argtypes=[ct.c_void_p]*11
        self.step.restype=None
        self.rom,self.drom,self.disk,self.config=[(ROOT/p).read_bytes() for p in ["oracle/rom.bin","checkpoint/drom.bin","checkpoint/disk.bin","oracle/config.bin"]]
    def advance(self,rec,key):
        ram,state=rec["ram"],rec["state"]
        if key!=".":
            buf=bytearray(ram);seq=struct.unpack_from("<I",buf,340)[0]
            buf[344+(seq&3)]=ord(key);struct.pack_into("<I",buf,340,seq+1);ram=bytes(buf)
        fb=ct.create_string_buffer(32768);st=(ct.c_uint32*37)()
        reads=ct.create_string_buffer(8192*12);con=(ct.c_uint32*64)();n=ct.c_uint32()
        self.step(self.rom,self.drom,self.disk,ram,state[:8]+bytes(4)+state[8:],self.config,fb,st,reads,con,ct.byref(n))
        assert st[3]==1
        return dict(ram=fb.raw,state=struct.pack("<34I",st[0],st[1],*st[5:]),frame=fb.raw[624:1392],disk=reads.raw[:st[4]*12],console=bytes(con[:n.value]))
