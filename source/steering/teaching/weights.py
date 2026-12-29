"""Read the pinned vision GGUF's dense tensors without loading the language model."""
import struct
import os
from pathlib import Path
import numpy as np
BASE=Path(os.environ.get("ANNEX_WEIGHTS",Path(__file__).resolve().parents[2]/"002-held-out-door/checkpoint"))/"mmproj-BF16.gguf"
class GGUF:
    def __init__(self,p=BASE):
        self.f=f=open(p,'rb')
        assert f.read(4)==b'GGUF'
        ver,nt,nk=struct.unpack('<IQQ',f.read(20));assert ver==3
        def scalar(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def string():return f.read(scalar('Q')).decode()
        def val(t):
            if t==8:return string()
            if t==9:
                kind=scalar('I');n=scalar('Q');return [val(kind) for _ in range(n)]
            return scalar({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
        self.meta={}
        for i in range(nk):
            key=string();self.meta[key]=val(scalar('I'))
        self.tensors={}
        for i in range(nt):
            key=string();shape=tuple(scalar('Q') for _ in range(scalar('I')))
            self.tensors[key]=(shape[::-1],scalar('I'),scalar('Q'))
        a=self.meta.get('general.alignment',32);self.offset=(f.tell()+a-1)//a*a
    def get(self,name):
        dims,kind,off=self.tensors[name];self.f.seek(self.offset+off)
        dtype={0:'<f4',1:'<f2',30:'<u2'}[kind]
        a=np.fromfile(self.f,np.dtype(dtype),count=int(np.prod(dims))).reshape(dims)
        return (a.astype(np.uint32)<<16).view(np.float32) if kind==30 else a.astype(np.float32)
if __name__=='__main__':
    g=GGUF()
    print({k:v for k,v in g.meta.items() if not isinstance(v,list) or len(v)<10})
    for k,v in g.tensors.items():
        if '.blk.' not in k or '.blk.0.' in k: print(k,v[:2])
