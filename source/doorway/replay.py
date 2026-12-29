import hashlib, struct
from array import array
from proof import ROOT, initial
from lcd_decode import decode

def pose(ram):
    actor=struct.unpack_from('<I',ram,0x6c0)[0]
    x,y=[n/65536 for n in struct.unpack_from('<ii',ram,actor)]
    return dict(x=x,y=y,crossed=(2224<x<2288 and y<224))

def enqueue(data,key):
    ram=bytearray(data)
    for ch in ('p' if key=='.' else 'p'+key):
        seq=struct.unpack_from('<I',ram,340)[0]
        ram[344+seq%4]=ord(ch)
        struct.pack_into('<I',ram,340,seq+1)
    return ram

def ended(out):
    return len(out)>=5 and out[-5:-3]==b'\x01E' and out[-1]==2

def oracle(key=None):
    m,d=initial('USE')
    def frame(second):
        trace=array('I');m.out.clear(); reads=len(d.reads)
        old=m.ram[805]; ret=None; mark=None
        while len(trace)<5_000_000 and not m.halted:
            if second and m.pc==0x5c1fc and ret is None:
                ret=m.x[1]
            record=m.record()
            trace.extend(record);d.tick()
            if second and ret is not None and m.pc==ret and mark is None:
                mark=(len(trace),struct.pack('<8192I',*m.ram),list(d.reads[reads:]))
            if m.ram[805]!=old and ended(m.out):break
        else:raise RuntimeError('reference missed display')
        ram=struct.pack('<8192I',*m.ram)
        disk=d.reads[reads:]
        if not second:
            data=dict(lcd=decode(bytes(m.out))[0].tobytes(),frame=ram[624:1392],ram=ram,console=bytes(m.out),disk=b''.join(struct.pack('<3I',*r) for r in disk),state=struct.pack('<34I',m.pc,d.last_request,*m.x))
            for k,v in data.items():assert v==(ROOT/'reference'/(k+'.bin')).read_bytes(),k
        return trace,mark,ram
    t,_,r=frame(False)
    if key is None:return t,r
    m.ram[:]=struct.unpack('<8192I',enqueue(r,key))
    t,mark,r=frame(True)
    assert mark and pose(mark[1])==pose(r), 'ticker return did not capture the final player position'
    return t[:mark[0]],mark[1],mark[2],len(t)
