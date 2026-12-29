"""Bounded doorway experiment. The oracle runs only after capture."""
import argparse, hashlib, json, os, struct, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
from guest_probe import machine_and_device
from checkpoint_model import GuestSession, load_guest_only
LIMIT=55083
HEIGHT=0x5b68

def initial(choice):
    p=ROOT/'inputs'
    state,device=machine_and_device(p/'full.elf',p/'disk.bin',p/'kernel-doomd.elf')
    pc,device.last_request,*state.x=struct.unpack('<34I',(p/'state.bin').read_bytes())
    state.anchor=(pc-0x40000)//4
    ram=bytearray((p/'ram.bin').read_bytes())
    for key in ('pe' if choice=='USE' else 'p'):
        seq=struct.unpack_from('<I',ram,340)[0]
        ram[344+(seq&3)]=ord(key)
        struct.pack_into('<I',ram,340,seq+1)
    state.ram[:]=struct.unpack('<8192I',ram)
    return state,device

def gap(words):
    floor,ceiling=struct.unpack_from('<hh',struct.pack('<2I',*words),2)
    return (ceiling-floor)/8

def disk_io(session,dev,journal,step):
    address=dev.base
    seq=session.read_words(address,1)[0]
    if seq==dev.last_request:return
    _,offset,size=session.read_words(address,3)
    assert seq==dev.last_request+1 and 0<size<=256 and offset+size<=len(dev.data)
    data=dev.data[offset:offset+size]
    if size%4:
        tail=session.read_words(address+20+size-size%4,1)[0].to_bytes(4,'little')
        data+=tail[size%4:]
    session.write_words(address+20,struct.unpack(f'<{len(data)//4}I',data))
    session.write_words(address+16,[1])
    session.write_words(address+12,[seq])
    dev.last_request=seq
    journal.append([offset,size,step])

def reference(choice,limit):
    m,d=initial(choice)
    tokens=[]
    first=None
    while len(tokens)<limit:
        tokens.extend(m.record())
        d.tick()
        assert not m.halted
        if first is None and gap(m.ram[HEIGHT//4-1:HEIGHT//4+1]):
            first=len(tokens)
    return tokens[:limit],first,[list(r[:2]) for r in d.reads]

def branch(decoder,choice,dest,limit):
    from chipformer.rv import spec
    dest.mkdir()
    state,dev=initial(choice)
    s=GuestSession(decoder,state)
    assert gap(s.read_words(HEIGHT-4,2))==0
    token=spec.tok('GO')
    disk=[]
    first=None
    started=time.perf_counter()
    with (dest/'tokens.bin').open('wb') as stream:
        for n in range(1,limit+2):
            consumed=token
            token=s.step(consumed)
            if n<=limit:stream.write(struct.pack('<I',token))
            # A record's terminal token commits its RAM update when fed back.
            if spec.family(consumed)[0] in ('ST0','ST1','SS0','SS1'):
                disk_io(s,dev,disk,n-1)
                if first is None and gap(s.read_words(HEIGHT-4,2)):
                    first=n-1
            if n%4096==0:
                stream.flush()
                print(choice,n,len(disk),round(time.perf_counter()-started,1),flush=True)
    actual_gap=gap(s.read_words(HEIGHT-4,2))
    result=dict(choice=choice,tokens=limit,first_movement=first,clearance=actual_gap,
                disk=disk,guest_loop_seconds=time.perf_counter()-started)
    output=dest/'result.json'
    output.write_text(json.dumps(result,indent=2))
    expected,movement,reads=reference(choice,limit)
    trace=(dest/'tokens.bin').read_bytes()
    result['tokens_match']=trace==struct.pack(f'<{limit}I',*expected)
    result['disk_match']=[e[:2] for e in disk]==reads
    result['movement_matches']=first==movement and actual_gap==(2 if movement else 0)
    output.write_text(json.dumps(result,indent=2))
    assert all(result[k] for k in ('tokens_match','disk_match','movement_matches')),result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('annex',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--limit',type=int,default=LIMIT)
    args=p.parse_args()
    assert 1<=args.limit<=LIMIT
    args.out.mkdir(parents=True,exist_ok=False)
    app=args.annex.resolve()
    sys.path.insert(0,str(app))
    from server import serve
    from controller import infer
    torch.set_num_threads(4)
    decoder=load_guest_only(ROOT/'code/.deps/qwen38-rv32-guest').eval()
    decoder.compact()
    decoder.to('mps')
    def execute(_):
        ram=(ROOT/'inputs/ram.bin').read_bytes()
        with safe_open(app/'mirror/checkpoint/mirror.safetensors',framework='numpy') as f:
            palette=f.get_tensor('policy.palette')
        image=Image.fromarray(palette[np.frombuffer(ram[624:1392],np.uint8)].reshape(24,32,3).astype(np.uint8)).resize((128,96),Image.Resampling.NEAREST)
        assert image.tobytes()==Image.open(ROOT/'reference.png').convert('RGB').tobytes()
        image.save(args.out/'choice-2.png')
        choice=infer(json.loads((ROOT/'request.json').read_text()),args.out,'choice-2')['content'].strip()
        assert choice in ('USE','WAIT')
        print('Live choice:',choice,flush=True)
        branch(decoder,choice,args.out/'live',args.limit)
        if choice=='USE':branch(decoder,'WAIT',args.out/'wait-control',args.limit)
    serve(execute)
if __name__=='__main__':main()
