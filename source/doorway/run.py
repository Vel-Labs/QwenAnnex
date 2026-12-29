"""Render the neural guest frame, verify it, ask native Qwen, and execute its next input."""
import argparse, hashlib, io, json, os, struct, sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from PIL import Image
import numpy as np
from proof import ROOT, initial, disk_io, GuestSession, load_guest_only
from replay import oracle, pose, enqueue, decode

FRAME=2759852
STRIDE=65536
def digest(b): return hashlib.sha256(b).hexdigest()
def save(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2))
    temp.replace(path)
def all_ram(session):
    parts=[]
    for address in range(0,32768,256):
        parts.extend(session.read_words(address,64))
    return struct.pack('<8192I',*parts)
def checkpoint(path,s,token,n,disk,seq,console,seconds,tracehash):
    cache={}
    for i,layer in enumerate(s.cache.layers):
        cache[f'{i}.conv']=layer.conv_states.cpu()
        cache[f'{i}.recurrent']=layer.recurrent_states.cpu()
    temp=path.with_suffix('.tmp')
    torch.save(dict(cache=cache,token=token,n=n,disk=disk,seq=seq,console=bytes(console),
                    seconds=seconds,tracehash=tracehash),temp)
    temp.replace(path)
def drive(s,dev,token,n,limit,stream,console,disk,on_progress):
    from chipformer.rv import spec
    while n<limit:
        consumed=token
        token=s.step(consumed)
        if spec.family(consumed)[0] in ('ST0','ST1','SS0','SS1'):
            disk_io(s,dev,disk,n)
        n+=1
        fam,value=spec.family(token)
        if fam=='BYTE' and value<256:console.append(value)
        stream.write(struct.pack('<I',token))
        if n%STRIDE==0 or n==limit:on_progress(n,token)
    return token

def first(decoder,out):
    from chipformer.rv import spec
    state,dev=initial('USE')
    card=out/'frame-resume.pt'
    path=out/'frame-tokens.bin'
    n=0; token=spec.tok('GO'); disk=[]; console=bytearray(); elapsed=0
    if card.exists():
        saved=torch.load(card,map_location='cpu',weights_only=True)
        s=GuestSession(decoder,saved_cache=saved.pop('cache'))
        n,token,disk,dev.last_request,elapsed=[saved[k] for k in ('n','token','disk','seq','seconds')]
        console=bytearray(saved['console'])
        with path.open('rb') as f:assert digest(f.read(n*4))==saved['tracehash']
    else:s=GuestSession(decoder,state)
    start=time.monotonic()
    with path.open('r+b' if path.exists() else 'w+b') as f:
        f.seek(4*n); f.truncate()
        def progress(i,t):
            f.flush();os.fsync(f.fileno())
            seconds=elapsed+time.monotonic()-start
            checkpoint(card,s,t,i,disk,dev.last_request,console,seconds,digest(path.read_bytes()))
            print('Frame',i,'/',FRAME,'disk reads',len(disk),'seconds',round(seconds),flush=True)
        token=drive(s,dev,token,n,FRAME,f,console,disk,progress)
    guest_seconds=elapsed+time.monotonic()-start
    expected,ref_ram=oracle()
    assert path.read_bytes()==expected.tobytes(),'frame token mismatch'
    r=all_ram(s)
    assert r==ref_ram,'frame RAM mismatch'
    assert bytes(console)==(ROOT/'reference/console.bin').read_bytes()
    assert b''.join(struct.pack('<3I',o,size,1) for o,size,_ in disk)==(ROOT/'reference/disk.bin').read_bytes()
    lcd,_=decode(bytes(console))
    assert lcd.tobytes()==(ROOT/'reference/lcd.bin').read_bytes()
    assert lcd[5::10,5::10].tobytes()==r[624:1392]
    (out/'guest-lcd.bin').write_bytes(lcd.tobytes())
    save(out/'frame-verified.json',dict(tokens=FRAME,guest_seconds_including_checkpoints=guest_seconds,reads=len(disk),lcd_sha256=digest(lcd.tobytes()),
         ram_sha256=digest(r),compact_sha256=digest(r[624:1392]),position=pose(r)))
    return s,dev,token,r,lcd
def main():
    p=argparse.ArgumentParser()
    p.add_argument('annex',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();out=args.output.resolve();app=args.annex.resolve()
    out.mkdir(parents=True,exist_ok=args.resume)
    assert not (out/'outcome.json').exists(),'completed run'
    assert json.loads((ROOT/'first-choice.json').read_text())['choices'][0]['message']['content'].strip()=='USE'
    sys.path.insert(0,str(app))
    from server import serve
    from controller import infer
    torch.set_num_threads(4)
    decoder=load_guest_only(ROOT/'code/.deps/qwen38-rv32-guest').eval()
    decoder.compact();decoder.to('mps')
    def run(_):
        s,dev,token,ram,lcd=first(decoder,out)
        with safe_open(app/'mirror/checkpoint/mirror.safetensors',framework='numpy') as f:palette=f.get_tensor('policy.palette')
        Image.fromarray(palette[lcd].astype(np.uint8)).save(out/'after-use.png')
        moves={'FORWARD':'w','WAIT':'.','USE':'e','LEFT':'a','RIGHT':'d'}
        req=json.loads((ROOT/'request.json').read_text());parts=req['messages'][0]['content']
        parts[0]['image_url']['url']='after-use.png'
        parts[1]['text']='Your goal is to walk through this doorway. Your previous key was USE. Look at the current screen and choose one next key for a single game tick: FORWARD, WAIT, USE, LEFT, or RIGHT.'
        req['grammar']='root ::= '+' | '.join(json.dumps(k) for k in moves)
        response=out/'next-response.json'
        if response.exists():
            assert json.loads((out/'next-request.json').read_text())==req
            message=json.loads(response.read_text())['choices'][0]['message']
        else:message=infer(req,out,'next')
        choice=message['content'].strip()
        key=moves[choice]
        print('Model choice',choice,flush=True)
        expected,target,reads,full_count=oracle(key)
        queued=enqueue(ram,key)
        s.write_words(340,struct.unpack_from('<2I',queued,340))
        disk=[];start=time.monotonic()
        trace=out/'second-tokens.bin'
        with trace.open('wb') as f:
            token=drive(s,dev,token,0,len(expected),f,bytearray(),disk,
                lambda i,t:print('Second key',i,'/',len(expected),flush=True))
        # Feed the last record terminator back to commit its architectural effects.
        s.step(token)
        from chipformer.rv import spec
        if spec.family(token)[0] in ('ST0','ST1','SS0','SS1'):disk_io(s,dev,disk,len(expected))
        seconds=time.monotonic()-start
        actual=all_ram(s)
        assert trace.read_bytes()==expected.tobytes() and actual==target,'second tick mismatch'
        assert [r[:2] for r in reads]==[(o,z) for o,z,_ in disk],'second disk mismatch'
        save(out/'outcome.json',dict(choice=choice,guest_key=key,before=pose(ram),after=pose(actual),
             crossed_this_tick=not pose(ram)['crossed'] and pose(actual)['crossed'],
             second_tokens=len(expected),second_seconds=seconds,second_disk_reads=len(reads),
             full_second_reference_tokens=full_count,second_ram_sha256=digest(actual)))
    serve(run)
if __name__=='__main__':main()
