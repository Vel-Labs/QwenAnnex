"""Offline teacher. Generate other starts using the guest interpreter and a geometric route."""
import os, argparse,hashlib,json,math,multiprocessing as mp,random,struct,sys,time,zipfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
BASE=Path(os.environ.get("ANNEX_BASE",HERE.parents[1]/"005-saved-exit"))
sys.path.insert(0,str(BASE))
from verify_exit import Oracle
SRC=HERE/"reference"
PATH=json.loads((SRC/"path.json").read_text())
def pose(ram):
    mo=struct.unpack_from('<I',ram,1728)[0]
    x,y=struct.unpack_from('<ii',ram,mo)
    return x/65536,y/65536,struct.unpack_from('<I',ram,mo+24)[0]*360/2**32
def generate(seed,policy=None,teacher_prob=1.0,output=None):
    rng=random.Random(seed);oracle=Oracle()
    rec={k:(SRC/"personal"/(k+".bin")).read_bytes() for k in ("ram","state","frame")}
    prefix=''.join(rng.choice('assddww..') for _ in range(rng.randint(2,17)))
    for k in prefix:rec=oracle.advance(rec,k)
    with zipfile.ZipFile(BASE/"saved-game.zip") as z:
        if rec['ram']==z.read('ram.bin'):return None
    idx=min(range(len(PATH)),key=lambda i:math.dist(pose(rec['ram'])[:2],PATH[i]))
    last=-1;stuck=0;last_use=-100;gate=0;frames=[];labels=[];actual=[];sizes=[]
    h=None;previous=7
    for t in range(1150):
        ram=rec['ram'];x,y,a=pose(ram)
        if struct.unpack_from('<I',ram,1464)[0]==1 or struct.unpack_from('<I',ram,1732)[0]!=0:break
        idx=min(range(idx,min(idx+30,len(PATH))),key=lambda j:math.dist((x,y),PATH[j]))
        aim=PATH[min(idx+12,len(PATH)-1)] if idx<len(PATH)-3 else (-400,1296)
        if idx>=len(PATH)-42 and gate<2 and y>=1360:
            pts=[(-224,1440),(-224,1352)]
            if math.dist((x,y),pts[gate])<18:gate+=1
            if gate<2:aim=pts[gate]
        if idx>len(PATH)-34 and y<1370:aim=(-400,1296)
        bearing=(math.degrees(math.atan2(aim[1]-y,aim[0]-x))-a+180)%360-180
        stuck=stuck+1 if idx==last else 0;last=idx
        if abs(bearing)>9:k='a' if bearing>0 else 'd'
        elif math.dist((x,y),(-400,1296))<52:k='e' if t%2==0 else '.'
        elif stuck>=5 and t-last_use>=44:k='e'
        else:k='w'
        if policy is None:
            applied=rng.choice('adw') if rng.random()<0.035 else k
        else:
            import torch
            from adapter import ALPHABET
            with torch.no_grad():
                img=torch.from_numpy(np.frombuffer(rec['frame'],np.uint8).copy()).reshape(1,1,24,32)
                logits,h=policy(img,torch.tensor([[previous]]),h)
                own=ALPHABET[int(logits.argmax())]
            applied=k if rng.random()<teacher_prob else own
            previous=ALPHABET.index(applied)
        if applied=='e':last_use=t
        frames.append(rec['frame']);labels.append(k);actual.append(applied)
        rec=oracle.advance(rec,applied)
    out=(output or HERE/"data")/f"{seed:04d}.npz"
    np.savez_compressed(out,frames=np.frombuffer(b''.join(frames),np.uint8).reshape(-1,24,32),labels=''.join(labels),keys=''.join(actual),prefix=prefix,finish=int.from_bytes(rec['ram'][1464:1468],"little")==1)
    return seed,len(labels),int.from_bytes(rec['ram'][1464:1468],"little")
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=80);args=p.parse_args()
    (HERE/'data').mkdir(exist_ok=True)
    with mp.get_context('spawn').Pool(2) as pool:
        for v in pool.imap_unordered(generate,range(args.count)):print(v,flush=True)
