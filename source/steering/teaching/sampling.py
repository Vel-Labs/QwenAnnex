"""Best-of-N diagnostic in the reference game. No teacher, route labels, or navigator at play time."""
import os, argparse,hashlib,json,sys,time,zipfile
from pathlib import Path
import numpy as np
import torch
from adapter import Head,ALPHABET
R=Path(__file__).resolve().parent
BASE=Path(os.environ.get("ANNEX_BASE",R.parents[1]/"005-saved-exit"))
sys.path.insert(0,str(BASE))
from verify_exit import Oracle
def choose(scores,rng,temp):
    prob=np.exp((scores-scores.max())/temp);return int(rng.choice(len(prob),p=prob/prob.sum()))
def run(out,head,n):
    out.mkdir();oracle=Oracle();torch.set_num_threads(1);net=Head().eval()
    net.load_state_dict(torch.load(head,map_location='cpu',weights_only=True))
    with zipfile.ZipFile(BASE/'saved-game.zip') as z:entry={k:z.read(k+'.bin') for k in ('state','ram')}
    goal=(BASE/'intermission-reference.bin').read_bytes();start=time.perf_counter()
    with torch.inference_mode():
        for seed in range(n):
            rec=entry;keys=[];frames=[rec['ram'][624:1392]];h=None;prev=7;rng=np.random.default_rng(seed);temp=[.5,.8,1.1][seed%3]
            for i in range(1150):
                img=torch.from_numpy(np.frombuffer(frames[-1],np.uint8).copy()).reshape(1,1,24,32)
                logits,h=net(img,torch.tensor([[prev]]),h)
                prev=choose(logits.flatten().numpy(),rng,temp);k=ALPHABET[prev];keys.append(k)
                rec=oracle.advance(rec,k);frames.append(rec['frame'])
                if rec['frame']==goal:break
            gs=int.from_bytes(rec['ram'][1464:1468],"little")
            np.savez_compressed(out/f"seed-{seed:03d}.npz",frames=np.frombuffer(b''.join(frames),np.uint8).reshape(-1,768),keys=''.join(keys),gamestate=gs,temperature=temp,ram=np.frombuffer(rec['ram'],np.uint8),state=np.frombuffer(rec['state'],np.uint8))
            print(seed,temp,len(keys),gs,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('head',type=Path);p.add_argument('n',type=int);a=p.parse_args();run(a.out,a.head,a.n)
