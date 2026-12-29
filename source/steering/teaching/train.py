import json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from adapter import Head,ALPHABET
R=Path(__file__).resolve().parent
def load(p):
    d=np.load(p)
    labels=np.array([ALPHABET.index(k) for k in str(d["labels"])],np.int64)
    prev=np.array([7]+[ALPHABET.index(k) for k in str(d["keys"])[:-1]],np.int64)
    return d["frames"],prev,labels
def main():
    import sys
    dagger=Path(sys.argv[1]) if len(sys.argv)>1 else None
    torch.manual_seed(846);rng=random.Random(846);torch.set_num_threads(2)
    files=sorted((R/'data').glob('*.npz'));assert len(files)==80
    train=[load(p) for p in files[:72]];val=[load(p) for p in files[72:]]
    if dagger:train += [load(p) for p in sorted(dagger.glob('*.npz'))]*2
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    net=Head().to(device);opt=torch.optim.AdamW(net.parameters(),lr=.0007);t0=time.monotonic()
    def batch(dataset):
        clips=[]
        for _ in range(16):
            f,p,y=rng.choice(dataset);i=rng.randrange(len(p)-48)
            clips.append((f[i:i+48],p[i:i+48],y[i:i+48]))
        return [torch.from_numpy(np.stack(xs)).to(device) for xs in zip(*clips)]
    if dagger:net.load_state_dict(torch.load(R/"head-1200.pt",map_location=device,weights_only=True))
    for step in range(1,1201):
        x,p,y=batch(train);scores,_=net(x,p)
        loss=F.cross_entropy(scores[:,8:].reshape(-1,len(ALPHABET)),y[:,8:].reshape(-1),weight=torch.tensor([1.,1.,1.,1.,3.,2.,1.],device=device))
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if step in [200,500,800,1200]:
            with torch.no_grad():
                acc=[]
                for _ in range(8):
                    x,p,y=batch(val);s,_=net(x,p);acc.append(float((s[:,8:].argmax(-1)==y[:,8:]).float().mean()))
            torch.save(net.cpu().state_dict(),R/((dagger.name+"-" if dagger else "")+f"head-{step}.pt"));net.to(device)
            print(step,float(loss.detach()),np.mean(acc),time.monotonic()-t0,flush=True)
if __name__=="__main__":main()
