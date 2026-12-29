import argparse,json,sys,time,zipfile
from pathlib import Path
import numpy as np
import torch
from steering import Guest,ROOT,sha,save,infer
sys.path.insert(0,str(Path(__file__).resolve().parent/'teaching'))
from adapter import Head,ALPHABET
def run(out,head,seed=None,temp=1.0,native_turns=False,freeze=False):
    out.mkdir();start=time.perf_counter();torch.set_num_threads(1);net=Head()
    if head.name.startswith("context-"):
        from context_head import ContextHead
        net=ContextHead()
    net.load_state_dict(torch.load(head,weights_only=True,map_location='cpu'));net.eval()
    g=Guest()
    try:
        with zipfile.ZipFile(ROOT/'saved-game.zip') as z:ram,state=z.read('ram.bin'),z.read('state.bin')
        g.dll.restore(g.handle,ram,state);rec=dict(frame=ram[624:1392])
        initial=rec["frame"]
        terminal=(ROOT/'intermission-reference.bin').read_bytes()
        save(out/'run.json',dict(card_sha256=sha((ROOT/'saved-game.zip').read_bytes()),mode="hybrid-steering" if native_turns else "trained-patch-head",seed=seed,temperature=temp,frozen_frame=freeze,head_sha256=sha(head.read_bytes()),load_s=time.perf_counter()-start))
        rng=np.random.default_rng(seed);gates=iter((48,200,350,500));gate=next(gates,None);keys=[];h=None;prev=7;reason="budget"
        with (out/'turns.jsonl').open('w') as ticks,(out/'frames.bin').open('wb') as frames,torch.inference_mode():
            frames.write(rec['frame'])
            for i in range(1150):
                before=rec['frame'];t=time.perf_counter()
                img=torch.from_numpy(np.frombuffer(initial if freeze else before,np.uint8).copy()).reshape(1,1,24,32)
                logits,h=net(img,torch.tensor([[prev]]),h);scores=logits.flatten().numpy()
                if seed is None:prev=int(logits.argmax())
                else:
                    prob=np.exp((scores-scores.max())/temp);prev=int(rng.choice(len(prob),p=prob/prob.sum()))
                key=ALPHABET[prev]
                sampled=key;source="trained visual head"
                if native_turns and gate is not None and i>=gate and key in "ad":
                    name=f"steer-{i+1}";g.screenshot(rec,out/(name+".png"))
                    q="Steer this first-person player toward the level exit. Inspect the currently visible passage. Pick the direction to take now: LEFT turns left, RIGHT turns right, FORWARD moves ahead. Return one direction."
                    req=dict(messages=[dict(role="user",content=[dict(type="image_url",image_url=dict(url=name+".png")),dict(type="text",text=q)])],temperature=0,seed=1,max_tokens=8,grammar='root ::= "LEFT" | "RIGHT" | "FORWARD"',chat_template_kwargs={"enable_thinking":False})
                    choice=infer(req,out,name)["content"].strip()
                    key={"LEFT":"a","RIGHT":"d","FORWARD":"w"}[choice];prev=ALPHABET.index(key)
                    source="native Qwen 4 screenshot";gate=next(gates,None)
                    print(out,i+1,choice,"sampled",sampled,flush=True)
                dt=time.perf_counter()-t;t=time.perf_counter();rec=g.advance(key);guest_s=time.perf_counter()-t
                keys.append(key);frames.write(rec['frame'])
                ticks.write(json.dumps(dict(turn=i+1,key=key,source=source,sampled=sampled,before=sha(before),sha256={k:sha(v) for k,v in rec.items()},scores=logits.flatten().tolist(),inference_s=dt,guest_s=guest_s))+'\n')
                if len(keys)%64==0:print(out.name,"through tick",len(keys),"".join(keys[-64:]),flush=True)
                if rec['frame']==terminal:reason='visual intermission match';break
        for k,b in rec.items():(out/(k+'.bin')).write_bytes(b)
        g.screenshot(rec,out/'final.png');(out/'keys.txt').write_text(''.join(keys)+'\n')
        save(out/'outcome.json',dict(turns=len(keys),reason=reason))
    finally:g.dll.destroy(g.handle)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('head',type=Path);p.add_argument('--seed',type=int);p.add_argument('--temperature',type=float,default=1.);p.add_argument('--native-turns',action='store_true');p.add_argument('--freeze',action='store_true');a=p.parse_args();run(a.out,a.head,a.seed,a.temperature,a.native_turns,a.freeze)
