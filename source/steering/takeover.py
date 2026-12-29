"""Run a saved QwenOS game from pixels and persisted navigation state."""
import argparse
import sys
import subprocess
import hashlib
import json
import zipfile
from pathlib import Path
import httpx
import numpy as np
from guest_runtime import ROOT, Guest
from controller import infer, save
from navigation import Navigation

KEYS="wasdef."
GRAMMAR='root ::= [wasdef.]'
PROMPT="""Select one Freedoom key for the next display tick. The navigator uses the current rendered frames and the accepted controls to steer toward the exit. Apply its recommended key. Output only the key.
Navigator: w
Key: w
Navigator: .
Key: .
Navigator: e
Key: e
Navigator: {advice}
Key:"""
def digest(data):
    return hashlib.sha256(data).hexdigest()

def sight(g,record,out,name,prompt,options):
    g.screenshot(record,out/(name+".png"))
    content=[{"type":"image_url","image_url":{"url":name+".png"}},{"type":"text","text":prompt}]
    request=dict(messages=[dict(role="user",content=content)],temperature=0,seed=1,max_tokens=7,
                 grammar="root ::= "+" | ".join(json.dumps(x) for x in options),chat_template_kwargs={"enable_thinking":False})
    return infer(request,out,name)["content"].strip()

def visual_match(record,out,index):
    frame=out/f"exit-{index}.bin"
    embedding=frame.with_suffix(".npy")
    frame.write_bytes(record["frame"])
    with (out/"vision.log").open("a") as log:
        subprocess.run([sys.executable,str(ROOT/"vision_status.py"),str(frame),str(embedding)],stdout=log,stderr=log,check=True)
    reference=np.load(ROOT/"readout/intermission.npy")
    v=np.load(embedding)
    distance=float(np.sum((reference-v)**2))
    save(out/f"exit-{index}.json",dict(squared_distance=distance,threshold=1e-6))
    return distance<1e-6

def episode(out,card,mode,budget,stop_rule="embedding"):
    out.mkdir(parents=True)
    g=Guest()
    try:
        with zipfile.ZipFile(card) as z:
            meta=json.loads(z.read("manifest.json"))
            fields={k:z.read(k+ext) for k,ext in [('ram','.bin'),('state','.bin'),('navigation','.json')]}
            for k,b in fields.items():
                if digest(b)!=meta[k]:raise ValueError(f"Invalid card {k}")
            manifest=json.loads((ROOT/"components.json").read_text())
            for k in ["disk","drom"]:
                if meta["identity"][k]!=manifest["sha256"][k+".bin"]:raise ValueError("Incompatible game media")
        g.dll.restore(g.handle,fields["ram"],fields["state"])
        record=dict(frame=fields["ram"][624:1392],ram=fields["ram"],state=fields["state"])
        nav=Navigation(ROOT/'checkpoint')
        nav.resume(json.loads(fields["navigation"]))
        save(out/"run.json",dict(card_sha256=digest(card.read_bytes()),mode=mode,budget=budget,stop_rule=stop_rule,motor_template=PROMPT,grammar=GRAMMAR))
        reference=(ROOT/"intermission-reference.bin").read_bytes()
        keys=[]; reason="budget"; inspections=0
        with (out/"turns.jsonl").open("w",1) as log,(out/"frames.bin").open("wb") as frames,httpx.Client(timeout=300) as client:
            frames.write(record["frame"])
            for index in range(budget+1):
                if stop_rule=="embedding" and (index==0 or (nav.net.inspect_exit() and sum(a!=b for a,b in zip(record["frame"],reference))<384)):
                    if visual_match(record,out,index):
                        reason="Qwen 4 intermission embedding";break
                if stop_rule=="caption" and (index==0 or (nav.net.inspect_exit() and record["frame"]==reference)):
                    status=sight(g,record,out,f"status-{index}","Inspect this Freedoom screen. PLAY means the first-person level is active. DONE means the level-complete intermission screen is visible. Return the screen state.",["PLAY","DONE"])
                    if status=="DONE":
                        reason="model called done";break
                if index==budget:break
                before=record["frame"]
                if mode=="direct":
                    key=sight(g,record,out,f"key-{index}","Play this first-person game toward the level exit. Choose one movement input: w forward, s back, a left turn, d right turn, e use, f fire, . idle. Reply with one character.",list(KEYS))
                    detail=dict(source="Qwen 4 vision and language")
                elif mode=="switch-pilot":
                    proposal=nav.action(False)
                    if proposal=="e" and nav.net.inspect_exit():
                        if inspections>=6:
                            reason="visual decision budget";break
                        inspections+=1
                        choices={"USE":"e","FORWARD":"w","LEFT":"a","RIGHT":"d","BACK":"s","WAIT":".","FIRE":"f"}
                        choice=sight(g,record,out,f"key-{index}",
                            "Finish this Freedoom level. Inspect the current first-person screen and pick your next key. USE operates a nearby door or switch. FORWARD and BACK move. LEFT and RIGHT turn. WAIT lets a transition finish. FIRE shoots. Return one control.",
                            list(choices))
                        key=choices[choice]
                        detail=dict(source="Qwen 4 independent visual key",choice=choice)
                    else:
                        key=proposal
                        detail=dict(source="compiled navigator")
                else:
                    advice=nav.action(False)
                    payload=dict(prompt=PROMPT.format(advice=advice),grammar=GRAMMAR,temperature=0,seed=1,n_predict=1,cache_prompt=True,return_tokens=True)
                    reply=client.post("http://127.0.0.1:18442/completion",json=payload)
                    reply.raise_for_status()
                    data=reply.json();key=data["content"]
                    detail=dict(source="Qwen 4 language with navigation advice",advice=advice,
                                response={k:data[k] for k in ["content","tokens","id","model","timings"] if k in data})
                if key not in list(KEYS):raise ValueError(f"Invalid action {key!r}")
                record=g.advance(key)
                nav.update(np.frombuffer(before,np.uint8),key,np.frombuffer(record["frame"],np.uint8))
                keys.append(key); frames.write(record["frame"])
                log.write(json.dumps(dict(turn=index+1,key=key,before=digest(before),sha256={k:digest(b) for k,b in record.items()},**detail))+"\n")
                if detail["source"]=="Qwen 4 independent visual key":
                    print(out.name,"tick",len(keys),detail["choice"],"guest key",key,flush=True)
                if len(keys)%100==0:print(out.name,len(keys),flush=True)
        for k,b in record.items():(out/(k+".bin")).write_bytes(b)
        g.screenshot(record,out/"final.png")
        (out/"keys.txt").write_text("".join(keys)+"\n")
        save(out/"outcome.json",dict(reason=reason,turns=len(keys)))
        print(out.name,len(keys),reason,flush=True)
    finally:g.dll.destroy(g.handle)

def play():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--card",type=Path,default=ROOT/"saved-game.zip")
    p.add_argument("--mode",choices=["direct","assisted","screen-plan","switch-pilot"],default="switch-pilot")
    p.add_argument("--stop-rule",choices=["embedding","caption"],default="embedding")
    p.add_argument("--budget",type=int,default=1000)
    a=p.parse_args()
    if a.mode=="screen-plan":
        from screen_pilot import run
        run(a.output,a.card)
    else:
        episode(a.output,a.card,a.mode,a.budget,a.stop_rule)
