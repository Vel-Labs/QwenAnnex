import argparse,hashlib,json,os,sys,time,zipfile
from pathlib import Path
from time import perf_counter
HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("ANNEX_BASE",HERE.parent/"005-saved-exit")).resolve()
sys.path.insert(0,str(ROOT))
from guest_runtime import Guest,PACKAGE
from controller import infer,save
KEYS={"ADVANCE":"w"*16,"LEFT":"a"*5+"w"*7,"RIGHT":"d"*5+"w"*7,"TURN_AROUND":"d"*18,"USE":"e"+"."*12,"BACK":"s"*8}
def sha(b):return hashlib.sha256(b).hexdigest()
def play(boot):
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--size",type=int,default=96)
    parser.add_argument("--limit",type=int,default=80)
    parser.add_argument("--style",choices=["one","plan","landmarks","memory"],default="one")
    args=parser.parse_args()
    folder=args.folder;folder.mkdir()
    game=Guest()
    try:
        with zipfile.ZipFile(ROOT/"saved-game.zip") as z:
            ram,state=z.read("ram.bin"),z.read("state.bin")
        game.dll.restore(game.handle,ram,state)
        rec=dict(ram=ram,state=state,frame=ram[624:1392])
        terminal=(ROOT/"intermission-reference.bin").read_bytes()
        setup=dict(card_sha256=sha((ROOT/"saved-game.zip").read_bytes()),mode="live-screen",blocks=KEYS,size=args.size,limit=args.limit,style=args.style,load_s=boot)
        save(folder/"run.json",setup)
        blocks=KEYS if args.style!="landmarks" else {"FORWARD":"w"*20,"LEFT":"a"*7+"w"*8,"RIGHT":"d"*7+"w"*8,"HANDLE":"e"+"."*16}
        if args.style=="memory":
            blocks={"STRAIGHT":"w"*32,"BEND_LEFT":"a"*9+"w"*18,"BEND_RIGHT":"d"*9+"w"*18,"INTERACT":"e"+"."*12+"w"*12,"REVERSE":"d"*18+"w"*12}
        setup["blocks"]=blocks
        setup["vision_device_requested"]=os.environ.get("ANNEX_VISION_DEVICE","cpu")
        save(folder/"run.json",setup)
        recent=[]
        actions=[];keys=[];reason="budget";visits={}
        with (folder/"frames.bin").open("wb") as frames,(folder/"turns.jsonl").open("w",1) as ticks,(folder/"decisions.jsonl").open("w",1) as decisions:
            frames.write(rec["frame"])
            for i in range(args.limit):
                name=f"decision-{i:03d}";image=folder/(name+".png")
                from PIL import Image
                import numpy as np
                rgb=game.palette[np.frombuffer(rec["frame"],np.uint8)].reshape(24,32,3).astype(np.uint8)
                Image.fromarray(rgb).resize((args.size,args.size*3//4),Image.Resampling.NEAREST).save(image)
                visits[sha(rec["frame"])]=visits.get(sha(rec["frame"]),0)+1
                prompt="Finish the maze and activate the level exit. Choose the next movement from this live first-person screen. ADVANCE walks forward. LEFT or RIGHT turns and moves forward. TURN_AROUND pivots. BACK retreats. USE opens a closed door or activates the exit panel. Explore corridors. When a move repeats without changing the scene, try a different direction. Recent moves: "+(", ".join(actions[-5:]) or "none")+"."
                if args.style=="landmarks":
                    from PIL import ImageDraw
                    now=Image.open(image).resize((128,96),Image.Resampling.NEAREST)
                    gallery=Image.open(HERE/"landmarks.png").copy()
                    gallery.paste(now,(0,22));ImageDraw.Draw(gallery).text((5,5),"LIVE VIEW",fill="white")
                    gallery.save(image)
                    prompt="Play through the level. The large image at left is your current live view. The numbered small images show successive landmarks from a different walk through the level, in reading order. Steer toward the next recognizable area. FORWARD walks. LEFT and RIGHT turn then advance. HANDLE activates a closed door or the exit panel. Choose three controls for the live view. Last controls: "+(", ".join(actions[-5:]) or "none")+"."
                if args.style=="memory":
                    from PIL import ImageDraw
                    current=Image.open(image).copy()
                    strip=Image.new("RGB",(292,110),(24,28,32));d=ImageDraw.Draw(strip)
                    strip.paste(current.resize((120,90),Image.Resampling.NEAREST),(0,17));d.text((2,1),"NOW",fill="white")
                    for n,(past,key) in enumerate(recent[-3:]):
                        strip.paste(past.resize((54,42),Image.Resampling.NEAREST),(124+56*n,32))
                        d.text((124+56*n,77),key[:7],fill="white")
                    strip.save(image)
                    prompt="You are exploring Freedoom E1M1. The large view is NOW. Small views show earlier screens and the actual controls you chose. Find a route to the level exit. Compare appearances. Head for new rooms. Follow the left side of a corridor at uncertain branches. Avoid repeating an ineffective turn. STRAIGHT walks forward, BEND_LEFT or BEND_RIGHT turns and walks, REVERSE turns around and walks, INTERACT uses a nearby door or exit switch then advances. Choose exactly one control for NOW."
                unit="("+" | ".join(json.dumps(x) for x in blocks)+")"
                if args.style in ("plan","landmarks"):prompt+=" Choose three movements in order, separated by spaces."
                req=dict(messages=[dict(role="user",content=[dict(type="image_url",image_url=dict(url=image.name)),dict(type="text",text=prompt)])],temperature=0,seed=1,max_tokens=24,grammar="root ::= "+(' " " '.join([unit]*3) if args.style in ("plan","landmarks") else unit),chat_template_kwargs={"enable_thinking":False})
                if args.style=="memory":req.update(temperature=.65,top_p=.95,seed=411+i)
                before=perf_counter();reply=infer(req,folder,name)["content"].strip();elapsed=perf_counter()-before
                plan=reply.split();assert len(plan)==(3 if args.style in ("plan","landmarks") else 1) and all(k in blocks for k in plan)
                if args.style=="memory":recent.append((current,plan[0]))
                start_tick=len(keys);t0=perf_counter()
                for action in plan:
                    actions.append(action)
                    for key in blocks[action]:
                        prev=rec["frame"];rec=game.advance(key);keys.append(key);frames.write(rec["frame"])
                        ticks.write(json.dumps(dict(turn=len(keys),key=key,before=sha(prev),sha256={k:sha(b) for k,b in rec.items()},decision=i))+"\n")
                        if rec["frame"]==terminal:reason="visual intermission match";break
                    if reason!="budget":break
                row=dict(index=i,first_tick=start_tick+1,turns=len(keys)-start_tick,choices=plan,inference_s=elapsed,guest_and_log_s=perf_counter()-t0)
                decisions.write(json.dumps(row)+"\n");print(folder,i,reply,len(keys),round(elapsed,2),flush=True)
                if reason!="budget":break
                if visits.get(sha(rec["frame"]),0)>=4:
                    reason="repeated identical decision screen";break
                if len(keys)>=(1500 if args.style=="memory" else 1000):break
        for k,b in rec.items():(folder/(k+".bin")).write_bytes(b)
        game.screenshot(rec,folder/"final.png")
        (folder/"keys.txt").write_text("".join(keys)+"\n")
        save(folder/"outcome.json",dict(turns=len(keys),reason=reason))
    finally:game.dll.destroy(game.handle)
