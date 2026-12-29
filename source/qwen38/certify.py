from setup_local import root,src
from verify132 import build,read,acts,cold,zipstate,digest,mapping,sym
import struct,json,tempfile,zipfile,hashlib
from pathlib import Path
def log(arm):
    return [json.loads(s) for s in next((root/'verified-terminal'/arm).glob('turns-*')).read_text().splitlines()]
def audit():
    cert={};screens=[]
    with tempfile.TemporaryDirectory() as tmp:
        fn=build(Path(tmp));cert['cold']=cold(fn)
        coldrows=[r for r in log('create') if r.get('event')=='opening']
        journal=json.loads((src/'cold/events.json').read_text())
        assert [(x['key'],x['frame']) for x in coldrows]==[(k,h['frame']) for k,h in journal]
        first=next(root.parent.glob('103-*'))/'verified/cold/display';rec=read(first)
        screens.append(('First Freedoom display','Cold boot from power-on',rec['frame'],16))
        for i,(k,h) in enumerate(journal[1:]):
            rec=acts(fn,rec,k);assert digest(rec['frame'])==h['frame']
            screens.append(('Recorded D-pad opening',f'Original input {i+1} of 83',rec['frame'],1))
        for arm in ['create','interrupt','finish']:
            rec=read(src/'personal') if arm=='create' else zipstate(root/'verified-terminal/create/checkpoint-card.zip')
            rows=log(arm);rows=rows[next(i for i,e in enumerate(rows) if e.get('event')=='start'):]
            assert digest(rec['ram'][624:1392])==rows[0]['frame']
            moves=[];stop=None
            if arm=='finish':screens.append(('Resumed game','/finish the level for me',rec['ram'][624:1392],20))
            for e in rows[1:]:
                assert digest(rec['ram'][624:1392])==e['input_frame']
                if e.get('event')=='auto_stop':
                    stop=[e['action'],struct.unpack_from('<I',rec['ram'],sym['gamestate'])[0]]
                    if arm=='finish':screens.append(('Level complete','QwenAuto returned control',rec['ram'][624:1392],24))
                    continue
                k=mapping[e['action']];rec=acts(fn,rec,k);assert digest(rec['frame'])==e['output_frame']
                moves.append([k,e['authority']])
                if arm=='create':screens.append(('Manual D-pad',f'Player input {len(moves)} of 7',rec['frame'],5))
                if arm=='finish' and e['authority']=='human':screens.append(('Manual D-pad','Right accepted after completion',rec['frame'],20))
                elif arm=='finish' and len(moves)%2==0:screens.append(('QwenAuto',f"{e['action'].capitalize()}   ·   decision {len(moves)}",rec['frame'],1))
            assert all(rec[n]==v for n,v in zipstate(root/f'verified-terminal/{arm}/checkpoint-card.zip').items())
            cert[arm]=dict(moves=len(moves),human=sum(x[1]=='human' for x in moves),stop=stop,last=moves[-1])
        assert cert['create']['human']==7 and cert['finish']['stop']==['done',1] and cert['finish']['moves']==723
        assert cert['finish']['last']==['d','human'] and cert['interrupt']['last']==['d','human'] and cert['interrupt']['stop'] is None
        for p in ['exact','f','df']:
            test=json.loads((root/f'verified-full-{p}.json').read_text());rec=read(src/'personal')
            for k in (p if p!='exact' else ''):rec=acts(fn,rec,k)
            for k,h in test['keys']:
                rec=acts(fn,rec,k);assert digest(rec['frame'])==h
            assert struct.unpack_from('<I',rec['ram'],sym['gamestate'])[0]==test['gs']==1 and test['stop']=='done'
            rec=acts(fn,rec,'d');assert digest(rec['ram'])==test['returned']
            cert[p]=len(test['keys'])
    (root/'certificate.json').write_text(json.dumps(cert,indent=2))
    from PIL import Image,ImageDraw,ImageFont
    import subprocess
    palette=(next(root.parent.glob('130-*'))/'exit/palette.bin').read_bytes()
    font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',20);bold=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf',24)
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','560x478','-framerate','16','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'QwenAuto handoff.mp4')],stdin=subprocess.PIPE)
    for title,label,frame,n in screens:
        img=Image.frombytes('P',(32,24),frame);img.putpalette(palette)
        base=Image.new('RGB',(560,478),'#11181d');d=ImageDraw.Draw(base);d.text((24,9),title,font=bold,fill='white')
        base.paste(img.convert('RGB').resize((512,384),Image.Resampling.NEAREST),(24,47));d.text((24,440),label,font=font,fill='#daf1ed')
        proc.stdin.write(base.tobytes()*n)
    proc.stdin.close();assert proc.wait()==0;print(cert)
if __name__=='__main__':audit()
