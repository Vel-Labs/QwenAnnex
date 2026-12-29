"""Public entry point for the local Qwen Annex player and document notebook."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import shlex
import signal
import time
import sys
import tempfile
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import guest_runtime
from controller import save, infer
from lcd import decode
from notebook import Four, Detail
from viewer import Reader
from server import serve

ROOT=Path(__file__).resolve().parent
FIELDS=('ram','state','frame','console','disk')
def hashes(rec):
    return {k:hashlib.sha256(v).hexdigest() for k,v in rec.items()}

def read_card(path):
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('manifest.json'))
        if m.get('format') not in (1,2):raise ValueError('Unsupported game card format')
        variant=m['variant'] if m['format']==2 else 'compact'
        if variant not in ('compact','mirror'):raise ValueError('Unknown guest firmware')
        rec={k:z.read(k+'.bin') for k in FIELDS}
        if len(rec['ram'])!=32768 or len(rec['state'])!=136 or rec['frame']!=rec['ram'][624:1392] or hashes(rec)!=m['hashes']:
            raise ValueError('Game card failed state verification')
        panel=None
        if variant=='mirror':
            data=z.read('lcd.bin')
            if hashlib.sha256(data).hexdigest()!=m['lcd_sha256']:raise ValueError('LCD checksum mismatch')
            panel=np.frombuffer(data,np.uint8).reshape(240,320)
            if panel[5::10,5::10].tobytes()!=rec['frame']:raise ValueError('LCD and compact frame disagree')
    return variant,rec,panel

def write_card(path,variant,rec,panel,navigator=None):
    m=dict(format=2,variant=variant,mode='manual',hashes=hashes(rec))
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for k,v in rec.items():z.writestr(k+'.bin',v)
            if navigator is not None:
                from assisted import identity, program_hash
                nav=json.dumps(navigator.snapshot(),allow_nan=False).encode()
                m.update(mode='assisted',identity=identity(),navigation=hashlib.sha256(nav).hexdigest(),
                         navigator_program=program_hash())
                z.writestr('navigation.json',nav)
            if panel is not None:
                data=panel.tobytes();m['lcd_sha256']=hashlib.sha256(data).hexdigest();z.writestr('lcd.bin',data)
            z.writestr('manifest.json',json.dumps(m))
    os.replace(tmp.name,path)

def play(args):
    variant,rec,panel=('mirror' if args.start=='doorway' else 'compact',None,None)
    navigator=None
    if args.action=='assisted':
        from assisted import resume
        rec,navigator=resume(args.start,read_card)
    elif args.start not in ('new','doorway'):variant,rec,panel=read_card(args.start)
    guest_runtime.ROOT=ROOT/variant
    guest_runtime.PACKAGE=guest_runtime.ROOT/'checkpoint'
    g=guest_runtime.Guest()
    out=args.output
    try:
        out.mkdir()
        def tick(k):
            nonlocal panel
            if variant=='mirror':g.dll.keybyte(g.handle,ord('p'))
            record=g.advance(k)
            if variant=='mirror':
                panel,_=decode(record['console'],panel)
                if panel[5::10,5::10].tobytes()!=record['frame']:raise RuntimeError('Mirror sample mismatch')
            return record
        if variant=='mirror':
            g.dll.keybyte.argtypes=[ct.c_void_p,ct.c_ubyte];g.dll.keybyte.restype=None
        if rec is None:
            g.restore(ROOT/variant/'start')
            if variant=='mirror':rec=tick('.')
            else:
                for key,expected in json.loads((ROOT/variant/'boot.json').read_text()):
                    rec=tick(key)
                    if hashes(rec)!=expected:raise RuntimeError('Boot mismatch')
        else:g.dll.restore(g.handle,rec['ram'],rec['state'])
        auto=False;events=[]
        def log(action,**extra):
            row=dict(action=action,hashes=hashes(rec),**extra)
            if panel is not None:
                row['lcd']=hashlib.sha256(panel.tobytes()).hexdigest()
                Image.fromarray(g.palette[panel].astype(np.uint8)).save(out/f'{len(events):03}-lcd.png')
            g.screenshot(rec,out/f'{len(events):03}-screen.png')
            events.append(row);save(out/'session.json',dict(pid=os.getpid(),variant=variant,events=events))
        log('ready')
        def run_navigator():
            nonlocal navigator,rec
            from assisted import drive
            def assisted_tick(key):
                nonlocal rec
                rec=tick(key)
                return rec
            interrupted=False
            def interrupt(signum,frame):
                nonlocal interrupted
                interrupted=True
            previous_handler=signal.signal(signal.SIGINT,interrupt)
            try:
                print('Assisted play. Press Ctrl-C to pause at a tick boundary.',flush=True)
                rec,reason,turns=drive(navigator,rec,g.palette,assisted_tick,log,args.max_turns,lambda:interrupted,args.guest_pose,args.close_waypoint)
            finally:
                signal.signal(signal.SIGINT,previous_handler)
            if reason=='visual intermission':
                navigator=None
            log('handback',reason=reason,turn=turns,mode='manual')
            print(f'{reason} after {turns} assisted ticks. Manual controls ready.',flush=True)
        if navigator is not None:
            run_navigator()
        print('Commands: key w/a/s/d/e/f/. | auto | step | take | resume | save PATH | quit',flush=True)
        for line in sys.stdin:
            command=shlex.split(line)
            if not command:continue
            if command==['resume'] and navigator is not None:
                run_navigator();continue
            if command==['quit']:log('quit');break
            if command==['auto'] and not args.manual_only:auto=True;log('auto');continue
            if command==['take']:auto=False;log('take');continue
            if command[0]=='save' and len(command)==2 and not auto:
                write_card(Path(command[1]),variant,rec,panel,navigator);log('save',navigator_saved=navigator is not None);continue
            if auto and command==['step']:
                name=f'choice-{len(events)}'
                rgb=g.palette[np.frombuffer(rec['frame'],np.uint8)].reshape(24,32,3).astype(np.uint8)
                doorway=variant=='mirror'
                Image.fromarray(rgb).resize((128,96) if doorway else (256,192),Image.Resampling.NEAREST).save(out/(name+'.png'))
                prompt=('You are playing a first-person game. Open the doorway in front of you. USE presses the handle once. WAIT lets a moving door rise. Choose your next key from the current screen.' if doorway else 'Explore this first-person level. Select one game key from the current view: w forward, a left, d right, e use.')
                moves={'USE':'e','WAIT':'.'} if doorway else {k:k for k in 'wade'}
                req=dict(messages=[dict(role='user',content=[dict(type='image_url',image_url=dict(url=name+'.png')),dict(type='text',text=prompt)])],temperature=0,seed=1,max_tokens=6 if doorway else 4,grammar='root ::= '+' | '.join(json.dumps(k) for k in moves),chat_template_kwargs={'enable_thinking':False})
                key=moves[infer(req,out,name)['content'].strip()];source='Qwen 4'
            elif not auto and len(command)==2 and command[0]=='key' and command[1] in list('wasdef.'):
                key=command[1];source='manual'
            else:raise ValueError('Command is unavailable in this control mode')
            before=rec['frame']
            started=time.perf_counter()
            rec=tick(key)
            if navigator is not None:
                navigator.update(np.frombuffer(before,np.uint8),key,np.frombuffer(rec['frame'],np.uint8))
            log('tick',key=key,source=source,navigator_observed=navigator is not None,
                guest_update_seconds=time.perf_counter()-started)
            print(source,key,flush=True)
    finally:g.dll.destroy(g.handle)

def document(args):
    out=args.output;out.mkdir()
    model=Four()
    try:
        bank=Detail(model);reader=Reader(ROOT/'runtime/pdf-viewer',args.pdf.resolve(),out/'views')
        try:
            rows=[]
            if args.action=='index':
                last=None
                for n in range(256):
                    img=reader.render('NEXT' if n else 'OBS',1450)
                    ident=hashlib.sha256(img.tobytes()).digest()
                    if ident==last:break
                    last=ident;rows.append(bank.admit(img,reader.render('OBS',1550)))
                else:raise RuntimeError('scan exceeded 256-page budget')
                with tempfile.NamedTemporaryFile(dir=args.card.parent,delete=False) as tmp:bank.write(tmp)
                os.replace(tmp.name,args.card)
            else:
                if args.card is not None:bank.load(args.card)
                for page in args.pages:
                    img=reader.show(page,1290)
                    # PDFKit clamps next-page actions at the end of a file.
                    # Validate the transport here, outside the model/readout.
                    if int((reader.output/'grade.tsv').read_text().splitlines()[-1].split()[1])!=page:
                        raise ValueError(f'PDF has no page {page}')
                    if args.narrow:img=img.crop((0,0,img.width,int(img.height*.4)))
                    top=bank.match(img,'top');look=len(top)!=1
                    hits=bank.match(reader.render('OBS',1550),'full') if look else top
                    rows.append(dict(requested_page=page,candidates=[x+1 for x in top],second_look=look,entry=hits[0]+1 if len(hits)==1 else None))
            save(out/'results.json',dict(pid=os.getpid(),rows=rows));print(json.dumps(rows))
        finally:reader.close()
    finally:
        model.lib.stop_encoder.argtypes=[ct.c_void_p];model.lib.stop_encoder.restype=None;model.lib.stop_encoder(model.ctx)

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    g=sub.add_parser('game',help='Manual play, native Auto, game cards and the Mirror doorway')
    g.add_argument('start',help='new, doorway, or a saved card path');g.add_argument('output',type=Path);g.add_argument('--manual-only',action='store_true')
    a=sub.add_parser('assisted',help='Resume the release navigator, play to intermission, then take manual controls')
    a.add_argument('start',help='Original release card with navigation state')
    a.add_argument('output',type=Path)
    a.add_argument('--max-turns',type=int,default=1200)
    a.add_argument('--guest-pose',action='store_true',help='Correct navigator position and heading from compact guest telemetry when position error reaches 16 map units')
    a.add_argument('--close-waypoint',action='store_true',help='Aim ordinary movement at a six-sample route lookahead')
    a.set_defaults(manual_only=True)
    for name in ('index','recall'):
        p=sub.add_parser(name,help=f'{name.capitalize()} a PDF with QwenMemoryCard');p.add_argument('pdf',type=Path);p.add_argument('output',type=Path)
        if name=='index':p.add_argument('--card',type=Path,required=True)
        else:
            group=p.add_mutually_exclusive_group(required=True);group.add_argument('--card',type=Path);group.add_argument('--empty',action='store_true')
            p.add_argument('--pages',type=int,nargs='+',required=True);p.add_argument('--narrow',action='store_true')
    args=parser.parse_args()
    if args.action=='recall' and min(args.pages)<1:parser.error('pages start at one')
    if args.action=='assisted' and args.max_turns<1:parser.error('max-turns must be positive')
    if args.action not in ('game','assisted'):document(args)
    elif args.manual_only:play(args)
    else:
        os.environ.update(ANNEX_WEIGHTS=str(ROOT/'weights'),ANNEX_CACHE_MIB='0',ANNEX_VISION_DEVICE='metal')
        serve(lambda elapsed:play(args))
if __name__=='__main__':main()
