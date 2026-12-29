"""Exercise installed public commands. The verifier gets only the install root and output directory."""
import hashlib,json,os,subprocess,sys,zipfile
from pathlib import Path
from time import perf_counter
from PIL import Image
I=Path(sys.argv[1]).resolve();O=Path(sys.argv[2]).resolve();O.mkdir()
sys.path.insert(0,str(I))
from oracle_source import Oracle
from controller import save
def read(p):return json.loads(p.read_text())
def run(label,args,commands=None):
    t=perf_counter()
    with (O/(label+'.log')).open('w') as log:
        subprocess.run([str(I/'annex'),*map(str,args)],input=commands,text=True,cwd=O,stdout=log,stderr=subprocess.STDOUT,check=True)
    return perf_counter()-t
def game(label,start,commands,manual=False):
    run(label,['game',start,label]+(['--manual-only'] if manual else []),commands)
    return read(O/label/'session.json')
def sha(b):return hashlib.sha256(b).hexdigest()
def turns(s):return [r for r in s['events'] if r['action']=='tick']
w=game('mirror-write','doorway','save doorway.zip\nquit\n',True)
keys='auto\nstep\ntake\nkey .\nkey d\nquit\n'
r=game('mirror-resume','doorway.zip',keys)
c=game('mirror-uninterrupted','doorway',keys)
assert len({w['pid'],r['pid'],c['pid']})==3
def mirror_evidence(session):
    return [(row['key'], row['source'], row['hashes'], row['lcd']) for row in turns(session)]
assert mirror_evidence(r)==mirror_evidence(c)
assert [t['key'] for t in turns(r)]==['e','.','d']
assert turns(r)[0]['source']=='Qwen 4' and turns(r)[-1]['source']=='manual'
for name,row in zip(['before','use','wait'],[r['events'][0],*turns(r)[:2]]):
    assert row['lcd']==sha((I/'fixtures'/(name+'.bin')).read_bytes())
reply=read(O/'mirror-resume/choice-2-response.json')['choices'][0]['message']['content'].strip()
assert reply=='USE'
actual=Image.open(O/'mirror-resume/choice-2.png')
assert actual.tobytes()==Image.open(O/'mirror-resume/000-screen.png').resize((128,96),Image.Resampling.NEAREST).tobytes()
opening='key w\nkey a\nkey w\nkey w\nkey d\n'
w=game('compact-write','new',opening+'save compact.zip\nquit\n',True)
r=game('compact-resume','compact.zip','auto\nstep\nstep\ntake\nkey d\nquit\n')
legacy=game('legacy',I/'fixtures/compact-v1.zip','key d\nquit\n',True)
assert legacy['events'][0]['hashes']==w['events'][-1]['hashes']==r['events'][0]['hashes']
assert [row['source'] for row in turns(r)]==['Qwen 4','Qwen 4','manual']
oracle=Oracle();rec={k:(I/'fixtures/cold'/(k+'.bin')).read_bytes() for k in ('ram','state','frame','console','disk')}
for row in turns(w)+turns(r):
    rec=oracle.advance(rec,row['key']);assert row['hashes']=={k:sha(v) for k,v in rec.items()}
assert turns(r)[-1]['key']=='d'
summary=dict(mirror_keys=[t['key'] for t in turns(c)],compact_keys=[t['key'] for t in turns(r)],documents={})
save(O/'verification.json',summary)
for doc,expected_pages in [('cups',8),('blank-2023',11),('1099',8),('bashbug',1),('builtins',17)]:
    pdf=I/'fixtures'/(doc+'.pdf');card=doc+'.npz';idx=doc+'-index'
    seconds=run(idx,['index',pdf,idx,'--card',card]);index=read(O/idx/'results.json')
    assert index['rows']==list(range(1,expected_pages+1))
    pages=[1];page=1
    for delta in [1]*(18 if doc=='builtins' else 11)+[-1]*4:
        page=max(1,min(expected_pages,page+delta));pages.append(page)
    looks=0
    for narrow in (True,False):
        label=f'{doc}-'+('narrow' if narrow else 'normal')
        selected=pages[int(not narrow)::2]
        run(label,['recall',pdf,label,'--card',card,'--pages',*selected]+(['--narrow'] if narrow else []))
        result=read(O/label/'results.json');assert result['pid']!=index['pid']
        assert [x['entry'] for x in result['rows']]==selected
        looks+=sum(x['second_look'] for x in result['rows'])
    summary['documents'][doc]=dict(entries=expected_pages,correct=len(pages),second_looks=looks,index_seconds=seconds)
    save(O/'verification.json',summary)
run('empty',['recall',I/'fixtures/1099.pdf','empty','--empty','--pages',3,6,'--narrow'])
assert all(x['entry'] is None and x['second_look'] for x in read(O/'empty/results.json')['rows'])
summary['empty_correct']=2;save(O/'verification.json',summary)
print(json.dumps(summary,indent=2))
