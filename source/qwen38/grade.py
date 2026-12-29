from monitor import root
from assess import path
import json
import numpy as np
def read(p):
    return json.loads(p.read_text())
def high(xy):
    return int(np.max(np.argmin(np.sum((np.asarray(path)-np.asarray(xy)[:,None])**2,axis=2),axis=1)))
def main():
    allrows=[];progress={};arms=['f','sda','afw','d.s','df','s.a','wwdd..f','aaassw']
    for p in arms:
        progress[p]={}
        for mode in ['base','suppress','rescue']:
            data=read(root/f'{mode}-{p}.json')
            rows=data['events'];xy=np.asarray([r[:2] for r in rows])
            progress[p][mode]=[high(xy),rows[-1][3],len(rows)-1]
            for fork in data['forks']:
                t=fork['t'];target=np.array(fork['target'])
                n=min(16,len(fork['control'])-1,len(rows)-1-t)
                begin=xy[t];control=np.array(fork['control'][n]);after=xy[t+n]
                assert np.allclose(begin,fork['control'][0])
                allrows.append(dict(prefix=p,t=t,n=n,before=float(np.linalg.norm(begin-xy[max(0,t-4)])),escape=float(np.linalg.norm(after-begin)),control=float(np.linalg.norm(control-begin)),advantage=float(np.linalg.norm(control-target)-np.linalg.norm(after-target))))
    for p in root.glob('atlas-*-*.json'):
        _,mode,prefix=p.stem.split('-')
        rows=read(p)
        progress.setdefault(prefix,{})['atlas-'+mode]=[high([r[1:3] for r in rows if r[0]>=0]),rows[-1][-3],rows[-1][0]]
    (root/'grades.json').write_text(json.dumps(dict(progress=progress,forks=allrows)))
    print(progress)
    for label,sel in [('all',allrows),('pre-stalled',[r for r in allrows if r['before']<2])]:
        print(label,len(sel),sum(r['advantage']>0 for r in sel),sum(r['escape']>8 for r in sel),sum(r['control']>8 for r in sel),np.median([r['advantage'] for r in sel]) if sel else '')
if __name__=='__main__':main()
