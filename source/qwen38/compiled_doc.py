from setup_local import root
import sys,subprocess,json
import doc_test as old
from validated_experiment import Vision,run,mx,Screen
from transfer import RecallControls
ck=root/'checkpoint-compiled';out=root/'compiled-doc'
class Reader(Screen):
    def __init__(self,name,layout,pdf):
        self.dir=out/name;self.dir.mkdir();self.seq=0
        self.p=subprocess.Popen([str(old.source/'viewer'),str(pdf),str(self.dir),layout],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
def probe(vis,w,name,layout,pdf,note,save=False):
    view=Reader(name,layout,pdf);ctl=RecallControls(w,note);rows=[]
    try:
        _,img=view.view('OBS',1450);last=vis.feature(img,'full')
        for t in range(5):
            k=ctl.next();p,img=view.view('ABC'[k],1450);new=vis.feature(img,'full')
            moved,stop=ctl.update(k,last,new);rows.append([k,moved,p.stem]);last=new
            if ctl.proofs.item()>=2:
                if save:(out/'controls.json').write_text(json.dumps(dict(key=ctl.bound.item(),source='cups',observations=[r[-1] for r in rows if r[1]])))
                break
            if stop:break
    finally:view.close()
    (view.dir/'trial.json').write_text(json.dumps(rows))
if __name__=='__main__':
    mode=sys.argv[1];vis=Vision(ck);w=mx.load(str(ck/'document-memory.safetensors'));w.update(mx.load(str(ck/'document-detail.safetensors')))
    manual=out/'diff.pdf'
    try:
        if mode in ['scan','reopen']:run(vis,w,'diff',mode,reader=Reader(mode,'-.+',manual),card=out/'pages.npz',budget=64)
        elif mode=='learn':probe(vis,w,'learn','.+-',old.source/'source/cups.pdf',-1,True)
        else:
            note=json.loads((out/'controls.json').read_text())['key']
            for layout,tag in [('.+-','same'),('-.+','changed')]:
                for key,name in [(-1,'blank'),(note,'memory')]:probe(vis,w,tag+'-'+name,layout,manual,key)
    finally:vis.loop.close()
