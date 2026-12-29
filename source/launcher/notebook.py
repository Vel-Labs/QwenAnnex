import ctypes as ct, os, json
import numpy as np
from pathlib import Path
from PIL import Image
from safetensors.numpy import load_file
R=Path(__file__).resolve().parent
def normalized(grid):
    return grid/np.maximum(np.linalg.norm(grid,axis=-1,keepdims=True),1e-9)
class Four:
    def __init__(self):
        self.lib=ct.CDLL(str(R/'runtime/metal-encoder.dylib'))
        self.lib.start_encoder.argtypes=[ct.c_char_p,ct.c_char_p];self.lib.start_encoder.restype=ct.c_void_p
        self.lib.encode.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int]
        pkg=R/'weights';roles=json.loads((R/'components.json').read_text())['components']
        self.ctx=self.lib.start_encoder(*[os.fsencode(pkg/roles[k]) for k in ('language','vision')])
        if not self.ctx:raise RuntimeError('projector load failed')
    def grid(self,rgb):
        out=np.empty((1024,2049),np.float32)
        n=self.lib.encode(self.ctx,rgb.ctypes.data,out.ctypes.data,len(out))
        assert 0<n<=len(out)
        return normalized(out[:n,1:])
def header(im):
    return im.crop((0,0,im.width,im.height//4))
def feature(model,img):
    rgb=np.ascontiguousarray(img.resize((256,192),Image.Resampling.LANCZOS),dtype=np.uint8)
    return model.grid(rgb)
def distance(a,b):
    return np.mean(np.sum(np.square(a-b),axis=-1),axis=-1)
def eligible(bank,query,tolerance):
    dist=distance(bank,query)
    return np.flatnonzero(dist<=tolerance).tolist(),dist.tolist()
class Port:
    def __init__(self,model):
        self.model=model
        self.bank={k:[] for k in ('full','top','ft','tt')}
    def match(self,img,part):
        f=feature(self.model,header(img) if part=='top' else img)
        return self.candidates(f,part)
    def candidates(self,f,part):
        b=self.bank
        if len(b[part])==0:return []
        return eligible(np.asarray(b[part]),f,np.asarray(b['ft' if part=='full' else 'tt']))[0]
    def admit(self,img,redraw):
        f=feature(self.model,img)
        candidates=self.candidates(f,'full')
        if candidates:return None
        h=feature(self.model,header(img))
        for key,vec,other,tol in [('full',f,redraw,'ft'),('top',h,header(redraw),'tt')]:
            self.bank[key].append(vec)
            self.bank[tol].append(max(.003,4*float(distance(vec,feature(self.model,other)))))
        return len(self.bank['full'])
    def write(self,p):np.savez_compressed(p,**self.bank)
    def load(self,p):
        with np.load(p) as z:self.bank={k:z[k] for k in self.bank}

class Detail(Port):
    def __init__(self,model):
        super().__init__(model)
        self.bank.update(full_tiles=[],top_tiles=[],top_noise=[])
        weights=load_file(R/'runtime/detail.safetensors')
        self.cut=float(weights['detail_threshold'].item())
        self.count=int(weights['detail_count'].item())
    def tiles(self,img):
        a=np.asarray(img.convert('L').resize((320,416),Image.Resampling.LANCZOS),np.uint8)
        return a.reshape(13,32,10,32).transpose(0,2,1,3).reshape(130,1024)
    def diff(self,a,b):
        tile=np.mean(((a.astype(np.float32)-b)/255.)**2,axis=-1)
        return np.mean(np.sort(tile,axis=-1)[...,-self.count:],axis=-1)
    def choices(self,img,part,vec):
        candidates=self.candidates(vec,part)
        tiles=self.tiles(img)
        return [i for i in candidates if self.diff(self.bank[part+'_tiles'][i],tiles)<=
                (max(self.cut,2*self.bank['top_noise'][i]) if part=='top' else self.cut)]
    def match(self,img,part):
        view=header(img) if part=='top' else img
        return self.choices(view,part,feature(self.model,view))
    def admit(self,img,redraw):
        f=feature(self.model,img)
        if self.choices(img,'full',f):return None
        top=header(img);other=header(redraw)
        h=feature(self.model,top)
        for key,vec,view,confirm,tol in [('full',f,img,redraw,'ft'),('top',h,top,other,'tt')]:
            self.bank[key].append(vec)
            self.bank[tol].append(max(.003,4*float(distance(vec,feature(self.model,confirm)))))
            self.bank[key+'_tiles'].append(self.tiles(view))
        self.bank['top_noise'].append(self.diff(self.tiles(top),self.tiles(other)))
        return len(self.bank['full'])
