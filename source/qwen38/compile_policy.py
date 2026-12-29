from setup_local import root
import io,torch,hashlib,json,os
import numpy as np
from safetensors.numpy import save_file
from circuit import Circuit
from navigation import weights
base=root/'checkpoint';out=root/'checkpoint-compiled'
m=torch.jit.script(Circuit(weights(base)).eval())
buf=io.BytesIO();torch.jit.save(m,buf);shard='navigation-program.safetensors'
out.mkdir()
for f in base.iterdir():
    if f.name not in ['freedoom.json','model.safetensors.index.json']:os.link(f,out/f.name)
raw=np.frombuffer(buf.getvalue(),np.uint8);save_file({'navigation.program':raw},out/shard)
ix=json.loads((base/'model.safetensors.index.json').read_text());ix['weight_map']['navigation.program']=shard;ix['metadata']['total_size']+=raw.nbytes
(out/'model.safetensors.index.json').write_text(json.dumps(ix))
meta=json.loads((base/'freedoom.json').read_text())
for n in [shard,'model.safetensors.index.json']:meta['sha256'][n]=hashlib.sha256((out/n).read_bytes()).hexdigest()
(out/'freedoom.json').write_text(json.dumps(meta))
