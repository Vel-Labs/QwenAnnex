import setup_local
import io,json
import numpy as np
import torch
from safetensors.numpy import load_file
class Navigation:
    def __init__(self,checkpoint):
        torch.set_num_threads(3)
        raw=load_file(checkpoint/'navigation-program.safetensors')['navigation.program'].tobytes()
        self.net=torch.jit.load(io.BytesIO(raw)).eval()
    def update(self,before,k,after):
        def tensor(x):return torch.from_numpy(np.array(x,copy=True))
        with torch.inference_mode():self.net.update(tensor(before),ord(k),tensor(after))
    def snapshot(self):
        return {k:getattr(self.net,k).tolist() for k in ['xy','v','yaw','ages','t','tick','guide']}
    def resume(self,s):
        for k in self.snapshot():
            v=getattr(self.net,k);new=torch.tensor(s[k],dtype=v.dtype)
            if new.shape!=v.shape:raise ValueError('Invalid navigation state')
            v.copy_(new)
    def action(self,terminal):
        with torch.inference_mode():return chr(self.net.action(terminal))
