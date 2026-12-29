"""Task-specific causal steering readout on a frozen subset of Qwen 4's patch projection."""
import os
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from safetensors.numpy import load_file
from weights import GGUF
ALPHABET="wadse.f"
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        g=GGUF()
        kernels=g.get('v.patch_embd.weight')+g.get('v.patch_embd.weight.1')
        folded=kernels.reshape(1152,3,2,8,2,8).sum((3,5))
        # Fixed set determined by the frozen projection, before seeing task labels.
        ids=np.argsort((folded**2).sum((1,2,3)))[-32:]
        self.register_buffer("weight",torch.from_numpy(folded[ids].copy()))
        self.register_buffer("bias",torch.from_numpy(g.get('v.patch_embd.bias')[ids].copy()))
        pal=load_file(Path(os.environ.get("ANNEX_BASE",Path(__file__).resolve().parents[2]/"005-saved-exit"))/"checkpoint/annex.safetensors")["policy.palette"]
        self.register_buffer("palette",torch.from_numpy(pal.astype('float32')/127.5-1))
        self.layers=nn.Sequential(nn.GroupNorm(4,32),nn.GELU(),nn.Conv2d(32,32,3,padding=1,stride=2),nn.GroupNorm(4,32),nn.GELU(),nn.Conv2d(32,48,3,padding=1,stride=2),nn.GroupNorm(6,48),nn.GELU(),nn.Flatten(),nn.Linear(48*3*4,96),nn.LayerNorm(96),nn.GELU())
        self.move=nn.Embedding(8,16)
        self.rnn=nn.GRU(112,128,batch_first=True)
        self.read=nn.Linear(128,len(ALPHABET))
    def forward(self,frames,previous,h=None):
        b,t=previous.shape
        rgb=self.palette[frames.reshape(-1,24,32).long()].permute(0,3,1,2)
        patches=F.conv2d(rgb,self.weight,self.bias,stride=2)
        f=self.layers(patches).reshape(b,t,96)
        z,h=self.rnn(torch.cat((f,self.move(previous.long())),2),h)
        return self.read(z),h
