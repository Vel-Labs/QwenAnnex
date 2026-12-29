"""Compile the game navigation readout and its observation update as tensor methods."""
import math
import torch
from torch import nn,Tensor
from navigation import Net

class Circuit(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.network=Net(True)
        self.network.load_state_dict({k:torch.from_numpy(v) for k,v in w.items() if k.startswith(('readout.','encoder.'))})
        for k in ['path','views','spots','gray','xy','v','yaw','ages','t']:
            self.register_buffer(k,torch.from_numpy(w[k]).clone())
        self.register_buffer('tick',torch.zeros(1,dtype=torch.int64))
        # route index, gate, stuck ticks, last Use and policy clock
        self.register_buffer('guide',torch.tensor([0,0,0,-100,0]))
        self.register_buffer('keyvals',torch.tensor([97,100,119,115]))
    @torch.jit.export
    def update(self,before:Tensor,key:int,after:Tensor):
        self.ages.copy_(torch.where(self.keyvals==key,0,torch.clamp(self.ages+1,max=30)))
        active=(self.ages<5).long()
        self.t.copy_(torch.where((active[0]+active[1])>0,self.t+1,0))
        dyaw=float(active[0]-active[1])*(1.7578125 if int(self.t[0])<=5 else 7.03125)
        self.yaw.copy_(torch.remainder(self.yaw+dyaw,360.))
        a=float(self.yaw[0])*math.pi/180.
        c=math.cos(a);s=math.sin(a)
        unit=torch.tensor([c,s],dtype=torch.float64)
        self.v.copy_(self.v*.93365+1.14454*float(active[2]-active[3])*unit)
        body=torch.stack((c*self.v[0]+s*self.v[1],-s*self.v[0]+c*self.v[1]))/16.
        x=torch.cat((body,unit,torch.tensor([dyaw/8]),torch.clamp(self.ages,max=6).double()/6,torch.clamp(self.t,max=8).double()/8)).float().reshape(1,10)
        left=self.gray[before.long().reshape(24,32)[:18]]
        right=self.gray[after.long().reshape(24,32)[:18]]
        z=torch.stack((left,right,right-left)).unsqueeze(0)
        d=self.network(x,z)[0].double()
        self.xy.add_(torch.stack((c*d[0]-s*d[1],s*d[0]+c*d[1])))
        self.tick.add_(1)
        if int(self.tick[0])%3==0:
            dist=torch.linalg.vector_norm(self.spots[:,:2]-self.xy,dim=1)
            ang=torch.abs(torch.remainder(self.spots[:,2]-self.yaw+180,360.)-180)
            ids=torch.nonzero((dist<110)&(ang<18)).flatten()
            if ids.numel()>0:
                view=right.reshape(9,2,16,2).mean((1,3)).flatten()
                pix=torch.abs(self.views[ids]-view).mean(1)
                rank=pix+.025*(dist[ids]/75)**2+.02*(ang[ids]/18)**2
                j=int(torch.argmin(rank))
                if float(pix[j])<.11:self.xy.add_(.55*(self.spots[ids[j],:2]-self.xy))
    @torch.jit.export
    def inspect_exit(self)->bool:
        return int(self.guide[0])>=335 and int(self.guide[4]-self.guide[3])<=8
    @torch.jit.export
    def action(self,terminal:bool)->int:
        if terminal and self.inspect_exit():return 33
        old=int(self.guide[0]);n=len(self.path)
        idx=old+int(torch.argmin(torch.sum((self.path[old:min(old+30,n)]-self.xy)**2,dim=1)))
        gate=int(self.guide[1]);stuck=int(self.guide[2])+1 if old==idx else 0
        exit_xy=torch.tensor([-400.,1296.],dtype=torch.float64)
        aim=self.path[min(idx+12,n-1)].double() if idx<n-3 else exit_xy
        if idx>=n-42 and gate<2 and float(self.xy[1])>=1360:
            points=torch.tensor([[-224.,1440.],[-224.,1352.]],dtype=torch.float64)
            if float(torch.linalg.vector_norm(self.xy-points[gate]))<18:gate+=1
            if gate<2:aim=points[gate]
        if idx>n-34 and float(self.xy[1])<1370:aim=exit_xy
        vec=aim-self.xy
        err=(math.atan2(float(vec[1]),float(vec[0]))*180/math.pi-float(self.yaw[0])+180)%360-180
        time=int(self.guide[4]);last=int(self.guide[3])
        if abs(err)>9:key=97 if err>0 else 100
        elif float(torch.linalg.vector_norm(self.xy-exit_xy))<52:key=101 if time%2==0 else 46
        elif stuck>=5 and time-last>=44:key=101
        else:key=119
        self.guide.copy_(torch.tensor([idx,gate,stuck,time if key==101 else last,time+1]))
        return key
