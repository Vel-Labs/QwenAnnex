"""CPU-only diagnostics for Daniel Woods's ef60817. Run only on reviewed source."""
import sys, pathlib, runpy, torch
root=pathlib.Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
from spectral_writes import HighModeSpectralWriter, compute_causal_operators, PROBES_FIT, PROBES_TEST, PROBES_OOD
torch.set_num_threads(1)
print("torch",torch.__version__)
tests=runpy.run_path(str(root/'tests/test_spectral_writes.py'))
for n,f in tests.items():
    if n.startswith('test_'):
        f()
        print("PASS",n)
for s in [PROBES_FIT,PROBES_TEST,PROBES_OOD]:
    print({c:len(v) for c,v in s.items()})
Tiny=tests['_TinyLM']
torch.manual_seed(123)
m=Tiny()
probes={c:[([1,2,3,4],[5+i],[10+i]) for i in range(4)] for c in ['STYLE','SEMANTIC','RECALL']}
ops=compute_causal_operators(m,probes,torch.device('cpu'),active_layers=[1,2],batch_size=2)
print('operator norms in published end-to-end fixture', {k:v.norm().item() for k,v in ops.items()})
# Scale h at exactly the final prompt position. Gradient of the right/wrong
# log ratio w.r.t. scale at 1 equals g^T h there.
alpha=torch.tensor(1.,requires_grad=True)
def scale(mod,inputs,out):
    return torch.cat([out[:,:3],out[:,3:4]*alpha,out[:,4:]],1)
hooks=[m.blocks[i].register_forward_hook(scale) for i in [1,2]]
z=m(torch.tensor([[1,2,3,4]]))[0,-1]
print('last prompt position scale derivative for STYLE',torch.autograd.grad(z[5]-z[10],alpha)[0].item())
for h in hooks:h.remove()
def norm(parts):
    return torch.cat([x.flatten() for x in parts]).norm().item()
for seed in [3,11,29]:
    torch.manual_seed(seed)
    m=Tiny().bfloat16()
    Q=torch.linalg.qr(torch.randn(48,48))[0]
    P=Q[:,:24]
    writer=HighModeSpectralWriter(m,[1,2,3],P_prot=P,lr=0.00035)
    seqs=lambda:[torch.randint(1,63,(12,)).tolist() for _ in range(8)]
    writer.calibrate_u_base(seqs(),rank=16)
    U=dict(writer.U_keys)
    writer.write_batch(seqs(),n_steps=8,grow_nullspace_rank=8)
    writer.merge_into_weights()
    actual={i:p.weight.detach().float()-writer.W0[i] for i,p in writer.target_projs}
    print('seed',seed,'internal stats after growth',writer.measure_protected_drift())
    for name,d in [('fp32_accumulator',writer.dW),('actual_bf16_delta',actual)]:
        print(name,'norm %.7g protected %.7g old_keys %.7g'%(norm(d.values()),norm(P.T@v for v in d.values()),norm(v@U[i] for i,v in d.items())))
for d in (PROBES_FIT,PROBES_TEST,PROBES_OOD):
    print('thinking markers', {k:sum('<think>' in x[0] for x in v) for k,v in d.items()})
for nm,key in [('persona_facts_64','PERSONA_FACT_BATCHES_64'),('facts_64','BATCHES_64')]:
    seq=runpy.run_path(str(root/'experiments'/(nm+'.py')))[key]
    print(nm,[len(b) for b in seq],'case-insensitive prompt substrings in training',sum(s[1].lower() in s[0].lower() for b in seq for s in b))
