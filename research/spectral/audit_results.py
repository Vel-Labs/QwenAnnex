"""Standard library only. Pass the reviewed repository directory as argv[1]."""
import sys, pathlib, hashlib, json, statistics as st
root=pathlib.Path(sys.argv[1])/'results'
def read(prefix):
    f,=root.glob(prefix+'*.json')
    print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())
    d=json.loads(f.read_text())
    return d.get('models',d)
u,a,w,b,l,t=map(read,['univ','muse','recall_band_w','recall_band_a','front','qwen'])
for cond in ['pca_test','rot_test','rot_ood']:
    print('\n',cond,'model, hits, rows, signed ratio, magnitude ratio, max off, count off >= .5')
    hits=rows=large=n=0
    for name,m in u.items():
        mat=m[cond]['matrix_drop']
        diag=[row[i] for i,row in enumerate(mat)]
        off=[v for i,row in enumerate(mat) for j,v in enumerate(row) if i!=j]
        h=sum(row[i]==max(row) for i,row in enumerate(mat))
        assert h==m[cond]['hits']
        count=sum(v>=.5 for v in off)
        print(name,h,len(mat),round(st.mean(diag)/st.mean(off),2),round(st.mean(diag)/st.mean(map(abs,off)),2),max(off),count)
        hits+=h; rows+=len(mat); large+=count; n+=len(off)
    print('totals',hits,rows,large,n)
for name,m in w.items():
    print('\n',name)
    for section in [m['baseline_eval'],m['merged_verification']['eval']]:
        s=[section['S'+str(i)] for i in range(1,5)]
        wins=sum(round(v['acc_pct']*16/100) for v in s)
        print('inferred wins /64, %, mean NLL, prior6 %',wins,wins*100/64,st.mean(v['nll'] for v in s),st.mean(section[k]['acc_pct'] for k in section if k not in ['S1','S2','S3','S4']))
    x=m['timeline'][-1]
    d=m['d_model']; f=m['d_ff']; r=m['spec']['k']; num=len(m['target_layers'])
    print('writable/d, recall norm fraction squared, isotropic expectation', (d-5*r)/d,(x['recall_band_dw']/x['total_dw'])**2,r/(d-5*r))
    print('target parameters, four fp32 arrays (GB), batches before saturation-equivalent',d*f*num,d*f*num*16/1e9,(f-384)/64)
    print('steps, logged rank',[(e['steps_run'],e['null_rank']) for e in m['timeline']])
    for c in ['baseline_chat','merged_chat']:
        for key in ['cold_direct_12','assistant_direct_12','cold_think_12']:
            z=m[c][key]
            hits=sum(item['needle'].casefold() in item['text'].casefold() for item in z['samples'].values())
            print(c,key,'needle in text',hits,'logged',z['hits_total'])
        for mode in ['direct','think']:
            items=m[c]['scenarios_6']
            print(mode,'personal only',sum(v[mode+'_pass'] for k,v in items.items() if not k.startswith('Scen6')))
    for k in ['S1_Dog','S2_Sister','S3_Climb']:
        print(k,m['merged_chat']['cold_direct_12']['samples'][k])
    for z in [l,b]:
        for arm,run in z[name]['arms'].items():
            y=run['timeline'][-1]
            print(arm,'steps',sum(e['steps_run'] for e in run['timeline']),'acc, nll, prior recall',y.get('cum_acc',y.get('cum_learned_acc')),y.get('cum_nll',y.get('cum_learned_nll')),y['prior_recall_acc'],'merged',run.get('permanent_bf16_merged','unspecified'))
            if 'chat_eval' in run:
                ce=run['chat_eval']
                print('direct & think hits /8',ce['direct_hits_total'],ce['think_hits_total'])
for name in ['baseline_cold','merged_cold','baseline_asst','merged_asst']:
    items=a[name]['items'].values()
    print(name, 'nonempty answers',sum(bool(v['answer'].strip()) for v in items))
    for ctrl in (False,True):
        vals=[v for v in items if v['is_control']==ctrl]
        print('control',ctrl,'recorded hits',sum(v['think_hit'] for v in vals),'/',len(vals),'raw keyword presence',sum(any(k.casefold() in v['think'].casefold() for k in v['keywords']) for v in vals))
views=[x for y in t['traces'].values() for z in ['rot','pca'] for x in y[z]]
print('identical Reasoning and Thinking',sum(x['band_density'][2]==x['band_density'][3] for x in views),'/',len(views))
for cond in ['pca_test','rot_test','rot_ood']:
    print(cond,'logged vs positive-part ratio and error of positive-part denominator')
    for name,m in u.items():
        z=m[cond]
        mat=z['matrix_drop']
        den=st.mean(max(0,v) for i,row in enumerate(mat) for j,v in enumerate(row) if i!=j)
        diag=st.mean(row[i] for i,row in enumerate(mat))
        print(name,z['selectivity_ratio'],round(diag/den,3),round(abs(den-z['mean_off_drop']),7))
