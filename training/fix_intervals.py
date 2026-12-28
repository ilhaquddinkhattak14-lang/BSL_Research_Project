"""Intervals over signs for the corrected AR rollout and the selected guidance weights (reads outputs/baselines/fixes.json).

    ..\\train_env\\Scripts\\python.exe fix_intervals.py
"""
import json,sys,numpy as np
B='outputs/'
g=lambda p,k=None:json.load(open(B+p,encoding='utf8'))
y=np.load(B+'generated/signllm.npz')['labels']; w=np.bincount(y,minlength=60).astype(float)
m={k:g(f'results/{k}.json')['metrics'] for k in('gnn_lstm','gcdm','gcdm_minilm','gcdm_clip','signllm')}
names=list(m['gcdm']['bt2_top1_per_gloss'])
import csv
f=g('baselines/fixes.json'); m['ar_fixed']=f['signllm_gated']
for k in f:
    if '_w' in k and 'bt2_top1' in f[k]: m[k]=f[k]
import tomllib
rows=list(csv.DictReader(open('data/gloss_meanings.csv',encoding='utf8')))
gl=[r['gloss'] for r in sorted(rows,key=lambda r:int(r['label_id']))]
idx=np.random.default_rng(0).integers(0,60,(5000,60))
acc={k:np.array([v['bt2_top1_per_gloss'][x] for x in gl]) for k,v in m.items()}
def ci(d): return [round(100*float(v),1) for v in ((d*w).sum()/w.sum(),*np.percentile((d[idx]*w[idx]).sum(1)/w[idx].sum(1),[2.5,97.5]))]
for k in acc: print(k,ci(acc[k]),'signs missed',int((acc[k]<.5).sum()))
for k in acc:
    if k!='ar_fixed': print(k,'- ar_fixed',ci(acc[k]-acc['ar_fixed']))
for k in acc:
    if '_w' in k: print(k,'- base',ci(acc[k]-acc[k.rsplit('_w',1)[0]]))
