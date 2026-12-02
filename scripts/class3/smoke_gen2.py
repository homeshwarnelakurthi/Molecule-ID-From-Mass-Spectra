"""Smoke/consistency check for gen_tier2.insert on cached holdout data (offline, light); optional --generate for 3 molecules."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'D:/Enveda CASMI 2026/scripts/baseline')
import gen_tier2 as g2
R='D:/Enveda CASMI 2026/'; O=R+'data/holdout_lenient/gate2/'
sol=pd.read_csv(R+'data/holdout/solution_meta.csv').set_index('molecule_id')
B=pd.read_parquet(O+'base_v7.parquet'); F=pd.read_parquet(O+'feats_slim.parquet'); A=pd.read_parquet(O+'gen_agg.parquet')
pm=pd.read_csv(R+'kaggle_pkg/out_holdout_eval_pf2/per_molecule_stage2_frag_analog.csv').set_index('molecule_id').rr
# DB table: first-stage feats rows restricted to base-list ik14s, score = -rank so insert() reproduces the v7 order
F=F.merge(B[['molecule_id','ik14','r']],on=['molecule_id','ik14'],how='left')
F['cand_id']=0; score=-F.r.fillna(999).to_numpy(float)
smi=B.set_index(['molecule_id','ik14']).smiles
sm=lambda d: pd.Series([smi.get((m,i),'?') for m,i in zip(d.molecule_id,d.ik14)],index=d.index)
G=A[(A.variant=='all')|(A.variant=='medium')].copy()
gg=G.groupby('molecule_id').gen_score; G['gz']=(G.gen_score-gg.transform('mean'))/(gg.transform('std')+1e-6)
T=g2.insert(F,score,G,sm)
assert T.groupby('molecule_id').size().max()<=25 and not T.duplicated(['molecule_id','ik14']).any()
print('rows',len(T),'molecules',T.molecule_id.nunique())
# gate respects K: first K=2/3 DB entries unchanged
b3=B[B.r<=2].set_index(['molecule_id','r']).ik14; t=T.assign(r=T.groupby('molecule_id').cumcount()+1)
t2=t[t.r<=2].set_index(['molecule_id','r']).ik14; print('top-2 DB entries preserved:',(b3==t2.reindex(b3.index)).mean())
# rr with the official-metric answer set: true ik14 plus the DB entry that the official v7 score matched
bl=B.sort_values('r').groupby('molecule_id').ik14.apply(list)
aset={m:{sol.at[m,'ik14']}|({bl[m][int(round(1/pm[m]))-1]} if pm[m]>0 else set()) for m in sol.index}
t=T.assign(r=T.groupby('molecule_id').cumcount()+1)
t['a']=[ik in aset[m] for m,ik in zip(t.molecule_id,t.ik14)]
ra=t[t.a].groupby('molecule_id').r.min(); rr=(1/ra).reindex(sol.index).fillna(0); b=pm.reindex(sol.index); c=sol.sim_class
for k in (1,2): print('class',k,'delta rr vs v7',round((rr-b)[c==k].mean(),4))
if '--generate' in sys.argv:
    import time; t0=time.time()
    mols=sol[sol.sim_class==3].index[:3].tolist()+sol[sol.sim_class==1].index[:2].tolist()
    Gen=g2.generate(R+'data/holdout/test.parquet','holdout2',R+'data/work/holdout2/fpnet.pt',holdout_fix=True,mols=mols)
    print(Gen.groupby('molecule_id').size(),Gen.columns.tolist(),time.time()-t0)
