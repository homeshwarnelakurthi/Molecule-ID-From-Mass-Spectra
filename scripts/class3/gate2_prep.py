import sys, numpy as np, pandas as pd, pyarrow.parquet as pq, time
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
R='D:/Enveda CASMI 2026/'; O=sys.argv[1]
sys.path.insert(0,R+'scripts/class3'); sys.path.insert(0,R+'scripts/baseline')
from analog import nsteps
sol=pd.read_csv(R+'data/holdout/solution_meta.csv')
t=time.time()
# base v7 list -> ik14
S=pd.read_csv(R+'kaggle_pkg/out_holdout_eval_pf2/oof_stage2_frag_analog.csv')
rows=[]
cache={}
for m,s in zip(S.molecule_id,S.smiles):
    if not isinstance(s,str): continue
    for i,x in enumerate(s.split(';')):
        if x not in cache:
            mol=Chem.MolFromSmiles(x); cache[x]=Chem.MolToInchiKey(mol)[:14] if mol else None
        rows.append((m,i+1,cache[x],x))
B=pd.DataFrame(rows,columns=['molecule_id','r','ik14','smiles'])
B.to_parquet(O+'/base_v7.parquet'); print('base',B.shape,time.time()-t)
pm=pd.read_csv(R+'kaggle_pkg/out_holdout_eval_pf2/per_molecule_stage2_frag_analog.csv').set_index('molecule_id')
a=B.merge(sol[['molecule_id','ik14']].rename(columns={'ik14':'ans'}),on='molecule_id'); a=a[a.ik14==a.ans].groupby('molecule_id').r.min()
rr=(1/a).reindex(pm.index).fillna(0); print('rr repro max abs diff',(rr-pm.rr).abs().max(), 'dups in list',B.duplicated(['molecule_id','ik14']).sum(), 'none ik',B.ik14.isna().sum())
# gen aggregate
G=pd.read_parquet(R+'kaggle_pkg_analog/out_v2/gen_all.parquet')
cls=sol.set_index('molecule_id').sim_class
G['cls']=cls.reindex(G.molecule_id).values
G=G[(G.cls==3)|(G.variant=='lenient')]
G.loc[G.cls!=3,'variant']='all'
G['steps']=G['mod'].map(nsteps)
G['lib_s']=np.where(G.kind=='lib',G.seed_score,0.0); G['db_s']=np.where(G.kind=='db',G.seed_score,-5.0)
G['lib_seed']=np.where(G.kind=='lib',G.seed,None); 
G['lib1']=np.where((G.kind=='lib')&(G.steps==1),G.seed_score,0.0)
A=(G.groupby(['molecule_id','variant','ik14']).agg(smiles=('smiles','first'),fp_ll=('fp_ll','max'),n_seed=('seed','nunique'),
   n_lib=('lib_seed','nunique'),lib_s=('lib_s','max'),lib1=('lib1','max'),db_s=('db_s','max'),steps=('steps','min'),answer=('answer','max'),
   mod=('mod','first')).reset_index())
A['n_db']=A.n_seed-A.n_lib
A['gen_score']=A.fp_ll+20*np.log1p(A.n_seed)+120*A.lib_s-10*(A.steps-1)
A.to_parquet(O+'/gen_agg.parquet'); print('agg',A.shape,time.time()-t)
F=pq.read_table(R+'kaggle_pkg/out_holdout_eval_pf2/feats_holdout_pc_fp_oof.parquet',columns=['molecule_id','ik14','model_score','lib_max','fp_ll','fp_cos','in_train','in_pubchem','in_coconut','in_lotus','n_cands']).to_pandas()
F=F.sort_values(['molecule_id','model_score'],ascending=[True,False]).drop_duplicates(['molecule_id','ik14'])
F.to_parquet(O+'/feats_slim.parquet'); print('F',F.shape,time.time()-t)
W=pd.read_parquet(R+'kaggle_pkg/out_fwd_holdout/oof_stage2_fwd.parquet')
W=W.sort_values(['molecule_id','final_score'],ascending=[True,False]).drop_duplicates(['molecule_id','ik14'])
W['r']=W.groupby('molecule_id').cumcount()+1
W[W.r<=30].to_parquet(O+'/base_fwd.parquet')
