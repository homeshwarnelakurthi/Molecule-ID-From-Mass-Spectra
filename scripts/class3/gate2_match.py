"""Official-metric match flags for generated candidates (cached). match.py OUT [topn]"""
import sys, os, pickle, numpy as np, pandas as pd, time
from multiprocessing import Pool
R='D:/Enveda CASMI 2026/'
sys.path.insert(0,R+'scripts')
def _init():
    import casmi_metric as cm, warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); cm.install_dependencies()
    global CM; CM=cm
def _canon(s): return CM.canonicalize_smiles_to_ik14(s)
def _hac(s): return CM.heavy_atom_composition(s)
def load_cache(O):
    p=O+'/match_cache.pkl'
    return pickle.load(open(p,'rb')) if os.path.exists(p) else {'ans':{}, 'canon':{}, 'hac':{}}
def ensure(O, pairs, sol_smiles, procs=6):
    """pairs: iterable of (molecule_id, smiles). Returns dict (mid, smiles)->bool; updates the disk cache."""
    C=load_cache(O); pairs=list(set(pairs))
    with Pool(procs, initializer=_init) as pool:
        need=[m for m in {m for m,_ in pairs} if m not in C['ans']]
        if need:
            flat=[(m,x) for m in need for x in str(sol_smiles[m]).split(',') if x]
            ca=pool.map(_canon,[x for _,x in flat],chunksize=20); ha=pool.map(_hac,[x for _,x in flat],chunksize=50)
            for m in need: C['ans'][m]=(set(),set())
            for (m,_),c,h in zip(flat,ca,ha):
                if c: C['ans'][m][0].add(c)
                if h: C['ans'][m][1].add(h)
        us=[s for s in {s for _,s in pairs} if s not in C['hac']]
        for s,h in zip(us,pool.map(_hac,us,chunksize=200)): C['hac'][s]=h
        todo=list({s for m,s in pairs if C['hac'][s] in C['ans'][m][1] and s not in C['canon']})
        print('canonicalising',len(todo),flush=True)
        for s,c in zip(todo,pool.map(_canon,todo,chunksize=20)): C['canon'][s]=c
    pickle.dump(C,open(O+'/match_cache.pkl','wb'))
    return {(m,s):(C['hac'][s] in C['ans'][m][1] and C['canon'].get(s) in C['ans'][m][0]) for m,s in pairs}
if __name__=='__main__':
    O=sys.argv[1]; topn=int(sys.argv[2]) if len(sys.argv)>2 else 12
    t=time.time()
    sol=pd.read_csv(R+'data/holdout/solution.csv').set_index('molecule_id').smiles
    A=pd.read_parquet(O+'/gen_agg.parquet'); F=pd.read_parquet(O+'/feats_slim.parquet',columns=['molecule_id','ik14'])
    A['in_db']=pd.MultiIndex.from_frame(A[['molecule_id','ik14']]).isin(pd.MultiIndex.from_frame(F))
    A=A.sort_values(['molecule_id','variant','gen_score'],ascending=[True,True,False])
    t1=A.groupby(['molecule_id','variant']).head(topn); t2=A[~A.in_db].groupby(['molecule_id','variant']).head(topn)
    P=pd.concat([t1,t2,A[A.answer]])[['molecule_id','smiles']].drop_duplicates()
    print('pairs',len(P))
    r=ensure(O,list(map(tuple,P.values)),sol)
    print('matches',sum(r.values()),'of',len(r),time.time()-t)
