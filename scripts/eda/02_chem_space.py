"""Chemical-space descriptors for a per-library sample of unique structures (all of enveda-np-examples).

Output: research/eda_cache/structs.parquet  (unique ik14 x libs, smiles, formula)
        research/eda_cache/chem_desc.parquet (sampled structures with descriptors + group label)
        research/eda_cache/chem_fp.npy       (Morgan r2 2048 bit FPs, row-aligned with chem_desc)
"""
import sys, os, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Contrib.NP_Score import npscorer

sys.stdout.reconfigure(encoding='utf-8')
RDLogger.DisableLog('rdApp.*')
ROOT = 'D:/Enveda CASMI 2026'
OUT = f'{ROOT}/research/eda_cache'
N_PER_LIB = 3000
rng = np.random.default_rng(0)

pf = pq.ParquetFile(f'{ROOT}/data/train.parquet')
parts = []
for g in range(pf.metadata.num_row_groups):
    d = pf.read_row_group(g, columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'molecular_formula']).to_pandas()
    parts.append(d.drop_duplicates(['ingest_lib', 'inchikey14']))
lib_struct = pd.concat(parts).drop_duplicates(['ingest_lib', 'inchikey14'])
structs = lib_struct.groupby('inchikey14').agg(smiles=('normalized_smiles', 'first'), formula=('molecular_formula', 'first'),
                                               libs=('ingest_lib', lambda s: '|'.join(sorted(set(s)))), n_libs=('ingest_lib', 'nunique')).reset_index()
structs.to_parquet(f'{OUT}/structs.parquet')
lib_struct[['ingest_lib', 'inchikey14']].to_parquet(f'{OUT}/lib_struct.parquet')
print('unique structs', len(structs))

# sample per lib
samp = []
for lib, d in lib_struct.groupby('ingest_lib'):
    k = len(d) if lib == 'enveda-np-examples' else min(N_PER_LIB, len(d))
    samp.append(d.sample(k, random_state=0).assign(group=lib))
samp = pd.concat(samp, ignore_index=True)
print(samp.group.value_counts().to_string())

fscore = npscorer.readNPModel()
mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
rows, fps = [], []
t0 = time.time()
for smi, ik, grp in zip(samp.normalized_smiles, samp.inchikey14, samp.group):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    el = {}
    for a in m.GetAtoms():
        el[a.GetSymbol()] = el.get(a.GetSymbol(), 0) + 1
    hc = sum(a.GetTotalNumHs() for a in m.GetAtoms())
    nC = el.get('C', 0)
    rows.append(dict(inchikey14=ik, group=grp, mw=Descriptors.ExactMolWt(m), heavy=m.GetNumHeavyAtoms(),
                     np_score=npscorer.scoreMol(m, fscore), rings=rdMolDescriptors.CalcNumRings(m),
                     arom_rings=rdMolDescriptors.CalcNumAromaticRings(m), fsp3=rdMolDescriptors.CalcFractionCSP3(m),
                     hbd=rdMolDescriptors.CalcNumHBD(m), hba=rdMolDescriptors.CalcNumHBA(m),
                     n_stereo=len(Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)),
                     logp=Descriptors.MolLogP(m), tpsa=rdMolDescriptors.CalcTPSA(m),
                     nC=nC, nN=el.get('N', 0), nO=el.get('O', 0), nS=el.get('S', 0), nP=el.get('P', 0),
                     nHal=sum(el.get(x, 0) for x in ('F', 'Cl', 'Br', 'I')),
                     other_el=int(any(k not in ('C', 'H', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I') for k in el)),
                     charge=Chem.GetFormalCharge(m), O_C=el.get('O', 0) / max(nC, 1), N_C=el.get('N', 0) / max(nC, 1),
                     H_C=hc / max(nC, 1)))
    fp = np.zeros(2048, np.uint8)
    for b in mfg.GetFingerprint(m).GetOnBits():
        fp[b] = 1
    fps.append(fp)
desc = pd.DataFrame(rows)
desc.to_parquet(f'{OUT}/chem_desc.parquet')
np.save(f'{OUT}/chem_fp.npy', np.packbits(np.array(fps), axis=1))
print('desc', len(desc), time.time() - t0)
