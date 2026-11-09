"""Build a structure-level, class-simulating holdout for Enveda CASMI 2026.

Writes data/holdout/ (see research/validation_design.md for the protocol):

  test.parquet               query spectra grouped as pseudo-molecules, same schema as data/test.parquet
  solution.csv               molecule_id,smiles,Usage  (feeds scripts/casmi_metric.py::score)
  solution_meta.csv          molecule_id -> ik14, sim_class, source, split, draw, flags (NEVER feed to a model)
  holdout_structures.csv     one row per held-out structure
  train_exclude_rows.npy     global row indices of data/train.parquet that must be dropped from the
                             reference library AND from every training set (int64, sorted)
  exclude_ik14_full.txt      structures whose spectra are ALL removed (class 2/3 answers + class-3 neighbours)
  candidate_exclude.csv      molecule_id, ik14, tanimoto: candidates that must be removed from the pool of
                             that class-3 molecule (answer + train-structure neighbours, Tc >= --tc)
  query_map.parquet          spectrum_id -> train row (debug only)
  summary.json               sizes and settings

Memory: metadata is read with dictionary-encoded columns; peaks are read one row group at a time.
Run:  .venv/Scripts/python -I scripts/validation/build_holdout.py
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog('rdApp.*')

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'data' / 'train.parquet'

# Adduct set of the hidden test (Data tab).
TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
ENVEDA_LIBS = {'enveda-180', 'enveda-np-examples'}
MASS_RANGE = (157.0, 1159.0)  # monoisotopic mass range of the hidden test
MAX_SPECTRA = 16


def family(inst) -> str:
    s = str(inst).lower() if inst is not None else ''
    if 'tims' in s:
        return 'timsTOF'
    if 'tof' in s or 'maxis' in s or 'impact' in s or 'synapt' in s:
        return 'TOF'
    if any(k in s for k in ('orbitrap', 'qft', 'ft', 'exactive', 'qehf', 'q-exactive')):
        return 'FT'
    if 'qq' in s:
        return 'QQQ'
    if any(k in s for k in ('trap', 'qit', 'lit', '-it', 'ltq')):
        return 'IT'
    return 'other'


def load_np_scorer():
    import rdkit
    contrib = Path(rdkit.__file__).parent / 'Contrib' / 'NP_Score'
    sys.path.insert(0, str(contrib))
    import npscorer  # noqa: E402
    model = npscorer.readNPModel()
    return lambda m: npscorer.scoreMol(m, model)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'data' / 'holdout'))
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--tc', type=float, default=0.7, help='Tanimoto threshold for class-3 neighbour removal')
    ap.add_argument('--n-draws', type=int, default=1, help='pseudo-molecules drawn per non-NP structure')
    ap.add_argument('--n-e180-c2', type=int, default=600)
    ap.add_argument('--n-e180-c3', type=int, default=150)
    ap.add_argument('--n-pub-c1', type=int, default=300)
    ap.add_argument('--n-pub-c2', type=int, default=150)
    ap.add_argument('--n-pub-c3', type=int, default=300)
    ap.add_argument('--np-min', type=float, default=0.0, help='min NP-likeness for public/class-3 picks')
    ap.add_argument('--public-frac', type=float, default=0.31)
    ap.add_argument('--lockbox-frac', type=float, default=0.30)
    ap.add_argument('--msg-ik14', default=str(ROOT / 'data' / 'external' / 'massspecgym_ik14.txt'),
                    help='optional list of MassSpecGym InChIKey14s (contamination flag)')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ metadata
    log('reading metadata')
    meta_cols = ['ingest_lib', 'inchikey14', 'instrument_type', 'adduct', 'precursor_mz',
                 'precursor_error_ppm', 'base_peak_intensity', 'num_peaks']
    tbl = pq.read_table(TRAIN, columns=meta_cols,
                        read_dictionary=['ingest_lib', 'inchikey14', 'instrument_type', 'adduct'])
    meta = tbl.to_pandas()
    del tbl
    meta['row'] = np.arange(len(meta), dtype=np.int64)
    inst_cats = meta['instrument_type'].cat.categories
    fam_map = {c: family(c) for c in inst_cats}
    meta['fam'] = meta['instrument_type'].map(fam_map).astype('category')
    meta['fam'] = meta['fam'].cat.add_categories(['unknown']).fillna('unknown')
    lib = meta['ingest_lib'].astype(str)
    meta['is_np_ex'] = lib.eq('enveda-np-examples').values
    meta['is_e180'] = lib.eq('enveda-180').values
    meta['is_public'] = ~lib.isin(ENVEDA_LIBS).values
    del lib
    log(f'{len(meta):,} rows, {meta.inchikey14.nunique():,} ik14')

    ok_adduct = meta['adduct'].astype(str).isin(TEST_ADDUCTS).values
    ppm_ok = meta['precursor_error_ppm'].isna().values | (meta['precursor_error_ppm'].abs().values <= 20)
    tims = (meta['fam'] == 'timsTOF').values
    bp_ok = ~tims | (meta['base_peak_intensity'].fillna(0).values >= 1000)
    meta['eligible'] = ok_adduct & ppm_ok & bp_ok & (meta['num_peaks'].values >= 3)

    g = meta.groupby('inchikey14', observed=True)
    s = pd.DataFrame({
        'has_np_ex': g['is_np_ex'].any(),
        'has_e180': g['is_e180'].any(),
        'has_public': g['is_public'].any(),
    })
    el = meta[meta.eligible]
    s['elig_np_ex'] = el[el.is_np_ex].groupby('inchikey14', observed=True).size()
    s['elig_e180'] = el[el.is_e180].groupby('inchikey14', observed=True).size()
    s['elig_pub_tof'] = el[el.is_public & (el.fam == 'TOF')].groupby('inchikey14', observed=True).size()
    s['n_pub_nontof'] = meta[meta.is_public & (meta.fam != 'TOF')].groupby('inchikey14', observed=True).size()
    s = s.fillna(0)
    s.index = s.index.astype(str)
    del el, g

    # ------------------------------------------------------------------ SMILES per structure
    log('reading one SMILES per ik14')
    pf = pq.ParquetFile(TRAIN)
    parts = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=['inchikey14', 'normalized_smiles']).to_pandas()
        parts.append(t.drop_duplicates('inchikey14'))
    smi = pd.concat(parts).drop_duplicates('inchikey14').set_index('inchikey14')['normalized_smiles']
    del parts
    s['smiles'] = smi.reindex(s.index).values

    log('fingerprints + mass for all structures')
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps, mass, mols_ok = [], np.full(len(s), np.nan), np.zeros(len(s), bool)
    for i, sm in enumerate(s['smiles'].values):
        m = Chem.MolFromSmiles(sm) if isinstance(sm, str) else None
        if m is None:
            fps.append(None)
            continue
        fps.append(fpgen.GetFingerprint(m))
        mass[i] = Descriptors.ExactMolWt(m)
        mols_ok[i] = True
    s['mass'] = mass
    s['mol_ok'] = mols_ok
    ik_list = s.index.to_numpy()
    ik_pos = {k: i for i, k in enumerate(ik_list)}
    valid_idx = np.flatnonzero(mols_ok)
    valid_fps = [fps[i] for i in valid_idx]
    in_mass = s['mass'].between(*MASS_RANGE)

    msg = set()
    if os.path.exists(args.msg_ik14):
        msg = set(Path(args.msg_ik14).read_text().split())
        log(f'MassSpecGym list loaded: {len(msg):,} ik14')
    s['in_msg'] = s.index.isin(msg) if msg else np.nan

    npscore = load_np_scorer()

    def score_np(iks):
        return pd.Series([npscore(Chem.MolFromSmiles(s.at[k, 'smiles'])) for k in iks], index=iks)

    # ------------------------------------------------------------------ pools
    pool_np = s.index[(s.elig_np_ex > 0) & s.mol_ok]
    pool_e180 = s.index[s.has_e180 & ~s.has_public & ~s.has_np_ex & (s.elig_e180 > 0) & in_mass & s.mol_ok]
    pool_pub = s.index[s.has_public & ~s.has_e180 & ~s.has_np_ex & (s.elig_pub_tof > 0) & in_mass & s.mol_ok]
    log(f'pools: np_ex={len(pool_np)}, e180_nopublic={len(pool_e180):,}, public_tof={len(pool_pub):,}')

    log('NP-likeness on pool samples')
    pub_sample = rng.choice(pool_pub, size=min(len(pool_pub), 12000), replace=False)
    np_pub = score_np(pub_sample)
    e180_sample = rng.choice(pool_e180, size=min(len(pool_e180), 12000), replace=False)
    np_e180 = score_np(e180_sample)
    np_npx = score_np(list(pool_np))
    np_all = pd.concat([np_pub, np_e180, np_npx])
    log(f'NP-score medians: np_ex={np_npx.median():.2f}, public={np_pub.median():.2f}, e180={np_e180.median():.2f}')

    assign = {}  # ik14 -> (class, source)

    # class 3 first (its neighbour removal constrains classes 1/2)
    npx = list(rng.permutation(pool_np))
    n3 = len(npx) // 3
    for k in npx[:n3]:
        assign[k] = (3, 'np_ex')
    e180_np_like = np_e180[np_e180 >= args.np_min].index.to_numpy()
    if len(e180_np_like) < args.n_e180_c3:  # fall back to most NP-like
        e180_np_like = np_e180.sort_values(ascending=False).index[:args.n_e180_c3 * 2].to_numpy()
    for k in rng.choice(e180_np_like, size=args.n_e180_c3, replace=False):
        assign[k] = (3, 'e180')
    pub_np_like = np_pub[np_pub >= args.np_min].index.to_numpy()
    pub_np_like = rng.permutation(pub_np_like)
    c3_pub = list(pub_np_like[:args.n_pub_c3])
    for k in c3_pub:
        assign[k] = (3, 'public')
    rest_pub = list(pub_np_like[args.n_pub_c3:])

    log('class-3 neighbour search')
    c3 = [k for k, v in assign.items() if v[0] == 3]
    neigh_rows = []
    neighbours = set()
    for k in c3:
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[ik_pos[k]], valid_fps))
        hit = np.flatnonzero(sims >= args.tc)
        for h in hit:
            nk = ik_list[valid_idx[h]]
            neigh_rows.append((k, nk, float(sims[h])))
            if nk != k:
                neighbours.add(nk)
    neigh = pd.DataFrame(neigh_rows, columns=['answer_ik14', 'ik14', 'tanimoto'])
    log(f'class-3 answers={len(c3)}, distinct neighbours (Tc>={args.tc})={len(neighbours):,}')

    # classes 1/2 from NP examples
    for k in npx[n3:2 * n3]:
        assign.setdefault(k, (1, 'np_ex'))
    for k in npx:
        assign.setdefault(k, (2, 'np_ex'))
    # an np_ex class-1 answer without public spectra, or that is a class-3 neighbour, cannot be class 1
    for k, (c, src) in list(assign.items()):
        if c == 1 and (not s.at[k, 'has_public'] or k in neighbours):
            assign[k] = (2, src)

    e180_rest = np.setdiff1d(pool_e180, np.array(list(assign) + list(neighbours), dtype=object))
    for k in rng.choice(e180_rest, size=min(args.n_e180_c2, len(e180_rest)), replace=False):
        assign[k] = (2, 'e180')

    rest_pub = [k for k in rest_pub if k not in neighbours and k not in assign]
    pub_c1 = [k for k in rest_pub if s.at[k, 'n_pub_nontof'] > 0][:args.n_pub_c1]
    for k in pub_c1:
        assign[k] = (1, 'public')
    rest_pub = [k for k in rest_pub if k not in assign]
    for k in rest_pub[:args.n_pub_c2]:
        assign[k] = (2, 'public')
    # class-1/2 answers that are themselves neighbours of a class-3 answer would lose spectra: demote
    for k, (c, src) in list(assign.items()):
        if c == 1 and k in neighbours:
            assign[k] = (2, src)

    hs = pd.DataFrame([(k, c, src) for k, (c, src) in assign.items()], columns=['ik14', 'sim_class', 'source'])
    hs['smiles'] = s.loc[hs.ik14, 'smiles'].values
    hs['mass'] = s.loc[hs.ik14, 'mass'].values
    hs['np_score'] = np_all.reindex(hs.ik14).values
    hs['has_public_spectra'] = s.loc[hs.ik14, 'has_public'].values
    hs['in_msg'] = s.loc[hs.ik14, 'in_msg'].values
    hs['msg_clean_proxy'] = ~hs['has_public_spectra']  # no public spectra => cannot be in MassSpecGym
    hs['scaffold'] = [MurckoScaffold.MurckoScaffoldSmiles(smiles=x) if isinstance(x, str) else '' for x in hs.smiles]
    hs['split'] = np.where(rng.random(len(hs)) < args.lockbox_frac, 'lockbox', 'dev')
    hs['Usage'] = np.where(rng.random(len(hs)) < args.public_frac, 'Public', 'Private')
    hs['fold'] = rng.integers(0, 5, len(hs))

    # ------------------------------------------------------------------ exclusions
    log('exclusion rows')
    by_ik = meta[['inchikey14', 'fam', 'row', 'eligible', 'is_np_ex', 'is_e180', 'is_public']].copy()
    by_ik['inchikey14'] = by_ik['inchikey14'].astype(str)
    full_ex = set(hs.loc[hs.sim_class >= 2, 'ik14']) | neighbours
    c1 = hs[hs.sim_class == 1]
    c1_tims = set(c1.loc[c1.source == 'np_ex', 'ik14'])
    c1_tof = set(c1.loc[c1.source == 'public', 'ik14'])
    drop = np.array(by_ik.inchikey14.isin(full_ex).values, dtype=bool, copy=True)
    drop |= by_ik.inchikey14.isin(c1_tims).values & np.asarray(by_ik.fam == "timsTOF")
    drop |= by_ik.inchikey14.isin(c1_tof).values & np.asarray(by_ik.fam == "TOF")
    exclude_rows = by_ik.row.values[drop]
    np.save(out / 'train_exclude_rows.npy', np.sort(exclude_rows).astype(np.int64))
    (out / 'exclude_ik14_full.txt').write_text('\n'.join(sorted(full_ex)) + '\n')
    remain = ~drop
    remaining_c1 = set(by_ik.inchikey14.values[remain & by_ik.inchikey14.isin(set(c1.ik14)).values])
    assert remaining_c1 == set(c1.ik14), 'every class-1 answer must keep >=1 library spectrum'

    # ------------------------------------------------------------------ query sampling
    log('sampling query spectra')
    el = by_ik[by_ik.eligible.values & by_ik.inchikey14.isin(set(hs.ik14)).values]
    k_emp = np.minimum(s.loc[pool_np, 'elig_np_ex'].astype(int).values, MAX_SPECTRA)
    queries = []  # (molecule_id, row, ik14, draw)
    used_ids = set()

    def new_id():
        while True:
            x = 'h_' + ''.join(rng.choice(list('0123456789abcdef'), 6))
            if x not in used_ids:
                used_ids.add(x)
                return x

    mol_rows = []
    grouped = {k: v for k, v in el.groupby('inchikey14', observed=True)}
    for r in hs.itertuples():
        e = grouped[r.ik14]
        if r.source == 'np_ex':
            cand = e[e.is_np_ex].row.values
            draws = 1
        elif r.source == 'e180':
            cand = e[e.is_e180].row.values
            draws = args.n_draws
        else:
            cand = e[e.is_public & (e.fam == 'TOF')].row.values
            draws = args.n_draws
        for d in range(draws):
            if r.source == 'np_ex':
                k = min(len(cand), MAX_SPECTRA)
            else:
                k = int(min(rng.choice(k_emp), len(cand)))
            rows = rng.choice(cand, size=k, replace=False)
            mid = new_id()
            mol_rows.append((mid, r.ik14, d, k))
            for rr in rows:
                queries.append((mid, int(rr)))
    q = pd.DataFrame(queries, columns=['molecule_id', 'row'])
    mols = pd.DataFrame(mol_rows, columns=['molecule_id', 'ik14', 'draw', 'n_spectra'])
    assert set(q.row).issubset(set(exclude_rows)), 'queries must be excluded from the library'

    log(f'extracting {len(q):,} spectra by row group')
    want = q.row.values
    cols = ['ms2_mzs', 'ms2_normalized_intensities', 'base_peak_intensity', 'adduct', 'ionization_mode',
            'instrument_type', 'precursor_mz', 'collision_energy_orig', 'collision_energy_ev',
            'collision_energy_orig_units']
    starts = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    got = []
    for i in range(pf.num_row_groups):
        sel = want[(want >= starts[i]) & (want < starts[i + 1])]
        if len(sel) == 0:
            continue
        t = pf.read_row_group(i, columns=cols).take(pa.array(sel - starts[i])).to_pandas()
        t['row'] = sel
        got.append(t)
    spec = pd.concat(got)
    spec = q.merge(spec, on='row', how='left')

    def trim(r):
        mz = np.asarray(r.ms2_mzs, float)
        it = np.asarray(r.ms2_normalized_intensities, float)
        keep = mz <= r.precursor_mz + 2.0
        mz, it = mz[keep], it[keep]
        if len(it) and it.max() > 0:
            it = it / it.max()
        return list(mz), list(it)

    trimmed = [trim(r) for r in spec.itertuples()]
    spec['ms2_mzs'] = [t[0] for t in trimmed]
    spec['ms2_normalized_intensities'] = [t[1] for t in trimmed]
    spec = spec[spec.ms2_mzs.map(len) > 0]
    spec['spectrum_id'] = ['s_' + ''.join(rng.choice(list('0123456789abcdef'), 8)) for _ in range(len(spec))]
    spec = spec.sample(frac=1.0, random_state=args.seed).sort_values('molecule_id', kind='stable')
    test_cols = ['molecule_id', 'spectrum_id'] + cols
    spec[test_cols].to_parquet(out / 'test.parquet', index=False)
    spec[['spectrum_id', 'molecule_id', 'row']].to_parquet(out / 'query_map.parquet', index=False)

    mols = mols[mols.molecule_id.isin(set(spec.molecule_id))]
    mols['n_spectra'] = mols.molecule_id.map(spec.groupby('molecule_id').size())
    sm = mols.merge(hs, on='ik14', how='left')
    sm[['molecule_id', 'smiles', 'Usage']].to_csv(out / 'solution.csv', index=False)
    sm.drop(columns=['smiles']).to_csv(out / 'solution_meta.csv', index=False)
    hs.to_csv(out / 'holdout_structures.csv', index=False)

    c3m = sm[sm.sim_class == 3][['molecule_id', 'ik14']].rename(columns={'ik14': 'answer_ik14'})
    cex = c3m.merge(neigh, on='answer_ik14')[['molecule_id', 'ik14', 'tanimoto']]
    cex.to_csv(out / 'candidate_exclude.csv', index=False)

    summary = {
        'seed': args.seed, 'tc': args.tc, 'n_draws': args.n_draws,
        'n_structures': int(len(hs)), 'n_molecules': int(len(sm)), 'n_spectra': int(len(spec)),
        'structures_by_class_source': {f'{c}/{src}': int(n) for (c, src), n in hs.groupby(['sim_class', 'source']).size().items()},
        'molecules_by_class': {int(c): int(n) for c, n in sm.groupby('sim_class').size().items()},
        'spectra_per_molecule': {'mean': float(mols.n_spectra.mean()), 'median': float(mols.n_spectra.median()),
                                 'max': int(mols.n_spectra.max())},
        'adducts': spec.adduct.value_counts().to_dict(),
        'msg_clean_proxy_structures': int(hs.msg_clean_proxy.sum()),
        'class3_neighbours': int(len(neighbours)),
        'train_rows_excluded': int(len(exclude_rows)),
        'structures_fully_excluded': int(len(full_ex)),
        'split_counts': hs.split.value_counts().to_dict(),
        'usage_counts': hs.Usage.value_counts().to_dict(),
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    log(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
