# ===== Ours: FFX - FragFormer re-order of ranks 2-25 (M1, research/ttt_model_designs.md) =====
# A learned fragmentation scorer (transformer over per-peak fragment annotations of each (spectrum, candidate) pair),
# trained listwise on same-formula groups with the validation holdout's structures excluded. Holdout gate G1: class-2
# same-formula AUC 0.933 vs 0.790 for the ranker. Here it re-orders ranks 2-25 of the final list per molecule:
# key = -log(rank) + FFX_W * z(FragFormer mean over the molecule's spectra), rank 1 locked (holdout: +0.007 weighted).
import base64 as _fb64, glob as _fglob, os as _fos, sys as _fsys, time as _ftime
FFX_W = 1.0
_ff_t0 = _ftime.time()
try:
    import numpy as _np, pandas as _pd, torch as _torch, torch.nn as _nn
    _FFCODE = '/kaggle/working/ffx_code'; _fos.makedirs(_FFCODE, exist_ok=True)
    for _n, _s in _FFX_MODS.items():
        import zlib as _fz; open(_fos.path.join(_FFCODE, _n), 'wb').write(_fz.decompress(_fb64.b64decode(_s)))
    if _FFCODE not in _fsys.path: _fsys.path.insert(0, _FFCODE)
    import fragformer_data as _FD
    _sub_path = '/kaggle/working/submission.csv'
    _sub = _pd.read_csv(_sub_path, dtype=str, keep_default_na=False)
    _scol = 'smiles' if 'smiles' in _sub.columns else 'predicted_smiles'
    _th = sorted([p for p in _fglob.glob('/kaggle/input/**/test.parquet', recursive=True) if 'sample_submission' not in p], key=len)
    _ck = sorted(_fglob.glob('/kaggle/input/**/fragformer.pt', recursive=True), key=len)
    _lists = {str(m): [x for x in str(v).split(';') if x] for m, v in zip(_sub.molecule_id, _sub[_scol])}
    _live = {m: l for m, l in _lists.items() if len(set(l[:25])) >= 3}
    if not _th or not _ck or not _live:
        print(f'FFX skipped: test {bool(_th)} checkpoint {bool(_ck)} live lists {len(_live)}', flush=True)
    else:
        _T = _pd.read_parquet(_th[0])
        _T = _T[_T.molecule_id.astype(str).isin(_live)]
        _fo = {}
        _groups = []
        for _r in _T.sort_values(['molecule_id', 'spectrum_id']).itertuples():
            _m = str(_r.molecule_id); _top = _live[_m][:25]
            for _s in _top:
                if _s not in _fo: _fo[_s] = _FD.formula_of(_s)[0]
            _ce = _FD._ce_mean(_r.collision_energy_ev) if _r.collision_energy_ev is not None else float('nan')
            _groups.append(dict(spec=(_r.ms2_mzs, _r.ms2_normalized_intensities, _r.precursor_mz, _r.ionization_mode,
                                      _r.adduct, _r.instrument_type, _ce, len(_r.ms2_mzs)),
                                cands=[('', _s, 9, 0, _i + 1, float('nan'), _fo[_s]) for _i, _s in enumerate(_top)],
                                meta=dict(key=f'{_m}|{_r.spectrum_id}', ik14='', formula='', adduct=_r.adduct, lib='', row=-1)))
        _bs = [_groups[i:i + 40] for i in range(0, len(_groups), 40)]
        _nw = _fos.cpu_count() or 4
        from multiprocessing import get_context as _gctx
        with _gctx('fork').Pool(_nw) as _pool:
            _parts = _pool.map(_FD.work_groups, _bs)
        _recs = [r for p in _parts for r in p[0]]
        print(f'FFX annotated {len(_groups)} spectra x <=25 candidates in {_ftime.time()-_ff_t0:.0f}s ({_nw} workers)', flush=True)
        _dev = 'cuda' if _torch.cuda.is_available() else 'cpu'
        _CK = _torch.load(_ck[0], map_location=_dev, weights_only=False)
        _cfg = _CK['cfg']; _NORM = {k: (_np.array(v[0], _np.float32), _np.array(v[1], _np.float32)) for k, v in _CK['norm'].items()}

        class _FragFormer(_nn.Module):
            def __init__(s, d, layers, heads, NP4, NM, NC, NS):
                super().__init__()
                s.peak_in = _nn.Sequential(_nn.Linear(NP4 + NM, d), _nn.GELU(), _nn.Linear(d, d))
                s.cand_in = _nn.Sequential(_nn.Linear(NC, d), _nn.GELU(), _nn.Linear(d, d))
                s.spec_in = _nn.Sequential(_nn.Linear(NS, d), _nn.GELU(), _nn.Linear(d, d))
                s.cls = _nn.Parameter(_torch.zeros(1, 1, d))
                s.enc = _nn.TransformerEncoder(_nn.TransformerEncoderLayer(d, heads, 4 * d, 0.0, batch_first=True,
                                                                           norm_first=True, activation='gelu'), layers)
                s.head = _nn.Sequential(_nn.LayerNorm(d), _nn.Linear(d, d), _nn.GELU(), _nn.Linear(d, 1))

            def forward(s, m, ct, pk, st, pm, cm):
                G, C, P, _ = m.shape
                x = _torch.cat([m, pk[:, None].expand(G, C, P, pk.shape[-1])], -1)
                tok = s.peak_in(x).reshape(G * C, P, -1)
                extra = _torch.stack([s.cand_in(ct).reshape(G * C, -1), s.spec_in(st)[:, None].expand(G, C, -1).reshape(G * C, -1)], 1)
                tok = _torch.cat([s.cls.expand(G * C, 1, -1), extra, tok], 1)
                pad = _torch.cat([_torch.zeros(G * C, 3, dtype=_torch.bool, device=m.device),
                                  ~pm[:, None].expand(G, C, P).reshape(G * C, P)], 1)
                h = s.enc(tok, src_key_padding_mask=pad)[:, 0]
                return s.head(h).reshape(G, C).masked_fill(~cm, -1e4)

        _mdl = _FragFormer(_cfg['D_MODEL'], _cfg['LAYERS'], _cfg['HEADS'], _cfg['NP4'], _cfg['NM'], _cfg['NC'], _cfg['NS']).to(_dev)
        _mdl.load_state_dict(_CK['model']); _mdl.eval()
        _cl = lambda a: _np.nan_to_num(_np.asarray(a, _np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        _nz = lambda a, k: (_cl(a) - _NORM[k][0]) / _NORM[k][1]
        _acc = {}
        _ok = [r for r in _recs if r is not None]
        with _torch.no_grad():
            for i in range(0, len(_ok), 32):
                _b = _ok[i:i + 32]; G = len(_b); C = max(len(r['cands']) for r in _b); P = _cfg['MAXP']
                m = _np.zeros((G, C, P, _cfg['NM']), _np.float32); ct = _np.zeros((G, C, _cfg['NC']), _np.float32)
                cm = _np.zeros((G, C), bool)
                for j, r in enumerate(_b):
                    n = len(r['cands']); m[j, :n] = _nz(r['match'], 'match'); ct[j, :n] = _nz(r['ctok'], 'cand'); cm[j, :n] = True
                pk = _np.stack([_nz(r['P'], 'peaks') for r in _b]); st = _np.stack([_nz(r['stok'], 'spec') for r in _b])
                pm = _np.arange(P)[None, :] < _np.array([r['k'] for r in _b])[:, None]
                T_ = lambda a, dt=_torch.float32: _torch.from_numpy(_np.ascontiguousarray(a)).to(_dev, dt)
                sc = _mdl(T_(m), T_(ct), T_(pk), T_(st), T_(pm, _torch.bool), T_(cm, _torch.bool)).float().cpu().numpy()
                for j, r in enumerate(_b):
                    _m = r['meta']['key'].split('|')[0]
                    a = _acc.setdefault(_m, [_np.zeros(len(r['cands'])), 0]); a[0] += sc[j, :len(r['cands'])]; a[1] += 1
        _new, _nre, _nmoved = [], 0, 0
        for _m, _l in zip(_sub.molecule_id.astype(str), _sub[_scol]):
            L = _lists[_m]
            if _m not in _acc or len(L) < 3:
                _new.append(_l); continue
            ff = _acc[_m][0] / _acc[_m][1]; n = len(ff)
            z = (ff - ff.mean()) / (ff.std() + 1e-6)
            key = -_np.log(_np.arange(1, n + 1)) + FFX_W * z
            order = [0] + [1 + i for i in _np.argsort(-key[1:], kind='stable')]
            L2 = [L[i] for i in order] + L[n:]
            if L2 != L: _nre += 1
            _nmoved += sum(1 for a, b in zip(L2[:n], L[:n]) if a != b)
            _new.append(';'.join(L2))
        _sub[_scol] = _new
        _sub.to_csv(_sub_path, index=False)
        print(f'FFX done: {len(_acc)} molecules scored, {_nre} lists re-ordered, {_nmoved} positions changed, '
              f'rank 1 untouched, {_ftime.time()-_ff_t0:.0f}s', flush=True)
except Exception as _e:
    import traceback as _tb; _tb.print_exc()
    print(f'FFX fallback (non-fatal, submission unchanged): {_e}', flush=True)
