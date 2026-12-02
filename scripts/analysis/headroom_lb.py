"""Headroom, leaderboard back-out, LB noise, pre-registered probe predictions and share inversion.
Uses data/work/holdout/rr_v2_lib.parquet (from headroom_rr.py) and the OOF feature file for probe 3."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
rng = np.random.default_rng(1)
D = pd.read_parquet(ROOT / 'data/work/holdout/rr_v2_lib.parquet')

# ---- probe 3: v2 restricted to candidates WITHOUT train spectra (class-2-only probe) ----
F = pd.read_parquet(ROOT / 'data/work/holdout/feats_holdout_pc_fp_e3_oof.parquet',
                    columns=['molecule_id', 'ik14', 'in_train', 'model_score', 'lib_max', 'in_coconut', 'in_lotus', 'mass_ppm'])
sol = pd.read_csv(ROOT / 'data/holdout/solution_meta.csv')[['molecule_id', 'ik14']]
def rr_from(G, s):
    G = G[['molecule_id', 'ik14']].assign(_s=np.asarray(s))
    G['rank'] = G.groupby('molecule_id')._s.rank(ascending=False, method='first')
    h = G.merge(sol, on=['molecule_id', 'ik14']).set_index('molecule_id')['rank'].reindex(D.index)
    return pd.Series(np.where(h <= 25, 1 / h, 0.0), index=D.index)
G = F[F.in_train == 0]
D['rr_p3'] = rr_from(G, G.model_score)
L = F[F.in_train == 1]
D['rr_libs'] = rr_from(L, L.lib_max * 10 + 0.1 * (L.in_coconut + L.in_lotus) - 0.001 * L.mass_ppm.abs())
D['rr_best'] = np.maximum(D.rr_v2, D.rr_lib)  # oracle of lib vs v2 per molecule
print('== probe per-class MRR by source ==')
print(D.groupby(['sim_class', 'source'])[['rr_lib', 'rr_libs', 'rr_v2', 'rr_p3', 'rr_best']].mean().round(3).to_string())

# ---- test-like per-class MRR priors (holdout -> hidden test) ----
# class 1: mixture of np_ex (timsTOF, cross-instrument) and public (QTOF) molecules, weight a1 on np_ex
# class 2: mixture of e180 (unpopular, enveda, no public spectra) and np_ex/public (popular) molecules, weight b on popular
pools = {
    'c1_np': D[(D.sim_class == 1) & (D.source == 'np_ex')], 'c1_pub': D[(D.sim_class == 1) & (D.source == 'public')],
    'c2_e180': D[(D.sim_class == 2) & (D.source == 'e180')], 'c2_pop': D[(D.sim_class == 2) & (D.source != 'e180')],
}
cols = ['rr_lib', 'rr_libs', 'rr_v2', 'rr_p3']
M = {k: v[cols].mean() for k, v in pools.items()}
def mix_mean(a1, b):
    m1 = a1 * M['c1_np'] + (1 - a1) * M['c1_pub']; m2 = b * M['c2_pop'] + (1 - b) * M['c2_e180']
    return m1, m2
A1 = (0.5, 0.75, 1.0)  # low/central/high weight on timsTOF-like class 1
B = (0.0, 0.25, 0.6)   # low/central/high popular share of class 2
for a1, b in [(A1[1], B[1]), (A1[0], B[0]), (A1[2], B[2])]:
    m1, m2 = mix_mean(a1, b)
    print(f'a1={a1} b={b}: m1', m1.round(3).to_dict(), ' m2', m2.round(3).to_dict())

SCEN = {'A 16/45/39': (.16, .45, .39), 'B 22/33/45': (.22, .33, .45), 'C 28/20/52 (Bull)': (.28, .20, .52), 'D 20/20/60': (.20, .20, .60)}

# ---- headroom ----
cur = {1: (0.80, 0.86, 0.90), 2: (0.19, 0.25, 0.40), 3: (0.0, 0.0, 0.0)}   # v2 test-like low/central/high
ceil = {1: (0.92, 0.95, 0.97), 2: (0.40, 0.50, 0.60), 3: (0.05, 0.15, 0.30)}
print('\n== headroom: points = share*(ceiling-current) [low ceil / central / high ceil] ==')
rows = []
for sn, s in SCEN.items():
    for c in (1, 2, 3):
        pts = [s[c - 1] * (ceil[c][i] - cur[c][1]) for i in range(3)]
        rows.append(dict(scenario=sn, cls=c, share=s[c - 1], cur=cur[c][1], ceil=ceil[c][1], pts_low=pts[0], pts_mid=pts[1], pts_high=pts[2]))
H = pd.DataFrame(rows); H['rank_mid'] = H.groupby('scenario').pts_mid.rank(ascending=False).astype(int)
print(H.round(3).to_string(index=False))

# ---- back-out the class-3 MRR implied by an LB score ----
print('\n== implied class-3 MRR m3 = (LB - s1 m1 - s2 m2)/s3 ==')
grid = [(0.90, 0.40), (0.90, 0.55), (0.95, 0.70), (0.95, 0.85)]
for lb_name, lb in [('leader 0.537', 0.537), ('leader adj. -0.04 (winner curse)', 0.497), ('public NB 0.482', 0.482), ('#20 0.488', 0.488)]:
    out = []
    for sn, s in SCEN.items():
        out.append(sn + ': ' + ', '.join(f'(m1={m1},m2={m2})->{(lb - s[0]*m1 - s[1]*m2)/s[2]:.2f}' for m1, m2 in grid))
    print(lb_name); print('   ' + '\n   '.join(out))
print('\n== implied class-2 MRR if m3 = 0 (m1 = 0.90 / 0.95) ==')
for lb in (0.537, 0.497, 0.482):
    print(lb, {sn: (round((lb - s[0]*0.90)/s[1], 2), round((lb - s[0]*0.95)/s[1], 2)) for sn, s in SCEN.items()})

# ---- LB noise ----
def sim_lb(s, a1, b, n=125, col=('rr_v2',), sample_classes=True):
    k = rng.multinomial(n, s) if sample_classes else np.round(np.array(s) * n).astype(int)
    n1np = rng.binomial(k[0], a1); n2pop = rng.binomial(k[1], b)
    parts = [pools['c1_np'].sample(n1np, replace=True, random_state=rng.integers(1e9)),
             pools['c1_pub'].sample(k[0] - n1np, replace=True, random_state=rng.integers(1e9)),
             pools['c2_pop'].sample(n2pop, replace=True, random_state=rng.integers(1e9)),
             pools['c2_e180'].sample(k[1] - n2pop, replace=True, random_state=rng.integers(1e9))]
    X = pd.concat(parts)
    return np.array([X[c].sum() / n for c in col])  # class 3 contributes 0 for all our probes
print('\n== LB noise (n=125 public), Bull shares, central difficulty ==')
for samp in (True, False):
    S = np.array([sim_lb(SCEN['C 28/20/52 (Bull)'], .75, .25, col=('rr_lib', 'rr_v2', 'rr_p3', 'rr_libs'), sample_classes=samp) for _ in range(3000)])
    print(f'multinomial class counts={samp}: mean', S.mean(0).round(3), ' SD', S.std(0).round(4),
          ' SD(v2-lib)', S[:, 1].std().round(4) if False else round(np.std(S[:, 1] - S[:, 0]), 4),
          ' SD(v2-p3)', round(np.std(S[:, 1] - S[:, 2]), 4))
# generic: per-molecule SD for MRR levels
for lvl, p1, p_mid in [(0.27, .22, .10), (0.48, .42, .28), (0.54, .48, .28)]:
    # RR distribution: rank1 p1, ranks 2-25 p_mid (prop 1/r), else 0
    r = np.arange(2, 26); w = (1 / r) / (1 / r).sum()
    m = p1 + p_mid * (w / r).sum(); v = p1 + p_mid * (w / r**2).sum() - m**2
    print(f'RR profile top1={p1} mid={p_mid}: mean={m:.3f} sd={np.sqrt(v):.3f} SE125={np.sqrt(v/125):.4f} SE275={np.sqrt(v/275):.4f}')
for q, dsd in [(0.1, None), (0.2, None), (0.33, None)]:
    pass

# ---- pre-registered predictions (MC over difficulty + sampling) ----
print('\n== predicted public LB (median, 10-90%) ==')
pred = {}
for sn, s in SCEN.items():
    S = []
    for _ in range(4000):
        a1 = rng.uniform(0.5, 1.0); b = rng.uniform(0.0, 0.6)
        S.append(sim_lb(s, a1, b, col=('rr_lib', 'rr_v2', 'rr_p3', 'rr_libs')))
    S = np.array(S); pred[sn] = S
    q = np.quantile(S, [.1, .5, .9], axis=0)
    print(sn, ' lib %.3f [%.3f,%.3f]  v2 %.3f [%.3f,%.3f]  p3 %.3f [%.3f,%.3f]  libstrict %.3f [%.3f,%.3f]' %
          tuple(np.ravel(q.T[:, [1, 0, 2]])))

# ---- share inversion error analysis ----
# estimator uses central priors (a1=.75, b=.25)
m1c, m2c = mix_mean(0.75, 0.25)
print('\ncentral m used in inversion: m1', m1c.round(3).to_dict(), ' m2', m2c.round(3).to_dict())


def invert2(lb_lib, lb_v2):
    # solve [[m1_lib, m2_lib], [m1_v2, m2_v2]] @ [s1, s2] = [LB_lib, LB_v2]; class 3 contributes 0 to both
    Amat = np.array([[m1c.rr_lib, m2c.rr_lib], [m1c.rr_v2, m2c.rr_v2]])
    s12 = np.linalg.solve(Amat, np.vstack([lb_lib, lb_v2]))
    return s12[0], s12[1], 1 - s12[0] - s12[1]


def invert3(lb_libs, lb_v2, lb_p3):
    s1 = lb_libs / m1c.rr_libs
    s2 = lb_p3 / m2c.rr_p3
    return s1, s2, 1 - s1 - s2


print('== inversion error (truth drawn with a1~U(.5,1), b~U(0,.6), n=125 sampling) ==')
for sn, s in SCEN.items():
    S = pred[sn]
    e2 = np.array(invert2(S[:, 0], S[:, 1])).T - np.array(s)
    e3 = np.array(invert3(S[:, 3], S[:, 1], S[:, 2])).T - np.array(s)
    print(f'{sn}: 2-probe bias {e2.mean(0).round(3)} RMSE {np.sqrt((e2**2).mean(0)).round(3)} | '
          f'3-probe(libstrict,p3) bias {e3.mean(0).round(3)} RMSE {np.sqrt((e3**2).mean(0)).round(3)}')

Amat = np.array([[m1c.rr_lib, m2c.rr_lib], [m1c.rr_v2, m2c.rr_v2]])
Ai = np.linalg.inv(Amat)
cov = Ai @ (np.eye(2) * 0.04**2) @ Ai.T
print('Amat =', Amat.round(3).tolist(), ' Ainv =', Ai.round(3).tolist())
print('linear propagation, independent sigma_LB=0.04 each: SD(s1)=%.3f SD(s2)=%.3f SD(s3)=%.3f' %
      (np.sqrt(cov[0, 0]), np.sqrt(cov[1, 1]), np.sqrt(cov[0, 0] + cov[1, 1] + 2 * cov[0, 1])))
for sn, s in SCEN.items():
    S = np.array([sim_lb(s, .75, .25, col=('rr_lib', 'rr_v2', 'rr_p3', 'rr_libs')) for _ in range(2000)])
    cov = Ai @ np.cov(S[:, :2].T) @ Ai.T
    e3 = np.array(invert3(S[:, 3], S[:, 1], S[:, 2])).T - np.array(s)
    print(f'{sn}: sampling-only (fixed difficulty) SD(LB) lib/v2/p3/libs={S.std(0).round(3)}, '
          f'corr(lib,v2)={np.corrcoef(S[:, :2].T)[0, 1]:.2f}; 2-probe SD(s1,s2,s3)=('
          f'{np.sqrt(cov[0, 0]):.3f},{np.sqrt(cov[1, 1]):.3f},{np.sqrt(cov[0, 0] + cov[1, 1] + 2 * cov[0, 1]):.3f}); '
          f'3-probe SD={e3.std(0).round(3)}')
