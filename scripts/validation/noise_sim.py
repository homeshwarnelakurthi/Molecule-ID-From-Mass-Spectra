"""Noise model for MRR@25 on small test sets (public ~125, private ~275 of ~400 molecules).

Per-molecule reciprocal-rank distribution: P(rank 1)=p1, P(rank r in 2..25) proportional to r^-alpha
with total mass p_mid, miss otherwise. Two scenarios at MRR ~0.5:
  A  'single population'  : one RR distribution
  B  'class mixture'      : class 1/2/3 with very different RR distributions and shares 28/20/52
Reports SD of MRR on 125 / 275 / 400 iid molecules, the SD of the public-minus-private gap when a
fixed 400-molecule test is split 125/275, and paired-difference noise between two variants.
"""
import numpy as np

rng = np.random.default_rng(0)
R = np.arange(1, 26)


def dist(p1, pmid, alpha=1.0):
    w = R[1:] ** -alpha
    p = np.concatenate([[p1], pmid * w / w.sum()])
    return p, 1.0 - p.sum()


def sample(p, pmiss, n, size):
    vals = np.concatenate([1.0 / R, [0.0]])
    probs = np.concatenate([p, [pmiss]])
    return rng.choice(vals, size=(size, n), p=probs)


def mean_sd(p, pmiss):
    vals = np.concatenate([1.0 / R, [0.0]])
    probs = np.concatenate([p, [pmiss]])
    m = (vals * probs).sum()
    return m, np.sqrt(((vals - m) ** 2 * probs).sum())


SIMS = 100_000
print('Scenario A: single RR distribution')
p, miss = dist(0.42, 0.28)
m, sd = mean_sd(p, miss)
print(f'  per-molecule mean RR={m:.3f}, SD={sd:.3f}; P(rank1)=0.42, P(2..25)=0.28, miss={miss:.2f}')
for n in (125, 275, 400, 1000, 1250):
    x = sample(p, miss, n, SIMS // 10 if n > 400 else SIMS).mean(1)
    print(f'  n={n:5d}: SD(MRR)={x.std():.4f} (analytic {sd / np.sqrt(n):.4f}); 95% half-width {1.96 * x.std():.4f}')

pop = sample(p, miss, 400, SIMS)
idx = rng.permuted(np.tile(np.arange(400), (SIMS, 1)), axis=1)
pub = np.take_along_axis(pop, idx[:, :125], 1).mean(1)
prv = np.take_along_axis(pop, idx[:, 125:], 1).mean(1)
print(f'  fixed 400 split 125/275: SD(public-private)={np.std(pub - prv):.4f}; '
      f'P(|gap|>0.05)={(np.abs(pub - prv) > 0.05).mean():.3f}')

print('\nScenario B: class mixture (shares 0.28/0.20/0.52)')
cls = [dist(0.85, 0.10), dist(0.45, 0.35), dist(0.30, 0.30)]
shares = np.array([0.28, 0.20, 0.52])
ms = [mean_sd(*c) for c in cls]
print('  class means:', ', '.join(f'{a:.3f}' for a, _ in ms), f'-> overall {sum(s * a for s, (a, _) in zip(shares, ms)):.3f}')
for n in (125, 275, 400):
    k = rng.multinomial(n, shares, size=SIMS // 5)
    tot = np.zeros(SIMS // 5)
    for c in range(3):
        mx = k[:, c].max()
        draws = sample(*cls[c], mx, SIMS // 5)
        mask = np.arange(mx)[None, :] < k[:, c][:, None]
        tot += (draws * mask).sum(1)
    x = tot / n
    print(f'  n={n}: SD(MRR)={x.std():.4f}')

print('\nPaired difference between two variants, no true gain (rank-1<->rank-2 swaps on a share q)')
for q in (0.05, 0.10, 0.20):
    for n in (125, 275, 1700):
        ch = rng.random((20_000, n)) < q
        up = rng.random((20_000, n)) < 0.5
        d = np.where(ch, np.where(up, 0.5, -0.5), 0.0).mean(1)
        print(f'  q={q:.2f} n={n:5d}: SD(delta)={d.std():.4f}')

print('\nHit/miss flips (worth +-1.0) on a share q, no true gain')
for q in (0.02, 0.05):
    for n in (125, 1700):
        ch = rng.random((20_000, n)) < q
        up = rng.random((20_000, n)) < 0.5
        d = np.where(ch, np.where(up, 1.0, -1.0), 0.0).mean(1)
        print(f'  q={q:.2f} n={n:5d}: SD(delta)={d.std():.4f}')
