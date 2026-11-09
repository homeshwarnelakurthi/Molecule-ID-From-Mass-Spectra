"""Tiny formula / adduct mass helpers (no RDKit needed)."""
import re

MONO = {'H': 1.00782503207, 'D': 2.0141017778, 'C': 12.0, 'N': 14.0030740048, 'O': 15.99491461956, 'S': 31.97207100,
        'P': 30.97376163, 'F': 18.99840322, 'Cl': 34.96885268, 'Br': 78.9183371, 'I': 126.904473, 'Na': 22.9897692809,
        'K': 38.96370668, 'Si': 27.9769265325, 'B': 11.0093054, 'Se': 79.9165213, 'As': 74.9215965, 'Li': 7.01600455,
        'Fe': 55.9349375, 'Mg': 23.9850417, 'Ca': 39.96259098, 'Zn': 63.9291422, 'Cu': 62.9295975, 'Co': 58.933195,
        'Sn': 119.9021947, 'Hg': 201.970643, 'Pt': 194.9647911, 'Al': 26.98153863, 'Ge': 73.9211778, 'Te': 129.9062244,
        'Ag': 106.905097, 'Au': 196.9665687, 'Mn': 54.9380451, 'Cr': 51.9405075, 'Ni': 57.9353429, 'Ti': 47.9479463,
        'Gd': 157.9241039, 'Bi': 208.9803987, 'Sb': 120.9038157, 'Tl': 204.9744275, 'Pb': 207.9766521, 'Ru': 101.9043493,
        'Rh': 102.905504, 'Pd': 105.903486, 'Ir': 192.9629264, 'Os': 191.9614807, 'W': 183.9509312, 'Mo': 97.9054082,
        'V': 50.9439595, 'Zr': 89.9047044, 'Cd': 113.9033585, 'Ba': 137.9052472, 'Sr': 87.9056121, 'Cs': 132.905451933,
        'Rb': 84.911789738, 'Ga': 68.9255736, 'In': 114.903878, 'Y': 88.9058483, 'La': 138.9063533, 'Ce': 139.9054387,
        'Eu': 152.9212303, 'Tb': 158.9253468, 'Lu': 174.9407718, 'Sm': 151.9197324, 'Re': 186.9557531, 'Ta': 180.9479958,
        'Hf': 179.94655, 'Nd': 141.9077233, 'Pr': 140.9076528, 'Dy': 163.9291748, 'Er': 165.9302931, 'Yb': 173.9388621,
        'Ho': 164.9303221, 'Tm': 168.9342133, 'U': 238.0507882, 'Th': 232.0380553, 'Sc': 44.9559119, 'Be': 9.0121822,
        'Xe': 131.9041535, 'Kr': 83.911507, 'Ar': 39.9623831225, 'Ne': 19.9924401754, 'He': 4.00260325415}
E = 0.00054857990946
PROTON = MONO['H'] - E
_tok = re.compile(r'([A-Z][a-z]?)(\d*)')


def formula_counts(f):
    f = re.sub(r'[+-]\d*$', '', f)
    c = {}
    for el, n in _tok.findall(f):
        c[el] = c.get(el, 0) + (int(n) if n else 1)
    return c


def formula_mass(f):
    try:
        return sum(MONO[e] * n for e, n in formula_counts(f).items())
    except KeyError:
        return float('nan')


_add = re.compile(r'^\[(\d*)M(.*)\](\d*)([+-])$')
_grp = re.compile(r'([+-])(\d*)([A-Za-z0-9]+)')
_cache = {}


def parse_adduct(a):
    """Return (n_M, delta_mass, z) for adducts like [M+CH2O2-H]-, [2M+Na]+, [M+2H]2+; None if unparseable."""
    if a in _cache:
        return _cache[a]
    r = None
    m = _add.match(a.strip()) if isinstance(a, str) else None
    if m:
        n = int(m.group(1) or 1)
        z = int(m.group(3) or 1) * (1 if m.group(4) == '+' else -1)
        delta = 0.0
        ok = True
        for sign, cnt, frm in _grp.findall(m.group(2)):
            mm = formula_mass(frm)
            if mm != mm:
                ok = False
                break
            delta += (1 if sign == '+' else -1) * (int(cnt) if cnt else 1) * mm
        if ok:
            r = (n, delta, z)
    _cache[a] = r
    return r


def adduct_mz(M, a):
    p = parse_adduct(a)
    if p is None:
        return float('nan')
    n, d, z = p
    return (n * M + d - z * E) / abs(z)


TEST_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+',
                '[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-']
ALT_ADDUCTS = {'+': ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M]+', '[M+2H]2+',
                     '[2M+H]+', '[2M+Na]+', '[M+H-NH3]+', '[M+CH3OH+H]+', '[M+C2H3N+H]+', '[M-3H2O+H]+', '[M+Li]+'],
               '-': ['[M-H]-', '[M-H2O-H]-', '[M+CH2O2-H]-', '[M+Cl]-', '[M+C2H4O2-H]-', '[M-2H]2-', '[2M-H]-', '[M]-',
                     '[M+Br]-', '[M-CO2-H]-']}
