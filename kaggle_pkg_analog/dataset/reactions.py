"""Reaction-SMARTS library for analog -> candidate generation (biotransformation-style edits).

apply_mod(mol, name) applies a single-step ('+O', '-CH2', '+hex', ...) or two-step ('+O-CH2', '-O+O', ...) modification
named as in analog.MOD_ROWS and returns {canonical_smiles: Mol} of sanitized products.
"""
import re

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')

HEX = 'C1OC(CO)C(O)C(O)C1O'
DHEX = 'C1OC(C)C(O)C(O)C1O'
PENT_P = 'C1OCC(O)C(O)C1O'
PENT_F = 'C1OC(CO)C(O)C1O'
GLCA = 'C1OC(C(=O)O)C(O)C(O)C1O'
ACYL = {'coum': 'C(=O)C=Cc1ccc(O)cc1', 'caff': 'C(=O)C=Cc1ccc(O)c(O)c1', 'fer': 'C(=O)C=Cc1ccc(O)c(OC)c1',
        'gall': 'C(=O)c1cc(O)c(O)c(O)c1', 'malonyl': 'C(=O)CC(=O)O'}
ACYL_Q = {'coum': 'C(=O)[CH]=[CH]c1[cH][cH]c([OH])[cH][cH]1', 'caff': 'C(=O)[CH]=[CH]c1[cH][cH]c([OH])c([OH])[cH]1',
          'fer': 'C(=O)[CH]=[CH]c1[cH][cH]c([OH])c(O[CH3])[cH]1', 'gall': 'C(=O)c1[cH]c([OH])c([OH])c([OH])[cH]1',
          'malonyl': 'C(=O)[CH2]C(=O)[OH]'}
SUGAR_Q = {
    'hex': '[CH]1O[CH]([CH2][OH])[CH]([OH])[CH]([OH])[CH]1[OH]',
    'dhex': '[CH]1O[CH]([CH3])[CH]([OH])[CH]([OH])[CH]1[OH]',
    'pent': ['[CH]1O[CH2][CH]([OH])[CH]([OH])[CH]1[OH]', '[CH]1O[CH]([CH2][OH])[CH]([OH])[CH]1[OH]'],
    'glcA': '[CH]1O[CH](C(=O)[OH])[CH]([OH])[CH]([OH])[CH]1[OH]',
}
OH_ANY = '[OX2H1:1][#6:2]'
OH_ALI = '[OX2H1:1][CX4:2]'
OH_AR = '[OX2H1:1][c:2]'

RXN = {
    '+O': ['[cH:1]>>[c:1]O', '[CX4;!H0;!$(C~[O,N,S,Cl,Br,F]):1]>>[C:1]O',
           '[C;!$(C~[O,N]);!$(C=C=*):1]=[C;!$(C~[O,N]);!$(C=C=*):2]>>[C:1]1O[C:2]1', '[SX2:1]>>[S:1]=O'],
    '-O': ['[c:1][OX2H1]>>[c:1]', '[CX4:1][OX2H1]>>[C:1]', '[C:1]1O[C:2]1>>[C:1]=[C:2]', '[SX3:1]=O>>[S:1]'],
    '+CH2': [f'{OH_ANY}>>[#6:2][O:1]C', '[NX3;H1,H2;!$(N[S,P]=O);!$(N-C=O):1]>>[N:1]C', '[cH:1]>>[c:1]C',
             '[CX4;H3:1]>>[C:1]C'],
    '-CH2': ['[O:1][CH3]>>[O:1]', '[N:1][CH3]>>[N:1]', '[c:1][CH3]>>[c:1]', '[CX4:1][CH3]>>[C:1]'],
    '+H2O': ['[C;!$(C=C=*):1]=[C;!$(C=C=*):2]>>[C:1]([OH])[C:2]'],
    '-H2O': ['[CX4;!H0:1][CX4:2][OX2H1]>>[C:1]=[C:2]'],
    '+H2': ['[C:1]=[C:2]>>[C:1][C:2]', '[CX3;!$(C-[O,N,S]):1]=[OX1:2]>>[C:1][O:2]'],
    '-H2': ['[CX4;!H0:1]-[CX4;!H0:2]>>[C:1]=[C:2]', '[CX4;!H0:1][OX2H1:2]>>[C:1]=[O:2]'],
    '+CH2O': ['[cH:1]>>[c:1]OC', '[cH:1]>>[c:1]CO'],
    '-CH2O': ['[c:1]O[CH3]>>[c:1]', '[#6:1][CH2][OH]>>[#6:1]'],
    '+C2H2O': [f'{OH_ANY.replace("[#6:2]", "[#6;!$(C=O):2]")}>>[#6:2][O:1]C(C)=O',
               '[NX3;H1,H2;!$(NC=O);!$(N[S,P]=O):1]>>[N:1]C(C)=O'],
    '-C2H2O': ['[#6:2][O:1]C(=O)[CH3]>>[#6:2][O:1]', '[N:1]C(=O)[CH3]>>[N:1]'],
    '+C2H4': [f'{OH_ANY.replace("[#6:2]", "[#6;!$(C=O):2]")}>>[#6:2][O:1]CC'],
    '-C2H4': ['[O:1][CH2][CH3]>>[O:1]'],
    '+C5H8': ['[cH:1]>>[c:1]CC=C(C)C', f'{OH_AR}>>[c:2][O:1]CC=C(C)C'],
    '-C5H8': ['[#6,O:1][CH2][CH]=C([CH3])[CH3]>>[*:1]'],
    '+SO3': [f'{OH_ANY}>>[#6:2][O:1]S(=O)(=O)O'],
    '-SO3': ['[#6:2][O:1]S(=O)(=O)[OH]>>[#6:2][O:1]'],
    '+CO2': ['[cH:1]>>[c:1]C(=O)O'],
    '-CO2': ['[#6:1]C(=O)[OH]>>[#6:1]'],
    '+CO': ['[cH:1]>>[c:1]C=O'],
    '-CO': ['[#6:1][CH]=O>>[#6:1]'],
}
for k, s in {'hex': [HEX], 'dhex': [DHEX], 'pent': [PENT_P, PENT_F], 'glcA': [GLCA]}.items():
    RXN['+' + k] = [f'{OH_ANY}>>[#6:2][O:1]{x}' for x in s]
    q = SUGAR_Q[k] if isinstance(SUGAR_Q[k], list) else [SUGAR_Q[k]]
    RXN['-' + k] = [f'[#6:2][O:1]{x}>>[#6:2][O:1]' for x in q]
for k, s in ACYL.items():
    RXN['+' + k] = [f'{OH_ALI}>>[C:2][O:1]{s}'] + ([f'{OH_AR}>>[c:2][O:1]{s}'] if k == 'gall' else [])
    RXN['-' + k] = [f'[#6:2][O:1]{ACYL_Q[k]}>>[#6:2][O:1]']

_COMPILED = {k: [AllChem.ReactionFromSmarts(s) for s in v] for k, v in RXN.items()}
STEP_RE = re.compile(r'[+-][A-Za-z0-9]+')


def canon(m):
    try:
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def apply_step(mols, step, max_products=400):
    """mols: dict smiles -> Mol. Returns dict of products."""
    out = {}
    for rx in _COMPILED.get(step, []):
        for m in mols.values():
            try:
                prods = rx.RunReactants((m,), max_products)
            except Exception:
                continue
            for p in prods:
                p = p[0]
                s = canon(p)
                if s and '.' not in s and s not in out:
                    out[s] = Chem.MolFromSmiles(s)
                    if out[s] is None:
                        del out[s]
            if len(out) >= max_products:
                return out
    return out


def apply_mod(mol, name, max_products=400):
    if name == '0':
        return {}
    steps = STEP_RE.findall(name)
    steps.sort(key=lambda s: s[0] != '-')        # removals first (fewer intermediates)
    cur = {Chem.MolToSmiles(mol): mol}
    for st in steps:
        cur = apply_step(cur, st, max_products)
        if not cur:
            return {}
    return cur
