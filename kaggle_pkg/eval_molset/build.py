"""Build kaggle_pkg/eval_molset/eval-molset.py: gate G1 for M2 MolSet-FP (holdout retrieval, ret_eval.py) on Kaggle CPU.
Compares molset.pt (kernel homeshwarrao/casmi26-train-molset) with fpnet2 seeds 0-2 and their 3-seed ensemble (reference
for the gate: base3). ret_eval.py and fp_molset.py are embedded (the attached code dataset predates them)."""
import base64, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
src = open(os.path.join(ROOT, 'kaggle_pkg', 'ablation_b', 'eval_base', 'ret-eval-base.py'), encoding='utf-8').read()
emb = {f: base64.b64encode(open(os.path.join(ROOT, 'scripts', 'baseline', f), 'rb').read()).decode()
       for f in ['ret_eval.py', 'fp_molset.py']}
src = src.replace("# Holdout retrieval evaluation of the BASELINE (BCE-only) models", "# Gate G1 for M2 MolSet-FP: holdout retrieval of molset.pt vs the fpnet2 seeds and their ensemble")
src = src.replace("ENS = 'base3=fpnet2+fpnet2_s1+fpnet2_s2'", "ENS = 'base3=fpnet2+fpnet2_s1+fpnet2_s2'\nMOLSET = 'molset=molset.pt'\nEMB = " + repr(emb))
src = src.replace("shutil.copy(find('fp_model3.py'), S); shutil.copy(find('ret_eval.py'), S)",
                  "shutil.copy(find('fp_model3.py'), S)\nimport base64 as _b\nfor _f, _c in EMB.items(): open(f'{S}/{_f}', 'wb').write(_b.b64decode(_c))")
src = src.replace("'--ens', ENS, '--ref', 'fpnet2'",
                  "'--ens', ENS, '--molset', ','.join(f\"{s.split('=')[0]}={find('casmi26-train-molset/**/' + s.split('=')[1])}\" for s in MOLSET.split(',')), '--ref', 'base3'")
assert src.count('EMB =') == 1 and "'--molset'" in src and "--ref', 'base3'" in src
open(os.path.join(HERE, 'eval-molset.py'), 'w', encoding='utf-8').write(src)
print('ok')
