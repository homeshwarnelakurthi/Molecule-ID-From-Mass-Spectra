"""Build kaggle_pkg/train_molset/train-molset.py: the Kaggle GPU kernel for M2 MolSet-FP.
scripts/baseline/fp_molset.py is embedded (base64) because the attached code dataset predates it; everything else
(fp_model2.py, common.py, build_library.py, build_candidates.py) comes from that dataset as for fpnet2.
Usage: python build_kernel.py [--dry]
"""
import base64, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = open(os.path.join(ROOT, 'scripts', 'baseline', 'fp_molset.py'), 'rb').read()
DRY = '--dry' in sys.argv
TPL = open(os.path.join(HERE, 'kernel_template.py'), encoding='utf-8').read()
out = (TPL.replace('__DRY_RUN__', 'True' if DRY else 'False')
          .replace('__MOLSET_B64__', base64.b64encode(SRC).decode()))
open(os.path.join(HERE, 'train-molset.py'), 'w', encoding='utf-8').write(out)
print('wrote train-molset.py, DRY_RUN =', DRY)
