"""Build kaggle_pkg/colab/colab-train-fpnet-bank-full.ipynb: runs kaggle_pkg/train_bank_full/train-fpnet-bank-full.py
on a Colab GPU with the same /kaggle/input layout, checkpoints to Google Drive, and uploads the trained model to Kaggle
as the private dataset <user>/casmi26-train-fpnet-bank-full (mounted at /kaggle/input/casmi26-train-fpnet-bank-full/).
Kaggle credentials come from Colab Secrets (KAGGLE_USERNAME, KAGGLE_KEY); nothing secret is stored in the notebook.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
TRAIN = open(os.path.join(ROOT, 'kaggle_pkg', 'train_bank_full', 'train-fpnet-bank-full.py'), encoding='utf-8').read()


def md(s): return dict(cell_type='markdown', metadata={}, source=s)
def code(s): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)


cells = [
    md("# CASMI26: train the engine FP-bank model on a Colab GPU\n"
       "1. Runtime > Change runtime type > **A100 GPU** (or L4).\n"
       "2. Left bar > key icon (Secrets): add `KAGGLE_USERNAME` and `KAGGLE_KEY` (from kaggle.com > Settings > API > "
       "Create New Token), and allow notebook access.\n"
       "3. Runtime > Run all. Keep this tab open (Colab Pro stops idle sessions). Checkpoints go to Google Drive, so "
       "re-running after a disconnect resumes.\n"
       "4. The last cell uploads `fpnet_bank_full.pt` to Kaggle as a private dataset.\n\n"
       "Competition data is downloaded only into this runtime (CC BY-NC: never share it)."),
    code("TRAIN_HOURS = 4.0      # A100: ~4 h is about 2-3x the 7.4 h Kaggle T4 run; L4: use ~7\n"
         "BATCH = 256            # spectra per step (A100 has room for more than the T4 default 192)\n"
         "RUN_DIR = '/content/drive/MyDrive/casmi26/fpnet-bank-full'   # checkpoints + log (private Drive)\n"
         "DATASET_SLUG = 'casmi26-train-fpnet-bank-full'"),
    code("import os, json, glob, shutil, subprocess\n"
         "from google.colab import drive, userdata\n"
         "drive.mount('/content/drive')\n"
         "os.makedirs(RUN_DIR, exist_ok=True)\n"
         "def _sec(n):\n"
         "    try: return userdata.get(n)\n"
         "    except Exception: return None\n"
         "if _sec('KAGGLE_API_TOKEN'):   # new-style Kaggle API token\n"
         "    os.environ['KAGGLE_API_TOKEN'] = _sec('KAGGLE_API_TOKEN')\n"
         "else:                          # legacy kaggle.json username + key\n"
         "    os.environ['KAGGLE_KEY'] = _sec('KAGGLE_KEY')\n"
         "if _sec('KAGGLE_USERNAME'): os.environ['KAGGLE_USERNAME'] = _sec('KAGGLE_USERNAME')\n"
         "!nvidia-smi --query-gpu=name,memory.total --format=csv\n"
         "!pip -q install -U kaggle rdkit"),
    code("# data into the same layout the Kaggle kernel sees\n"
         "COMP = '/kaggle/input/enveda-casmi26-molecule-id-mass-spectra'\n"
         "os.makedirs(COMP, exist_ok=True)\n"
         "if not os.path.exists(f'{COMP}/train.parquet'):\n"
         "    !kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -f train.parquet -p {COMP}\n"
         "    for z in glob.glob(f'{COMP}/*.zip'):\n"
         "        !unzip -o -q {z} -d {COMP} && rm {z}\n"
         "for ds in ['ahmedberatozer/casmi26-v4b-models', 'ahmedberatozer/casmi26-v2-pool']:\n"
         "    d = '/kaggle/input/' + ds.split('/')[1]\n"
         "    if not os.path.isdir(d):\n"
         "        !kaggle datasets download -d {ds} -p {d} --unzip -q\n"
         "!ls -la {COMP} /kaggle/input\n"
         "# resume: put the Drive checkpoint where the script looks for it\n"
         "if os.path.exists(f'{RUN_DIR}/ckpt_train.pt'):\n"
         "    os.makedirs('/kaggle/input/fpnet-bank-full-resume', exist_ok=True)\n"
         "    shutil.copy(f'{RUN_DIR}/ckpt_train.pt', '/kaggle/input/fpnet-bank-full-resume/ckpt_train.pt')\n"
         "    print('will resume from Drive checkpoint')\n"
         "os.makedirs('/kaggle', exist_ok=True)\n"
         "if not os.path.islink('/kaggle/working'):\n"
         "    shutil.rmtree('/kaggle/working', ignore_errors=True); os.symlink(RUN_DIR, '/kaggle/working')"),
    code("%%writefile /content/train-fpnet-bank-full.py\n" + TRAIN),
    code("!BANK_TRAIN_HOURS={TRAIN_HOURS} BANK_SESSION_HOURS={TRAIN_HOURS + 0.5} BANK_BS={BATCH} BANK_CKPT_MINUTES=15 \\\n"
         "  python /content/train-fpnet-bank-full.py 2>&1 | tee -a {RUN_DIR}/train.log"),
    code("# upload the trained model to Kaggle (private dataset); new version if it already exists\n"
         "up = '/content/upload'; shutil.rmtree(up, ignore_errors=True); os.makedirs(up)\n"
         "shutil.copy(f'{RUN_DIR}/fpnet_bank_full.pt', up); shutil.copy(f'{RUN_DIR}/train.log', up)\n"
         "json.dump({'title': DATASET_SLUG, 'id': f\"{os.environ['KAGGLE_USERNAME']}/{DATASET_SLUG}\",\n"
         "           'licenses': [{'name': 'other'}]}, open(f'{up}/dataset-metadata.json', 'w'))\n"
         "r = subprocess.run(['kaggle', 'datasets', 'create', '-p', up], capture_output=True, text=True)\n"
         "print(r.stdout, r.stderr)\n"
         "if 'already' in (r.stdout + r.stderr).lower():\n"
         "    !kaggle datasets version -p {up} -m 'retrained on Colab'\n"
         "!kaggle datasets status {os.environ['KAGGLE_USERNAME']}/{DATASET_SLUG}"),
]
nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(provenance=[], gpuType='A100'),
                                     kernelspec=dict(name='python3', display_name='Python 3'),
                                     language_info=dict(name='python')), nbformat=4, nbformat_minor=0)
out = os.path.join(HERE, 'colab-train-fpnet-bank-full.ipynb')
json.dump(nb, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('wrote', out)
