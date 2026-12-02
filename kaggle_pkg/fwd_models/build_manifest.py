"""Write MANIFEST.json (sha256 + bytes of every file, checkpoint provenance) for the casmi26-fwd-models package.
Team homi, MIT.   python build_manifest.py [package_dir]"""
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent)

PROVENANCE = {
    'ms_pred_repo': 'https://github.com/coleygroup/ms-pred',
    'ms_pred_commit': 'e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6',
    'ms_pred_commit_date': '2026-11-02',
    'ms_pred_license': 'MIT (src/ms_pred/LICENSE)',
    'checkpoints': {
        'iceberg_msg_all': {
            'description': 'ICEBERG 2.1 trained on MassSpecGym (msg_all workflow), official open-source weights '
                           'linked from the ms-pred README ("Pretrained ICEBERG 2.1 Model Weights on MassSpecGym", '
                           'item 1 `msg_all`). No NIST data.',
            'url': 'https://www.dropbox.com/scl/fo/kwm35ih8tlfnshfrcq8ot/AOeS4M0_v9MhqeEZys9sCRQ'
                   '?rlkey=f1n6pbzx94g1k2el2wcbmee61&st=dcl9pbyp&dl=1',
            'archive_sha256': 'aef7d540072f77e8a2ff698874e25868581ec2322dd5dceaac4d7acec3295ea1',
            'files': {'ckpt/iceberg_msg_all/gen/best.ckpt': '2752e31fb7acbc51ce7c7b4de089fd57dbb66ce93349a4fb8521108ffc933109',
                      'ckpt/iceberg_msg_all/inten_contr/best.ckpt': 'b0d87deabc470dfa8379287f443067cfc2bec4999f17ef0f507702b3e4640b5b'},
            'archive_member_dates': '2026-11-02 (best.ckpt), 2026-07-08 (hparams.yaml)',
            'downloaded_utc': '2026-11-10',
        },
        'glacier_msg': {
            'description': 'GLACIER trained on MassSpecGym, official checkpoint linked from the ms-pred README '
                           '(GLACIER section). No NIST data.',
            'url': 'https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I'
                   '?rlkey=c4upk39c21h6go4rbzxfmd9jo&st=ej5jyzdp&dl=1',
            'archive_sha256': '85de2ebcaa1d7b65d08b2c0d7945874275ed6129c24bfe70876bc42305eebc77',
            'files': {'ckpt/glacier_msg/best.ckpt': '59c8d1d7f8838fda53282bed99af3988d070f1c9928a4d78d8a96b4d7265dd2a'},
            'archive_member_dates': '2026-11-02',
            'downloaded_utc': '2026-11-10',
        },
    },
    'own_code': 'fwd_predict.py, shim/, scripts/, build_manifest.py: team homi, MIT (LICENSE). Written from scratch; '
                'checked numerically against real dgl 2.2.1 + torch_scatter 2.1.2 (60 molecules, identical peaks).',
}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    files = {}
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts and p.name not in ('MANIFEST.json', 'dataset-metadata.json'):
            files[p.relative_to(ROOT).as_posix()] = {'bytes': p.stat().st_size, 'sha256': sha(p)}
    for name, c in PROVENANCE['checkpoints'].items():
        for rel, want in c['files'].items():
            got = files.get(rel, {}).get('sha256')
            if got != want:
                raise SystemExit(f'checkpoint {rel}: sha256 {got} != official {want}')
    man = dict(PROVENANCE)
    man['built_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    man['total_mb'] = round(sum(f['bytes'] for f in files.values()) / 1e6, 1)
    man['files'] = files
    (ROOT / 'MANIFEST.json').write_text(json.dumps(man, indent=1))
    print(f'MANIFEST.json: {len(files)} files, {man["total_mb"]} MB')


if __name__ == '__main__':
    main()
