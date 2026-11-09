"""PubChem tier = rishavae 'pure' PubChem shards (PubChem minus COCONUT minus train) + ALL train structures.
Writes data/work/pubchem_ext.parquet (smiles, ik14, mass, src) sorted by mass."""
import glob, sys
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, WORK
from build_library import formula_mass

tr = pd.read_parquet(DATA / 'train.parquet', columns=['inchikey14', 'normalized_smiles', 'molecular_formula'])
tr = tr.drop_duplicates('inchikey14')
tr = pd.DataFrame({'smiles': tr.normalized_smiles.values, 'ik14': tr.inchikey14.values,
                   'mass': [formula_mass(f) for f in tr.molecular_formula], 'src': 'train'}).dropna(subset=['mass'])
tabs = [pa.Table.from_pandas(tr, preserve_index=False)]
for f in sorted(glob.glob(str(DATA / 'external/pubchem/*.parquet'))):
    t = pq.read_table(f, columns=['smiles', 'inchikey14', 'exact_mass']).rename_columns(['smiles', 'ik14', 'mass'])
    tabs.append(t.append_column('src', pa.array(['pubchem'] * len(t))))
t = pa.concat_tables([x.cast(tabs[0].schema) for x in tabs])
t = t.take(pc.sort_indices(t, sort_keys=[('mass', 'ascending')]))
pq.write_table(t, WORK / 'pubchem_ext.parquet')
print('rows', len(t), 'train', len(tr))
