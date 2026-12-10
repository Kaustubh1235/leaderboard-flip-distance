"""Inventory file schemas and values before implementing either scoring rule."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

for b in ('rb1','rb2'):
    root = Path('data', b + '-results')
    for folder in ('eval-set','eval-set-scores'):
        files = sorted((root / folder).rglob('*.json'))
        print(b, folder, len(files))
        schemas = Counter()
        for p in files:
            try:
                d = json.loads(p.read_bytes())
            except ValueError as ex:
                print(p, str(ex))
                continue
            keys = tuple(sorted(d))
            if folder == 'eval-set':
                if not schemas:
                    print(p, d)
                keys = tuple(k for k in keys if k in ['average','overall','model','Ties','Chat','prior_sets'])
            elif not schemas[keys]:
                print(p, [(k,len(d[k]) if isinstance(d[k],list) else str(d[k])[:60]) for k in keys])
                print('ids',str(d.get('id',[])[:6])[:150],len(set(map(str,d.get('id',[])))))
                if 'results' in d:
                    print('results',Counter(map(str,d['results'])).most_common(10))
                if b=='rb2' and 'Ties' in d.get('subset',[]):
                    k=d['subset'].index('Ties')
                    print('Ties',[(key,str(d[key][k])[:140]) for key in ('id','results','scores','num_correct') if key in d])
            schemas[keys]+=1
        print('schemas',list(schemas.values()))
if __name__ == '__main__':
    d=pq.read_table(next(Path('data/rb2/data').glob('test*'))).to_pandas()
    print('rb2 parquet id unique',d.id.nunique(),d.groupby('subset').id.nunique())
    print(d[d.id.duplicated(False)][['id','subset','num_correct','num_incorrect']].head(20))
