"""Strict submission assembly: no transformations of computed index maps."""
import numpy as np, pandas as pd, hashlib, json
from pathlib import Path
R = Path('.')
(R/'artifacts/session7').mkdir(parents=True, exist_ok=True)
cols = ['TXx','TNn','SU','TR','FD','ID','WSDI','CSDI','GSL','Rx5day','CDD','CWD','R95p','R10mm','SDII']
domains = [dict(np.load(R/f'v7/final7_{d}.npz')) for d in ['land','ocean']]
df = pd.DataFrame({'row_id':np.arange(86*192*288,dtype=np.int64)})
for k in cols:
    a = np.full((86,192*288),np.nan,np.float32)
    for D in domains: a[:,D['cells']] = D[k]
    assert np.isfinite(a).all(),k
    df[k] = a.ravel()
import pyarrow.parquet as pq
sample = pq.ParquetFile('/kaggle/input/climx-main-track/sample_submission.parquet')
assert df.shape == (sample.metadata.num_rows,16)
assert list(df) == sample.schema.names
path = R/'submission_v7.parquet'; df.to_parquet(path,index=False)
receipt = dict(file=path.name,bytes=path.stat().st_size,rows=len(df),columns=list(df),
               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
(R/'artifacts/session7/artifact_manifest.json').write_text(json.dumps(receipt,indent=2))
print(receipt)
