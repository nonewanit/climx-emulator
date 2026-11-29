"""Strict schema assembly with no fitted/index-domain transformations."""
from pathlib import Path
import pandas as pd,numpy as np,pyarrow.parquet as pq,json,hashlib
R=Path(__file__).resolve().parent;A=R/'artifacts/session9'
cols=['TXx','TNn','SU','TR','FD','ID','WSDI','CSDI','GSL','Rx5day','CDD','CWD','R95p','R10mm','SDII']
domains=[dict(np.load(R/f'v9/final9_{d}.npz')) for d in ['land','ocean']]
df=pd.DataFrame({'row_id':np.arange(4755456,dtype='int64')})
for k in cols:
    a=np.full((86,55296),np.nan,'f4')
    for d in domains:a[:,d['cells']]=d[k]
    assert np.isfinite(a).all(),k
    df[k]=a.ravel()
sample=pq.ParquetFile('/kaggle/input/climx-main-track/sample_submission.parquet')
assert list(df)==sample.schema.names and len(df)==sample.metadata.num_rows
path=R/'submission_v9.parquet';df.to_parquet(path,index=False)
receipt=dict(file=path.name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(df),columns=list(df))
(A/'artifact_manifest.json').write_text(json.dumps(receipt,indent=2));print(receipt)
