"""Small, complete daily analog emulator using only declared ClimX lite inputs.

This educational CPU run is NOT the native-grid submission. The full native
source is bundled separately. Original implementation: MIT, 2026.
"""
from pathlib import Path
import glob,os,numpy as np,xarray as xr,pandas as pd

VARS=['tas','tasmax','tasmin','pr']
COLS=['TXx','TNn','SU','TR','FD','ID','WSDI','CSDI','GSL','Rx5day','CDD','CWD','R95p','R10mm','SDII']

def locate():
    files=glob.glob('/kaggle/input/**/*subsampled_16_test_forcings_ssp245.nc',recursive=True)
    files+=glob.glob(os.environ.get('CLIMX_LITE','.')+'/*subsampled_16_test_forcings_ssp245.nc')
    if not files: raise FileNotFoundError('Attach climx-main-track competition input')
    return Path(files[0]).parent

def load(base,key):
    name={'hist':'hist_train_1932_2014','ssp245':'test_forcings_ssp245'}.get(key,'train_'+key)
    f=base/f'NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_{name}.nc'
    with xr.open_dataset(f) as d:
        ds=d.isel(forcing_scenario=0,drop=True).load()
    return ds

def fit(base,train):
    """Forcing-driven monthly-mean change, preserving coherent daily analogs."""
    datasets={s:load(base,s) for s in ['hist']+list(train)}
    parts=[]
    for s,d in datasets.items():
        years=np.unique(d.time.dt.year.values)
        f=np.log(d.CO2_LBC.values)
        fy=d.time_year.dt.year.values
        for y in years:
            if s=='hist' and y<1961: continue
            days=d.sel(time=str(y))
            if len(days.time)!=365: continue
            vals={v:days[v].values.astype('f4') for v in VARS}
            parts.append((s,int(y),float(f[fy==y][0]),vals))
    forcing=np.array([p[2] for p in parts]); fc=forcing-forcing.mean()
    months=np.repeat(np.arange(12),[31,28,31,30,31,30,31,31,30,31,30,31])
    coef={}
    for v in VARS:
        m=np.stack([np.stack([p[3][v][months==j].mean(0) for j in range(12)]) for p in parts])
        if v=='pr': m=np.log(np.maximum(m,1e-10))
        coef[v]=np.einsum('y,ymij->mij',fc,m-m.mean(0))/(fc@fc)
    return dict(pool=parts,forcing=forcing,coef=coef,historical=datasets['hist'])

def daily(model,target,member=0,members=4):
    """One coherent 86-year realization. All maps are generated before indices."""
    out={v:[] for v in VARS}; years=np.unique(target.time_year.dt.year.values)
    raw=np.log(target.CO2_LBC.values)
    mids=np.cumsum([31,28,31,30,31,30,31,31,30,31,30,31])-np.array([31,28,31,30,31,30,31,31,30,31,30,31])/2
    xp=np.r_[mids[-1]-365,mids,mids[0]+365]; days=np.arange(365)+.5
    j=np.searchsorted(xp,days)-1; w=(days-xp[j])/(xp[j+1]-xp[j])
    for y,f in zip(years,raw):
        order=np.argsort(np.abs(model['forcing']-f),kind='stable')[:max(16,members)]
        pick=order[int((member+.5)*len(order)/members)]
        _,_,source,vals=model['pool'][pick]; dg=f-source
        n=364 if y==2100 else 365
        for v in VARS:
            b=model['coef'][v]; bb=np.concatenate([b[-1:],b,b[:1]])
            delta=(bb[j]*(1-w[:,None,None])+bb[j+1]*w[:,None,None])*dg
            field=vals[v]*np.exp(np.clip(delta,-.7,.7)) if v=='pr' else vals[v]+delta
            out[v].append(field[:n].astype('f4'))
    times=xr.date_range('2015-01-01',periods=86*365-1,freq='D',calendar='noleap',use_cftime=True)
    ds=xr.Dataset({v:(('time','lat','lon'),np.concatenate(a)) for v,a in out.items()},coords={'time':times,'lat':target.lat,'lon':target.lon})
    ds['tasmax']=xr.where(ds.tasmax<ds.tas,ds.tas,ds.tasmax)
    ds['tasmin']=xr.where(ds.tasmin>ds.tas,ds.tas,ds.tasmin)
    for v in VARS: ds[v].attrs['units']='kg m-2 s-1' if v=='pr' else 'K'
    return ds

def official_indices(ds,historical):
    from ClimX.src import indices_xclim as I
    fn=dict(TXx=I.txx,TNn=I.tnn,SU=I.su,TR=I.tr,FD=I.fd,ID=I.id_days,WSDI=I.wsdi,CSDI=I.csdi,GSL=I.gsl,
            Rx5day=I.rx5day,CDD=I.cdd,CWD=I.cwd,R95p=I.r95p,R10mm=I.r10mm,SDII=I.sdii)
    out={}
    for k,f in fn.items():
        kw={'historical_data_path':historical} if k in ['WSDI','CSDI','R95p'] else {}
        a=f(ds,**kw)
        if k in ['TXx','Rx5day']: a=a.resample(time='YS').max()
        if k=='TNn': a=a.resample(time='YS').min()
        out[k]=a.transpose('time','lat','lon').values.astype('f4')
    return out

def infer(model,target,members=4):
    accum={k:np.zeros((86,12,18),'f8') for k in COLS}
    for m in range(members):
        ds=daily(model,target,m,members)
        pred=official_indices(ds,model['historical'])
        for k in COLS: accum[k]+=pred[k]
    return {k:(a/members).astype('f4') for k,a in accum.items()}

def score(truth,pred):
    """Diagnostic lite-grid regional rnNSE; not the native official metric."""
    from ClimX import rnNSE
    mask,_=rnNSE._decode_mask()
    blocks=mask.reshape(12,16,18,16).transpose(0,2,1,3).reshape(12,18,256)
    regions=np.full((12,18),-1)
    for i in range(12):
        for j in range(18):
            z=blocks[i,j]; z=z[z>=0]
            if len(z)>=128:
                v,n=np.unique(z,return_counts=True);regions[i,j]=v[n.argmax()]
    lat=np.linspace(-90,90,192).reshape(12,16).mean(1)
    w=np.broadcast_to(np.cos(np.deg2rad(lat))[:,None],(12,18)); per={}
    for k in COLS:
        y=truth[k].astype('f8');p=pred[k].astype('f8');var=y.var(0)
        r=1-((y-p)**2).mean(0)/np.maximum(var,1e-6);nn=r/(2-r)
        rr=[]
        for region in np.unique(regions[regions>=0]):
            take=(regions==region)&(var>1e-6)
            if take.any():rr.append(np.average(nn[take],weights=w[take]))
        per[k]=float(np.mean(rr))
    return float(np.mean(list(per.values()))),per

def write_submission(pred,path):
    import pyarrow as pa,pyarrow.parquet as pq
    writer=None
    for y in range(86):
        frame={'row_id':np.arange(y*55296,(y+1)*55296,dtype='int64')}
        for k in COLS:
            a=np.repeat(np.repeat(pred[k][y],16,axis=0),16,axis=1).ravel()
            assert np.isfinite(a).all();frame[k]=a
        tab=pa.table(frame)
        if writer is None: writer=pq.ParquetWriter(path,tab.schema)
        writer.write_table(tab)
    writer.close()
    q=pq.ParquetFile(path)
    assert q.metadata.num_rows==4755456 and q.schema.names==['row_id']+COLS
    return {'rows':q.metadata.num_rows,'columns':len(q.schema.names),'file':Path(path).name}
