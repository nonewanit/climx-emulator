"""Monthly +/-30-day rain quantiles on no-leap years, without holding-out leaks.

Cache per-year statistics only. Regression is refitted separately in each fold.
"""
import os,sys,numpy as np,torch
sys.path.insert(0,'./v3')
import emu
levels=[.3,.5,.7,.8,.9,.95,.98,.995]
lv=torch.tensor(levels,device='cuda')
for sc in ['hist','ssp126','ssp370','ssp585']:
    path=f'{emu.CL}/{sc}_pr_qm.npy'
    if os.path.exists(path): continue
    a=np.load(f'{emu.CL}/{sc}_pr.npy',mmap_mode='r')
    Y=int(np.ceil(len(a)/365)); out=np.empty((Y,12,len(levels),emu.C),'f4')
    for y in range(Y):
        x=torch.tensor(np.array(a[y*365:(y+1)*365]),device='cuda').float()
        if len(x)<365: x=torch.cat([x,x[-1:]],0)
        for m,mid in enumerate(emu.MID):
            days=(np.arange(int(mid)-30,int(mid)+31)%365)
            out[y,m]=torch.quantile(x[days],lv,dim=0).cpu().numpy()
    np.save(path,out);print('Monthly',sc,out.shape,flush=True)
