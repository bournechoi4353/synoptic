"""Pair features: robot d against opponent j, in j's own view (its wall at x=0). All use positions only."""
import numpy as np
from grid import HZ,L,W
AZ,BF=4.028,5.2225          # 2026: end of the alliance zone, far face of the barrier (hub, bumps, trenches)
def smooth(a,k=5):
    m=np.isfinite(a); z=np.where(m,a,0); w=np.ones(k); s=np.convolve(z,w,'same'); c=np.convolve(m.astype(float),w,'same')
    return np.where(m&(c>=2),s/np.maximum(c,1),np.nan)
def tracks(g):
    X=np.array([[smooth(np.where(g['use'][k],g[c][k],np.nan)) for k in range(6)] for c in'xy']); return X,np.gradient(X,axis=2)*HZ
def rmean(a,h):
    """centred mean over 2h+1 steps, nan-aware; nan where under half is known"""
    m=np.isfinite(a); w=np.ones(2*h+1); s=np.convolve(np.where(m,a,0),w,'same'); c=np.convolve(m.astype(float),w,'same'); return np.where(c>=h,s/np.maximum(c,1),np.nan)
def view(X,k,j):
    """robot k in robot j's own frame"""
    return (L-X[0,k],W-X[1,k]) if j<3 else (X[0,k],X[1,k])
def pair(X,V,d,j,h=12):
    D=np.hypot(*(X[:,d]-X[:,j])); u=(X[:,j]-X[:,d])/np.maximum(D,.3); nr=D<3.5
    ed=np.where(nr,(V[:,d]*u).sum(0),np.nan); ej=np.where(nr,-(V[:,j]*u).sum(0),np.nan)      # speed toward the other one
    hx,hy=view(X,d,j); jx,jy=view(X,j,j); s=-1 if j<3 else 1
    vjy=s*V[1,j]; vdy=s*V[1,d]; vjx=s*V[0,j]; vdx=s*V[0,d]
    lag=5; pdy=np.concatenate([vjy[:lag//2+1]*0,vjy[:-(lag//2+1)]])
    return dict(D=D,ed=rmean(ed,h),ej=rmean(ej,h),near=rmean((D<1.6).astype(float)+np.where(np.isfinite(D),0,np.nan),h),hx=hx,hy=hy,jx=jx,jy=jy,vjx=vjx,vjy=vjy,vdx=vdx,vdy=vdy,
                spd=rmean(np.hypot(*V[:,d]),h),spj=rmean(np.hypot(*V[:,j]),h),
                mir=rmean(vdy*pdy,h)/np.sqrt(rmean(vdy**2,h)*rmean(pdy**2,h)+.02))
