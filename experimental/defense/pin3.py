"""Pins from positions: two opponents close together, both hardly moving for 2 s or more. Solid field elements come from the game file."""
import numpy as np, feat
from grid import HZ,runs
P=dict(close=1.45,move=.40,sec=2.0,merge=.8,half=.42)
def close_gaps(m,k):
    m=m.copy()
    for a,b in runs(~m):
        if a>0 and b<len(m) and b-a<=k: m[a:b]=True
    return m
def wall(x,y,game):
    w=np.minimum.reduce([x,game.L-x,y,game.W-y])
    for a,b,c,d in game.solids: w=np.minimum(w,np.hypot(np.maximum(np.maximum(a-x,x-c),0),np.maximum(np.maximum(b-y,y-d),0)))
    return w-P['half']
def spread(x,y,k):
    """largest box diagonal of the k-step windows; value at each step = the best window that covers it"""
    n=len(x); o=np.full(n,np.inf); sw=np.lib.stride_tricks.sliding_window_view; a,b=sw(x,k),sw(y,k); ok=np.isfinite(a).mean(1)>.8; r=np.full(len(a),np.inf)
    if ok.any(): r[ok]=np.hypot(np.nanmax(a[ok],1)-np.nanmin(a[ok],1),np.nanmax(b[ok],1)-np.nanmin(b[ok],1))
    for i,v in enumerate(r): o[i:i+k]=np.minimum(o[i:i+k],v)
    return o
def cand(g,game,X=None,p=None):
    p={**P,**(p or {})}; X=X if X is not None else feat.tracks(g)[0]; k=int(p['sec']*HZ); live=g['live']; still=[spread(X[0,i],X[1,i],k)<p['move'] for i in range(6)]; out=[]
    for d in range(3):
        for j in range(3,6):
            with np.errstate(invalid='ignore'): dist=np.hypot(*(X[:,d]-X[:,j])); m=close_gaps((dist<p['close'])&still[d]&still[j]&live,int(p['merge']*HZ))
            for a,b in runs(m):
                if (b-a)/HZ<p['sec']: continue
                w=[float(np.nanmedian(wall(X[0,i,a:b],X[1,i,a:b],game))) for i in(d,j)]
                out.append(dict(r=d,b=j,i0=int(a),i1=int(b),D=float(np.nanmedian(dist[a:b])),wall=w,x=float(np.nanmean(X[0,[d,j],a:b])),y=float(np.nanmean(X[1,[d,j],a:b])),tele=bool(g['tele'][a:b].mean()>.5)))
    return out
