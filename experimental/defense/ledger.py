"""What a robot shoots or passes tells where it loaded. Amounts out are booked back over the time since it was last empty.
bursts(g,k): [(i0,i1,amount,kind)]  kind 1 = shots at its own hub from its own side, 2 = passes that really go toward its own side (2 m or more)
visits(g,k): stays on the opponents' side with what went out before, during and after"""
import numpy as np
from grid import HZ,L,W,runs
BF=5.2225; AZ=4.028; ADV=2.0; GAPB=3.0; MINB=3
def near_wall_x(g,k): x=np.where(g['use'][k],g['x'][k],np.nan).astype(float); return x if k<3 else L-x          # distance from the opponents' wall
def bursts(g,k):
    l=g['L']; X=near_wall_x(g,k); n=len(X); out=[]
    f=(lambda x:x) if k<3 else (lambda x:L-x)
    m=l[:,1]==k; q=l[m]; i=q[:,0].astype(int); shot=(q[:,3]==1)&(np.nan_to_num(X[i],nan=13)>L-BF-1.5); adv=f(q[:,7])-f(q[:,5]); ps=(q[:,3]==2)&(np.nan_to_num(adv,nan=-9)>=ADV)
    for kind,s in((1,shot),(2,ps)):
        t=np.sort(i[s])
        if not len(t): continue
        for b in np.split(t,np.flatnonzero(np.diff(t)>GAPB*HZ)+1):
            if len(b)>=MINB: out.append((int(b[0]),int(b[-1])+1,len(b),kind))
    return sorted(out)
def visits(g,k,minv=3.0,gap=3.0):
    X=near_wall_x(g,k); live=g['live']&g['tele']; n=len(X); on=np.nan_to_num(X,nan=99)<BF
    for a,b in runs(~on):                                        # short looks outside and short holes in the track stay one visit
        if a>0 and b<n and b-a<=gap*HZ: on[a:b]=True
    B=bursts(g,k); neu=(X>=BF)&(X<L-BF)&live; own=(X>=L-BF)&live; V=[]
    for a,b in runs(on&live):
        if (b-a)/HZ<minv: continue
        last=max([z for _,z,_,_ in B if z<=a],default=int(np.flatnonzero(live)[0])); pin=sum(q for s,z,q,t in B if t==2 and s>=a-2 and s<b)
        nxt=next(((s,z,q,t) for s,z,q,t in B if s>=b),None); nextv=next((c for c,d in runs(on&live) if c>=b and d-c>=minv*HZ),n)
        after=0; nsec=osec=0.
        if nxt and nxt[0]<=nextv: after=nxt[2]; nsec=neu[b:nxt[0]].sum()/HZ; osec=own[b:nxt[0]].sum()/HZ
        end=nxt[0] if nxt and nxt[0]<=nextv else nextv
        V.append(dict(a=a,b=b,s=(b-a)/HZ,passes=pin,after=after,wait=(end-b)/HZ,neu_after=nsec,own_after=osec,neu_before=neu[last:a].sum()/HZ,own_before=own[last:a].sum()/HZ,last=last,ends_match=not live[min(n-1,b+3*HZ):].any(),home=bool((X[b:min(n,b+10*HZ)]>L-AZ).any())))
    return V
