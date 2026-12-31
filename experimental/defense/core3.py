"""Kinds of defense from positions over time. This part knows no game: areas, ways in and rules come from games/<year>.json through class Game.
analyse(g, game, ledger.visits) -> dict of bool[6,n] per kind, several may hold at once: press (one robot is pressed), deny (a place is held), pin, path, steal and maybe (sure and possible), clear (a hint only), unknown (on the other side, purpose not known), stop;
plus press_t (slot pressed), deny_t (who tries), place (1 way in, 2 in the area it needs, 3 open field)"""
import json; import numpy as np
from grid import HZ,R,runs
import feat,pin3
P=dict(close=1.6,near=.4,held=.75,flee=-.35,openB=.15,chaseB=.7,chase_v=.35,chase_d=3.5,merge=1.6,min_press=1.5,       # pressing: kept from the first version
       band=2.7,reach=5.0,cover_m=1.6,cover=.5,tries_s=1.6,shift_m=1.0,shift=.65,gap=2.0,min_deny=4.0,hold_after=15.0,       # holding a place
       stop_m=.30,stop_s=8.0,visit_s=3.0,steal_out=6,late=15.0,open_after=8.0,open_before=5.0,raid_s=20.0,raid_press=3.0,sweep_s=3.0,sweep_deep=2.0,sweep_out=1.2,path_hit=1.8,path_v=.8,path_far=1.5,path_gap=12.0,path_min=2,pin_still=25.0,pin_there=.8,load_s=15.0,sweep_back=8.0,sweep_link=12.0)
CH=dict(stealing=.43,defending=.48,neither=.09)      # chance that 'on their side, unknown' is one of these, from only 23 labelled stretches
def close(m,k):
    m=m.copy()
    for a,b in runs(~m):
        if a>0 and b<len(m) and b-a<=k: m[a:b]=True
    return m
def seg_near(p,segs):
    """nearest point of the ways in to each position: (point[2,n], distance[n])"""
    best=np.full(p.shape[1],np.inf); q=np.full(p.shape,np.nan)
    for a,b in segs:
        a,b=np.array(a,float),np.array(b,float); d=b-a; t=np.clip(((p-a[:,None])*d[:,None]).sum(0)/max(d@d,1e-9),0,1); c=a[:,None]+d[:,None]*t; r=np.hypot(*(p-c)); u=r<best; best[u]=r[u]; q[:,u]=c[:,u]
    return q,np.where(np.isfinite(p[0]),best,np.nan)
def inside(p,poly):
    x,y=p; r=np.zeros(len(x),bool); P_=poly
    for (x1,y1),(x2,y2) in zip(P_,P_[1:]+P_[:1]):
        if y1!=y2: r^=((y1>y)!=(y2>y))&(x<(x2-x1)*(y-y1)/(y2-y1)+x1)
    return r&np.isfinite(x)
class Game:
    def __init__(s,year): s.__dict__.update(json.loads((R/f'games/{year}.json').read_text())); s.L,s.W=s.field; s.main=[a for a in s.areas if a.get('ways_xy')]
    def view(s,X,slot):
        """positions as the alliance of `slot` sees them, own wall at x=0"""
        if (slot<3)==(s.wall_at_0=='blue'): return np.stack([s.L-X[0],s.W-X[1]]) if s.turn=='rotate' else np.stack([s.L-X[0],X[1]])
        return X.copy()
    def counts(s,g):
        """per alliance (red, blue) and step: does scoring count now"""
        n=len(g['t']); return (np.nan_to_num(g['arrow'],nan=1)>.5) if s.counts_when=='overlay arrow' else np.ones((2,n),bool)
def stopped(X,busy,p):
    w=int(p['stop_s']*HZ); out=np.zeros(X.shape[1],bool)
    if len(out)<w: return out
    a,b=(np.lib.stride_tricks.sliding_window_view(X[c],w) for c in(0,1)); ok=np.isfinite(a).mean(1)>.7; r=np.full(len(a),9.); r[ok]=np.hypot(np.nanmax(a[ok],1)-np.nanmin(a[ok],1),np.nanmax(b[ok],1)-np.nanmin(b[ok],1))
    for i in np.flatnonzero(r<=p['stop_m']): out[i:i+w]=True
    return out&~busy
def analyse(g,game,out_after=None,p=None):
    """out_after(g,k) -> list of visits with what the robot shot or passed (only where the data has it)"""
    p={**P,**(p or {})}; X,V=feat.tracks(g); n=X.shape[2]; live=g['live']&g['tele']; z=lambda:np.zeros((6,n),bool)
    K=dict(path=z(),pin=z(),unknown=z(),chance=np.full((6,n),np.nan),press=z(),deny=z(),steal=z(),maybe=z(),clear=z(),stop=z(),there=z(),wait=z(),press_t=np.full((6,n),-1),deny_t=np.full((6,n),-1),place=np.zeros((6,n),int),area=np.full((6,n),-1),visits={})
    with np.errstate(invalid='ignore'):
        O={k:[game.view(X[:,j],k) for j in range(6)] for k in(0,3)}                               # everybody as red / blue sees it
        own=[seg_near(O[0 if j<3 else 3][j],game.main[0]['ways_xy']) for j in range(6)]; home=np.array([inside(O[0 if j<3 else 3][j],game.main[0]['poly']) for j in range(6)])
        for d in range(6):
            busy=np.convolve((g['hub'][d]+g['pas'][d])>0,np.ones(21),'same')>0; K['stop'][d]=stopped(X[:,d],busy,p)&live
        # --- pins: two opponents still and touching. Not a stopped robot, unless one of them stands there far longer than a pin can last
        PT=[]
        for c in pin3.cand(g,game,X):
            a,b=c['i0'],c['i1']; w=slice(a,b); prs=(c['r'],c['b']); long=False
            for d in prs:
                for x,y in runs(K['stop'][d]):
                    if min(y,b)>max(x,a) and (y-x)/HZ>p['pin_still']: long=True
            if long or not c['tele']: continue
            q=slice(max(0,a-12),b); u=X[:,prs[1],q]-X[:,prs[0],q]; m=np.maximum(np.hypot(*u),.3); mean=lambda v:float(np.nanmean(v)) if np.isfinite(v).any() else 0.; push=mean((V[:,prs[0],q]*u).sum(0)/m)+mean((V[:,prs[1],q]*u).sum(0)/m)
            at=[float(inside(game.view(X[:,d],0 if d>=3 else 3),game.main[0]['poly_wide'])[w].mean()>.5) for d in prs]
            sc=np.clip(c['wall'][0]-c['wall'][1],-1,1)+.8*np.clip(push,-.6,.6)+p['pin_there']*(at[0]-at[1]); by,held=(prs if sc>0 else prs[::-1])
            PT.append((by,held,a,b)); K['pin'][by,w]=live[w]
            for d in prs:
                for x,y in runs(K['stop'][d]):
                    if min(y,b)>max(x,a): K['stop'][d,max(x,a-10):min(y,b+10)]=False
        for d in range(6):
            opp=list(range(3,6) if d<3 else range(3)); fr=opp[0]//3*3; me=O[fr][d]; st=K['stop'][d]
            # --- pressing one robot: contact that lasts and is not running away, or driving after it
            best=np.zeros(n); tg=np.full(n,-1)
            there=inside(me,game.main[0]['poly_wide'])
            for j in opp:
                f=feat.pair(X,V,d,j); B=f['ed']-f['ej']; con=(f['near']>=p['near'])&(f['D']<2.5); jn=inside(O[fr][j],game.main[0]['poly_wide'])
                c=con&there&((np.nan_to_num(B)>p['flee'])|(f['near']>=p['held']))|con&~there&(B>p['openB'])&~inside(game.view(X[:,j],d),game.main[0]['poly_wide']); ch=(f['D']<p['chase_d'])&(f['ed']>p['chase_v'])&(B>p['chaseB'])&~inside(game.view(X[:,j],d),game.main[0]['poly_wide'])
                m=(c|ch)&live&~K['stop'][j]&~st; s=m*(1+3*np.nan_to_num(f['near'])+np.clip(np.nan_to_num(B),-1,1)+3/(1+np.nan_to_num(f['D'],nan=9))); u=s>best; best[u]=s[u]; tg[u]=j
            for j in opp:
                for a,b in runs(close(tg==j,int(p['merge']*HZ))):
                    if (b-a)/HZ>=p['min_press']:
                        fr_=K['press_t'][d,a:b]<0; K['press_t'][d,a:b][fr_]=j; dw=own[j][1][a:b]; K['place'][d,a:b]=np.where(np.nan_to_num(dw,nan=9)<1.6,1,np.where(home[j,a:b],2,3))
            for by,held,a,b in PT:
                if by==d: w=slice(a,b); e_=K['press_t'][d,w]<0; K['press_t'][d,w]=np.where(e_,held,K['press_t'][d,w]); dw=own[held][1][w]; K['place'][d,w]=np.where(e_,np.where(np.nan_to_num(dw,nan=9)<1.6,1,np.where(home[held,w],2,3)),K['place'][d,w])
            K['press'][d]=(K['press_t'][d]>=0)&live
            # --- holding a place: near the ways in, nearer to the area than those outside, sliding to the way in that somebody goes for
            for ai,A in enumerate(game.main):
                if ai==0: ed,dd=seg_near(me,A['ways_xy'])
                else: ed,dd=seg_near(me,A['ways_xy'])
                pts=[seg_near(O[fr][j],A['ways_xy']) for j in opp]; ins=np.array([inside(O[fr][j],A['poly']) for j in opp]); dj=np.where(ins,99.,np.nan_to_num(np.array([q[1] for q in pts]),nan=99.)); inn=np.array([feat.rmean(np.gradient(q[1])*HZ,4) for q in pts])
                q=(dj-1.2*np.clip(-np.nan_to_num(inn),0,2)+np.where(np.nan_to_num(inn)>.6,2.,0.)).argmin(0); i=np.arange(n); le=np.array(opp)[q]; ej=np.stack([np.stack([pts[c][0][w] for c in range(len(opp))])[q,i] for w in(0,1)]); ld=dj[q,i]; mi=inside(me,A['poly'])
                post=live&(dd<p['band'])&(np.where(mi,-1,dd)<ld+.3)&(ld<90); t=post&(ld<p['reach'])&(np.nan_to_num(inn[q,i])<.6); off=ej-ed; gap=np.hypot(*off); ve=np.gradient(ed,axis=1)*HZ; sp=np.hypot(*ve); to=(ve*off).sum(0)/np.maximum(gap,.1)
                on=np.zeros(n,bool); act=np.zeros(n,bool)
                for a,b in runs(close(post,int(p['gap']*HZ))):
                    if (b-a)/HZ<p['min_deny']: continue
                    w=slice(a,b); tt=t[w]; cov=(gap[w][tt]<p['cover_m']).mean() if tt.any() else 0.; far=(gap[w]>.4)&tt; lat=np.nansum(sp[w]*far)/HZ; sh=np.nansum(np.clip(to[w],0,None)*far)/HZ/max(lat,1e-6)
                    act[w]=tt.sum()/HZ>=p['tries_s'] and (cov>=p['cover'] or (lat>=p['shift_m'] and sh>=p['shift'])) and not(lat<p['shift_m'] and cov<.8 and sh<.5); on[w]=True
                for a,b in runs(on&~act):
                    w=int(p['hold_after']*HZ)
                    if not(t[a:b].sum()/HZ<p['tries_s'] and act[max(0,a-w):b+w].any()): on[a:b]=False; K['wait'][d,a:b]=True
                on&=~st; new=on&~K['deny'][d]; K['deny'][d]|=on; K['area'][d,new]=ai; K['deny_t'][d,new&t]=le[new&t]
            # --- visits to the other side: what came out of the robot afterwards
            if game.steal_possible and out_after:
                vis=out_after(g,d); K['visits'][d]=vis
                for v in vis:
                    a,b=v['a'],v['b']; w=slice(a,b); out=v['passes']+(v['after'] if v['neu_after']<=p['open_after'] and v['wait']<=p['late'] else 0); v['out']=out; v['steals']=out>=p['steal_out']; v['sure']=v['neu_before']<=p['open_before']; free=live[w]&~K['press'][d,w]&~K['deny'][d,w]&~st[w]
                    if v['steals']:
                        # the loading: every free second of the visit, and all of the last seconds before the robot leaves or passes, contact or not
                        ld=free.copy(); t1=b; ld[max(0,t1-a-int(p['load_s']*HZ)):]=True; ld&=live[w]&~st[w]; K['steal' if v['sure'] else 'maybe'][d,w]=ld; v['p']=None
                    else:
                        K['there'][d,w]=free
                        # sweeps: from deep inside to the way out within seconds, back again, nothing shot
                        x=me[0,w]; deep=np.nan_to_num(own_depth(me[:,w],game),nan=0)>p['sweep_deep']; S=[]
                        for c in range(b-a):
                            if deep[c]:
                                e=np.flatnonzero(np.nan_to_num(dd_first(me[:,w],game)[c:c+int(p['sweep_s']*HZ)],nan=9)<p['sweep_out'])
                                if len(e): S.append((c,c+int(e[0])))
                        S=[s for u,s in enumerate(S) if u==len(S)-1 or S[u+1][1]!=s[1]]; v['sweeps']=len(S)
                        for s0,s1 in S: K['clear'][d,a+s0:a+s1+1]=True
                        for (s0,s1),(q0,q1) in zip(S[:-1],S[1:]):
                            if (q0-s1)/HZ<=p['sweep_link']: K['clear'][d,a+s1:a+q0]=True
                        K['clear'][d,w]&=~K['press'][d,w]&~K['deny'][d,w]&live[w]
                        if len(S)<2: K['clear'][d,w]=False
                        K['unknown'][d,w]=K['there'][d,w]; K['chance'][d,w]=np.where(K['unknown'][d,w],CH['stealing'],np.nan); v['pr']=float((K['press'][d,w]|K['deny'][d,w]).mean())
        # --- a path: out in the open, on the lanes home, opponent after opponent is met on its way and let go again
        for d in range(6):
            opp=list(range(3,6) if d<3 else range(3)); fr=opp[0]//3*3; Ev=[]
            for j in opp:
                pj=O[fr][j]; ej,dj=seg_near(pj,game.main[0]['ways_xy']); inn=-feat.rmean(np.gradient(dj)*HZ,2); D=np.hypot(*(X[:,d]-X[:,j])); D2=np.nan_to_num(D,nan=99); out=~inside(pj,game.main[0]['poly'])
                a_=O[fr][d]-pj; b_=ej-pj; nb=np.maximum(np.hypot(*b_),.1); al=(a_*b_).sum(0)/nb; off=np.abs(a_[0]*b_[1]-a_[1]*b_[0])/nb; front=(al>.3)&(off<1.5)&(al<6)
                for a,b in runs((D2<p['path_hit'])&live&live):
                    i=a+int(D2[a:b].argmin()); w=slice(max(0,a-8),a+1)
                    if out[a] and dj[a]>p['path_far'] and np.nanmax(np.append(inn[w],-9))>p['path_v'] and front[w].mean()>.4 and not K['stop'][d,i]: Ev.append((a,b,j))
            Ev.sort(); grp=[]
            for e in Ev:
                if grp and e[0]-grp[-1][-1][1]<=p['path_gap']*HZ: grp[-1].append(e)
                else: grp.append([e])
            for G_ in grp:
                a,b=G_[0][0],G_[-1][1]
                if len(G_)<p['path_min'] or len({e[2] for e in G_})<2 or (b-a)/HZ>60: continue
                if out_after and ((g['hub'][d,a:b].sum()+g['pas'][d,a:b].sum())>=3): continue
                dd=seg_near(O[fr][d],game.main[0]['ways_xy'])[1][a:b]; K['path'][d,max(0,a-5):b]=live[max(0,a-5):b]; K.setdefault('path_ev',[]).append((d,a,b,len(G_),float(np.nanmedian(dd))))
    return K
def dd_first(me,game): return seg_near(me,game.main[0]['ways_xy'])[1]
def own_depth(me,game): return np.where(inside(me,game.main[0]['poly']),dd_first(me,game),0.)
