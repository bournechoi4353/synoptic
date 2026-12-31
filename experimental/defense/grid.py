"""One match as a grid with 5 samples a second. match(meta, frames) reads the two files of a match in Vision Scout's open data format.
Positions stay absolute (metres, blue wall x=0). Nothing here judges what a robot does. The keys that core3.analyse needs are in the README."""
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent; HZ=5; L,W=16.541,8.069
SL=("R1","R2","R3","B1","B2","B3"); GAP=2.0; STALL=1.3

def runs(m):
    d=np.diff(np.concatenate([[0],np.asarray(m,np.int8),[0]])); return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))
def steps(rows,n,k=None):
    """step list [[frame,value],...] -> value per frame"""
    out=np.full(n,np.nan)
    for i,(a,v) in enumerate(rows):
        b=rows[i+1][0] if i+1<len(rows) else n
        if v is None: continue
        if k is not None: v=v[k]
        if v is None: continue
        out[max(0,a):b]=v
    return out
def hold(a):
    i=np.where(np.isfinite(a),np.arange(len(a)),-1); i=np.maximum.accumulate(i); return np.where(i>=0,a[np.maximum(i,0)],np.nan)

def match(meta,fr):
    fps=float(meta['fps']); ev=meta['events']; N=int(fr['frames']); f0=int(fr['tracks_f0'])
    if any(ev.get(k) is None for k in('match_start','teleop_start','match_end')): return None
    st=fps/HZ; F=np.round(np.arange(ev['match_start'],ev['match_end'],st)).astype(int); F=F[F<N]; n=len(F)
    cut=np.zeros(N,bool)
    for a,b,*_ in (meta.get('broadcast_stalls') or {}).get('cuts') or []: cut[max(0,a):b]=True
    clock=steps((fr.get('overlay') or {}).get('timer_s') or [],N); live=~cut
    tele=np.zeros(N,bool); tele[ev['teleop_start']:ev['match_end']]=True
    edge=np.flatnonzero(np.concatenate([[True],~(clock[1:]==clock[:-1]),[True]]))
    for a,b in zip(edge[:-1],edge[1:]):
        a2=max(a,ev['teleop_start'])
        if b<=ev['match_end'] and (b-a2)/fps>STALL: live[a2:b]=False
    o=fr.get('overlay') or {}
    g=dict(id=fr['id'],event=meta.get('event_key'),fps=fps,yt=(meta.get('youtube') or {}).get('id'),yt_off=(meta.get('youtube') or {}).get('offset_s') or 0.0,
           label=(meta.get('tba') or {}).get('label'),level=(meta.get('tba') or {}).get('comp_level'),field_view=meta.get('field_view'),
           F=F,t=(F-ev['match_start'])/fps,tele=tele[F],live=live[F],shift=hold(steps(o.get('shift_num') or [],N))[F],
           arrow=np.array([hold(steps(o.get(c+'_arrow') or [],N))[F] for c in('red','blue')]),
           afuel=np.array([hold(steps(o.get(c+'_fuel') or [],N))[F] for c in('red','blue')]),
           exported=meta.get('exported_at'),needs_check=[(meta.get('identity_check') or {}).get(c,{}).get('needs_check') for c in('red','blue')])
    g['team']=[str((meta['robots'].get(s) or {}).get('team') or '') for s in SL]
    A={k:np.full((6,n),np.nan) for k in('x','y','head','fuel','flo','fhi','u','v')}; use=np.zeros((6,n),bool); det=np.zeros((6,n),bool); idok=np.zeros((6,n),bool); hs=np.zeros((6,n),'S1'); box=np.full((6,n,4),np.nan,np.float32)
    H=fr.get('headings') or {}
    for k,s in enumerate(SL):
        t=(fr.get('tracks') or {}).get(s) or {}; stt=t.get('status') or ''; m=len(stt)
        fu=(fr.get('fuel') or {}).get(s)
        if fu:
            for j,nm in enumerate(('fuel','flo','fhi')): A[nm][k]=hold(steps(fu,N,j))[F]
        if not m: continue
        i=F-f0; ok=(i>=0)&(i<m); i=np.clip(i,0,m-1)
        num=lambda z:np.array([np.nan if q is None else q for q in z],float)
        x,y=num(t['x']),num(t['y']); p=t.get('pos_state'); c=np.frombuffer((p if isinstance(p,str) and len(p)==m else stt).encode(),'S1')
        u=(c==b'd')|(c==b'v'); d0=u.copy()
        for a,b in runs(c==b'c'):
            if (b-a)/fps<=GAP and a>0 and b<m: u[a:b]=True
        u&=np.isfinite(x)&np.isfinite(y)
        A['x'][k]=np.where(ok,x[i],np.nan); A['y'][k]=np.where(ok,y[i],np.nan); use[k]=ok&u[i]; det[k]=ok&d0[i]
        if t.get('u'): A['u'][k]=np.where(ok,num(t['u'])[i],np.nan); A['v'][k]=np.where(ok,num(t['v'])[i],np.nan)
        for j in range(4):
            if t.get('b%d'%j): box[k,:,j]=np.where(ok,num(t['b%d'%j])[i],np.nan)
        q=t.get('id_state') or ''
        idok[k]=ok&(np.frombuffer(q.encode(),'S1')[i]!=b'U') if len(q)==m else ok
        h=(H.get('robots') or {}).get(s)
        if h:
            hi=((F-H['f0'])//H['step']); dg=num(h['deg']); o2=(hi>=0)&(hi<len(dg)); hi=np.clip(hi,0,len(dg)-1)
            A['head'][k]=np.where(o2,dg[hi],np.nan); hs[k]=np.where(o2,np.frombuffer((h.get('sure') or '-'*len(dg)).encode(),'S1')[hi],b'-')
    la=fr.get('launches') or {}; fl=la.get('fields') or []; hub=np.zeros((6,n)); pas=np.zeros((6,n))
    for r in la.get('rows') or []:
        r=dict(zip(fl,r)); s=r.get('slot')
        if s not in SL or r.get('launch_frame') is None: continue
        j=int((r['launch_frame']-ev['match_start'])/st)
        if 0<=j<n: (hub if r['target']=='own_hub' else pas if r['target']=='pass' else np.zeros((6,n)))[SL.index(s),j]+=1
    g.update({k:v.astype(np.float32) for k,v in A.items()}); g.update(use=use,det=det,idok=idok,hs=hs,hub=hub.astype(np.int16),pas=pas.astype(np.int16),box=box)
    LN=[]
    for r in la.get('rows') or []:
        r=dict(zip(fl,r)); j=(r['launch_frame']-ev['match_start'])/st if r.get('launch_frame') is not None else -1
        if 0<=j<n: LN.append((int(j),SL.index(r['slot']) if r.get('slot') in SL else -1,SL.index(r['best_slot']) if r.get('best_slot') in SL else -1,{'own_hub':1,'pass':2}.get(r.get('target'),0),*[np.nan if r.get(q) is None else float(r[q]) for q in('conf','launch_x','launch_y','land_x','land_y')],{None:0,'ambiguous':1,'hub_exit':2,'human_player':3,'stream':4}.get(r.get('unassigned_reason'),5),1 if r.get('launcher_status')=='detected' else 0))
    g['L']=np.array(LN,float).reshape(-1,11)
    rf={}
    for r in meta['tables'].get('robot_fuel') or []: rf[r['slot'],r['period']]=(r.get('fuel_est'),r.get('fuel_low'),r.get('fuel_high'),r.get('hub_launches_detected'),r.get('start_frame'),r.get('end_frame'))
    g['rf']=rf; g['official']={c:(meta.get('tba') or {}).get(c,{}).get('hub') for c in('red','blue')}; g['tot']={c:((meta.get('tba') or {}).get(c,{}).get('auto_points'),(meta.get('tba') or {}).get(c,{}).get('teleop_points')) for c in('red','blue')}
    return g
