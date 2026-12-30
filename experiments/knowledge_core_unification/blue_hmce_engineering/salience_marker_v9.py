"""V9b field-local salience control. Literal field markers donate only to their own values.
No category donor / unrelated action/query/role/name weights modified.
"""
from __future__ import annotations
import numpy as np
from typed_geometry import require
from salience_v9 import SalienceV9,Group,parse

def marker_groups(w):
    f=parse(w.raw);require(f is not None,'source grammar refused')
    refs=tuple(p.identity.text(w.raw)for p in f.participants);require(len(set(refs))==2,'ambiguous refs')
    intervals=[];i=0
    for p in w.pieces:intervals.append((i,i+len(p)));i+=len(p)
    pos={full:i for i,full in enumerate(w.retained)};full=b' '+w.raw;used=set();out=[]
    def field(participant,name,start,end,optional=False):
        a,b=start+1,end+1
        ix=tuple(i for i,(l,r)in enumerate(intervals)if l<b and r>a)
        ok=bool(ix and intervals[ix[0]][0]<=a and intervals[ix[-1]][1]>=b and all(i in pos for i in ix))
        if ok:
            ok=all(not full[l:min(r,a)].strip() if l<a else True for l,r in (intervals[i]for i in ix))and all(not full[max(l,b):r].strip() if r>b else True for l,r in (intervals[i]for i in ix))
        if not ok:
            if optional:return None
            raise ValueError('partial or mixed retained '+name)
        require(not used.intersection(ix),'overlapping marker/value occurrence')
        used.update(ix)
        return Group(participant,refs[participant],name,(start,end),ix,tuple(pos[i]for i in ix))
    for j,p in enumerate(f.participants):
        # Literal type markers from grammar span boundaries, never inferred missing tokens.
        require(w.raw[p.name.end:p.identity.start]==b' ref 'and w.raw[p.identity.end:p.measurement.start]==b' mass ','exact field marker grammar')
        rm=field(j,'ref_marker',p.name.end+1,p.identity.start-1,True)
        mm=field(j,'mass_marker',p.identity.end+1,p.measurement.start-1)
        if rm is not None:out.append(rm)
        out.append(mm)
        # When actual BPE splits R from numeric suffix, common R can donate to suffix;
        # if a merged token spans both, retain whole ref and use only ref marker donor.
        prefix=field(j,'ref_prefix',p.identity.start,p.identity.start+1,True)
        if prefix is not None:
            out.append(prefix);out.append(field(j,'ref_value',p.identity.start+1,p.identity.end))
        else:out.append(field(j,'ref_value',p.identity.start,p.identity.end))
        out.append(field(j,'mass_value',p.measurement.start,p.measurement.end))
        require(rm is not None or prefix is not None,'no actual retained ref marker/prefix donor')
    return tuple(out)

class MarkerSalienceV9(SalienceV9):
    @staticmethod
    def _groups(w):return marker_groups(w)
    def _pools(self,w,gs,p):
        by={g.field:np.asarray(g.local_indices,dtype=int)for g in gs if g.participant==p}
        ref_donor=np.concatenate([by[k]for k in ('ref_marker','ref_prefix')if k in by])
        mass_donor=by['mass_marker']
        ref_value=by['ref_value'];mass_value=by['mass_value']
        return ((ref_donor,ref_value),(mass_donor,mass_value))
    def _weight_delta(self,w,gs,fraction,share):
        d=np.zeros_like(w);budget={}
        for p in (0,1):
            pools=self._pools(w,gs,p)
            donors=[float(w[a].sum())for a,b in pools]
            caps=[min(self.config.max_transfer*donor,(self.config.max_multiplier-1)*float(w[b].sum()))for donor,(a,b)in zip(donors,pools)]
            transfer=min(fraction*sum(donors),sum(caps))
            if transfer<=1e-12:return None
            r=float(np.clip(share*transfer,max(0.,transfer-caps[1]),min(caps[0],transfer)))
            for (a,b),amount in zip(pools,(r,transfer-r)):
                d[a]=-w[a]*(amount/float(w[a].sum()));d[b]=w[b]*(amount/float(w[b].sum()))
            budget[p]=transfer
        return d,budget
    def _valid(self,base,d,gs):
        if not super()._valid(base,d,gs):return False
        for p in (0,1):
            for a,b in self._pools(base,gs,p):
                if abs(float(d[a].sum()+d[b].sum()))>1e-10*max(1.,float(base[np.r_[a,b]].sum())):return False
        return True
    def _sham_candidates(self,base,d,gs,fraction,share,scale,rng):
        choices=[]
        for alt in (1-share,.05,.15,.25,.5,.75,.9):
            if abs(alt-share)<1e-12:continue
            g=self._weight_delta(base,gs,fraction,alt)
            if g is not None:choices.append(g[0]*scale)
        # Within each local field budget, permute true delta among actual occurrences.
        for _ in range(self.config.sham_trials):
            z=d.copy()
            for p in (0,1):
                for a,b in self._pools(base,gs,p):
                    ix=np.r_[a,b];z[ix]=d[ix[rng.permutation(len(ix))]]
            choices.append(z)
        return choices

class PooledMarkerSalienceV9(MarkerSalienceV9):
    """Alternative marker donor pool within each participant, not across participants.
    Can give mass-marker budget to identity suffix; B/name/action/query untouched.
    """
    def _weight_delta(self,w,gs,fraction,share):
        d=np.zeros_like(w);budget={}
        for p in (0,1):
            pools=self._pools(w,gs,p);donor=np.concatenate((pools[0][0],pools[1][0]))
            rix,aix=pools[0][1],pools[1][1]
            total=float(w[donor].sum());rmax=(self.config.max_multiplier-1)*float(w[rix].sum());amax=(self.config.max_multiplier-1)*float(w[aix].sum())
            transfer=min(fraction*total,self.config.max_transfer*total,rmax+amax)
            if transfer<=1e-12:return None
            r=float(np.clip(share*transfer,max(0.,transfer-amax),min(rmax,transfer)));a=transfer-r
            d[donor]=-w[donor]*transfer/total
            d[rix]=w[rix]*r/float(w[rix].sum());d[aix]=w[aix]*a/float(w[aix].sum())
            budget[p]=transfer
        return d,budget
    def _valid(self,base,d,gs):return SalienceV9._valid(self,base,d,gs)
    def _sham_candidates(self,base,d,gs,fraction,share,scale,rng):
        return SalienceV9._sham_candidates(self,base,d,gs,fraction,share,scale,rng)
