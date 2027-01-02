"""64D arithmetic-only hybrid; physical provenance is supplied by caller, never inferred."""
from dataclasses import dataclass
import numpy as np
from causal_mixer import ClockScope,block_walsh4,role_codes
METHODS=('hybrid','matched_symmetric','permuted_norm','clock_only','cycle_only','separate','separate_sham','selector','robust_selector','soft_selector','orthogonal_split','orthogonal_split_sham','orthogonal_permuted')
@dataclass(frozen=True)
class Lane:
    source:str
    record:str
    kind:str
    role:int
    original_weight:float
    applied_weight:float
    def validate(self,source):
        if self.source!=source or not self.record or self.kind not in ('direct','fallback','absent') or type(self.role) is not int or not np.isfinite([self.original_weight,self.applied_weight]).all():raise ValueError('unqualified provenance')
        if self.kind=='direct':
            if not 0<=self.role<6 or self.record=='source':raise ValueError('direct role requires record')
        elif self.role!=-1 or (self.kind=='fallback' and self.record!='source') or (self.kind=='absent' and (self.record!='absent' or self.original_weight!=0 or self.applied_weight!=0)):raise ValueError('no role inferred from fallback/absence')

class Conserved:
    def __init__(self,scope,method='hybrid',seed=719):
        if method not in METHODS:raise ValueError('method')
        self.scope=scope;self.method=method;self.codes=role_codes(seed);self.seed=seed;self.count=0;self.closed=False
        self.acc=np.zeros((4,16));self.cycle=np.zeros((4,16));self.clock=np.zeros(16)
    def add(self,*,owner,source,revision,tick,frame,lanes):
        s=self.scope
        if self.closed or self.count>=s.max_ticks or (owner,source,revision)!=(s.owner,s.input_source,s.revision) or type(tick) is not int or tick!=s.start_tick+self.count+1:raise ValueError('foreign or stale frame')
        a=np.asarray(frame,dtype=float)
        if a.shape!=(s.zones,64) or not np.isfinite(a).all() or len(lanes)!=s.zones:raise ValueError('bad frame')
        if any(not isinstance(l,Lane) for l in lanes):raise ValueError('missing provenance')
        for l in lanes:l.validate(source)
        # Explicit absent status may only accompany zero contribution. Fallback remains neutral, never supplies role.
        if any(l.kind=='absent' and np.any(a[i]) for i,l in enumerate(lanes)):raise ValueError('nonzero absent lane')
        z=block_walsh4(a).reshape(s.zones,4,16);q=z.sum(0)
        r=np.array([l.role for l in lanes]);code=self.codes[r.clip(0)]*(r>=0)[:,None]
        # Centered clock lift gives discrete signed area of (physical time, amplitude),
        # combined with independent role-local clock in a separate branch.
        t=(2*self.count+1)/s.max_ticks-1
        self.acc[0]+=q[0];self.acc[1]=.72*self.acc[1]+q[1]
        signed=(z[:,3]*code).sum(0)
        self.acc[3]+=(1+.5*t)*signed
        # Equal signed-clock and symmetric control arithmetic. No additional event.
        self.clock+=(abs(t) if self.method in ('matched_symmetric','separate_sham','orthogonal_split_sham') else t)*q[2]
        if self.count>=s.max_ticks//2:
            now=q[2]
            if self.count==s.max_ticks//2:self.cycle[:]=now
            else:
                first,prev,lo,hi=self.cycle;d=now-prev
                self.acc[2]+=prev*now*(abs(d) if self.method in ('matched_symmetric','separate_sham','orthogonal_split_sham') else d)
                self.cycle[1]=now;self.cycle[2]=np.minimum(lo,now);self.cycle[3]=np.maximum(hi,now)
        self.count+=1
        if not (np.isfinite(self.acc).all() and np.isfinite(self.clock).all()):self.closed=True;raise ValueError('nonfinite')
    def finish(self):
        if self.closed or self.count!=self.scope.max_ticks:raise ValueError('incomplete or closed')
        self.closed=True
        first,last,lo,hi=self.cycle;d=first-last
        self.acc[2]+=last*first*(abs(d) if self.method in ('matched_symmetric','separate_sham','orthogonal_split_sham') else d)
        w=hi-lo;cyc=np.divide(self.acc[2],w*w,out=np.zeros(16),where=w>1e-12)
        # Preserve positive global amplitude homogeneity of each term. Cycle dominates
        # null-order examples; clock contributes when cyclic variation is zero.
        if self.method=='clock_only':self.acc[2]=self.clock
        elif self.method=='cycle_only':self.acc[2]=cyc
        elif self.method in ('orthogonal_split','orthogonal_split_sham','orthogonal_permuted'):
            self.acc[0]+=.5*self.acc[1];self.acc[1]=self.clock;self.acc[2]=cyc
        elif self.method in ('separate','separate_sham'):
            self.acc[1]+=.5*self.clock;self.acc[2]=cyc
        elif self.method in ('selector','robust_selector','soft_selector'):
            ratio=float(np.linalg.norm(cyc))/max(float(np.linalg.norm(w)),1e-300)
            if self.method=='soft_selector':
                alpha=float(np.clip((ratio-.01)/.04,0.,1.));self.acc[2]=alpha*cyc+(1-alpha)*self.clock
            else:self.acc[2]=cyc if ratio>(1e-8 if self.method=='selector' else .03) else self.clock
        else:self.acc[2]=cyc+.5*self.clock
        out=self.acc.ravel().copy()/(self.scope.max_ticks*self.scope.zones)
        if self.method in ('permuted_norm','orthogonal_permuted'):
            # Fixed within-window sign/coordinate permutation, exactly norm matched.
            # This is an equivariant control, not a destruction of information.
            p=np.random.default_rng(self.seed+819).permutation(64);out=out[p]
        if not np.isfinite(out).all():raise ValueError('nonfinite output')
        return out
    def storage(self):return self.acc.nbytes+self.cycle.nbytes+self.clock.nbytes

def encode(x,r,method='hybrid',seed=719):
    T,Z,_=x.shape;s=ClockScope('fixture','synthetic',0,0,T,Z);m=Conserved(s,method,seed)
    for t in range(T):
        lanes=[Lane(s.input_source,'fixture' if k>=0 else 'source','direct' if k>=0 else 'fallback',int(k),1.,1.) for k in r[t]]
        m.add(owner=s.owner,source=s.input_source,revision=0,tick=t+1,frame=x[t],lanes=lanes)
    return m.finish()

def work(T,Z,method):
    # Count vector arithmetic from implemented data path, including output scaling.
    # Scalar coefficient work, comparisons and non-kernel Python overhead separate.
    E=T-T//2;blend=method not in ('selector','robust_selector','cycle_only','clock_only')
    products=64*T*Z+32*T*Z+48*T+32*E+16+(16 if blend else 0)+(16 if method=='soft_selector' else 0)
    addsub=128*T*Z+80*T*(Z-1)+64*T+32*E+16+(16 if blend else 0)
    selector=method in ('selector','robust_selector','soft_selector')
    return dict(products=products,addsub=addsub,divisions=80,extrema_comparisons=32*max(0,E-1),
        scalar_tick_products=2*T,scalar_tick_addsub=3*T,scalar_tick_divisions=T,
        persistent_numeric_bytes=1152,shared_role_bytes=768,output_width=64,
        extra_abs=E*16+T if method in ('matched_symmetric','separate_sham','orthogonal_split_sham') else 0,
        extra_permute=64 if method in ('permuted_norm','orthogonal_permuted') else 0,
        selector_final_extra_products=32 if selector else 0,selector_final_extra_additions=30 if selector else 0,
        selector_sqrt=2 if selector else 0,selector_ratio_division=1 if selector else 0,
        soft_scalar_addsub=2 if method=='soft_selector' else 0,soft_scalar_division=1 if method=='soft_selector' else 0,
        provenance_bytes_not_included=True)
