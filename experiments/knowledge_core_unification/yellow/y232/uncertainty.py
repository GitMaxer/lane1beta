"""First-order correlated parameter uncertainty of actual mutable residual relations."""
from dataclasses import dataclass,field
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Memory,freeze,vector,name,canonical,hashparts


def jacobians(a,K,relations,roles):
    """Column state and row-major sensitivity to each *shared* matrix."""
    a=np.asarray(a,dtype=float);r=len(a);J={k:np.zeros((r,r*r)) for k in set(roles)}
    for role in roles:
        T=np.eye(r)+K@relations[role].T
        B=np.kron(a.reshape(1,-1),K)
        for k in J:J[k]=T@J[k]
        J[role]+=B;a=T@a
    return a,J


def propagate(a,K,relations,roles,covs):
    a=np.asarray(a,dtype=float);r=len(a);J={k:np.zeros((r,r*r)) for k in set(roles)};ind=np.zeros((r,r))
    for role in roles:
        T=np.eye(r)+K@relations[role].T;B=np.kron(a.reshape(1,-1),K)
        for k in J:J[k]=T@J[k]
        J[role]+=B;P,S=covs[role]
        ind=T@ind@T.T+float(a@P@a)*(K@S@K.T)
        a=T@a
    shared=np.zeros((r,r))
    # Contract the Kronecker factors rather than allocating r^2 × r^2.
    for k,j in J.items():
        P,S=covs[k];je=j.reshape(r,r,r)
        shared+=np.einsum('aij,ik,jl,bkl->ab',je,P,S,je,optimize=True)
    return a,shared,ind


def fit_cov(memory,context,role):
    key=(name(context),name(role));cert=memory._cert.get(key);pin=memory.memory_pin(*key)
    if cert is None or cert.memory_pin!=pin or cert.theta_pin!=memory._theta_pin or not cert.passed:return None
    u=memory.theta.basis;rows=memory.active(*key);a=np.stack([p.x@u for p in rows]);b=np.stack([(p.y-p.x)@u for p in rows]);r=len(cert.matrix)
    if len(rows)<=r:return None
    e=b-a@cert.matrix;G=a.T@a;P=cert.inv_gram@G@cert.inv_gram;S=e.T@e/(len(rows)-r)
    return cert,freeze((P+P.T)/2),freeze((S+S.T)/2)


@dataclass(frozen=True,eq=False)
class Receipt:
    status:str
    prediction:np.ndarray|None
    shared_var:float|None
    independent_var:float|None
    calibrated_var:float|None
    shared_score:float|None
    independent_score:float|None
    calibrated_score:float|None
    execution_permitted:bool=False

@dataclass(frozen=True,eq=False)
class UncertaintyPlan:
    owner:Memory
    context:str
    roles:tuple
    pins:tuple
    certs:tuple
    covs:tuple
    scales:tuple
    calibration_pins:tuple
    K:np.ndarray
    Ki:np.ndarray
    theta_pin:str
    _seal:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        parts=['yellow.uncertainty.v1',self.context,self.roles,self.pins,
               self.scales,self.calibration_pins,self.theta_pin]
        for a in (self.K,self.Ki,*[a for pair in self.covs for a in pair]):
            parts.extend((a.shape,a.dtype.str,a))
        return hashparts(*parts)

    @classmethod
    def compile(cls,memory,context,roles,calibration):
        if type(memory) is not Memory or type(roles) is not tuple or not 1<=len(roles)<=64:raise ValueError('bounded path')
        context=name(context);roles=tuple(map(name,roles));unique=tuple(dict.fromkeys(roles));u=memory.theta.basis;K=u.T@u;Ki=np.linalg.inv(K)
        pins=[];certs=[];covs=[];scales=[];calpins=[];seen=set()
        for role in unique:
            fit=fit_cov(memory,context,role)
            if fit is None:return None
            c,P,S=fit;val=tuple(canonical(p,memory.theta.width) for p in calibration[role])
            if not 16<=len(val)<=4096 or any((p.context,p.role)!=(context,role) for p in val):raise ValueError('independent calibration required')
            grp={p.group for p in val};src={p.source for p in val};cue={p.cue_pin for p in val}
            if any(len(x)!=len(val) for x in (grp,src,cue)) or grp&(set(memory.theta.groups)|memory._fit_groups|memory._valid_groups) or src&(set(memory.theta.sources)|memory._fit_sources|memory._valid_sources) or cue&(set(memory.theta.cue_pins)|memory._fit_cues|memory._valid_cues) or seen&(grp|src|cue):raise ValueError('calibration overlaps prior evidence')
            seen.update(grp|src|cue);calpins.append(hashparts('uncertainty-cal.v1',tuple(sorted(p.pin for p in val))))
            ratios=[];obs=float(np.trace(Ki@S))
            for p in val:
                a=p.x@u;pred=p.x+(a@c.matrix)@u.T;err=(p.y-pred)@u
                var=float(a@P@a)*float(np.trace(Ki@K@S@K.T))
                ratios.append(float(err@Ki@err)/max(var+obs,1e-15))
            scales.append(max(1.,float(np.quantile(ratios,.9))));pins.append(c.memory_pin);certs.append(c);covs.append((P,S))
        p=cls(memory,context,roles,tuple(pins),tuple(certs),tuple(covs),tuple(scales),tuple(calpins),freeze(K),freeze(Ki),memory._theta_pin)
        object.__setattr__(p,'_seal',p.fingerprint())
        return p if p.current() else None

    def current(self):
        try:
            if not self._seal or self._seal!=self.fingerprint():return False
        except (TypeError,ValueError,AttributeError,OverflowError):return False
        m=self.owner
        return m._theta_pin==self.theta_pin and all(m.memory_pin(self.context,k)==p and m._cert.get((self.context,k)) is c for k,p,c in zip(dict.fromkeys(self.roles),self.pins,self.certs,strict=True))

    def evaluate(self,x):
        def denied(status):return Receipt(status,None,None,None,None,None,None,None)
        if not self.current():return denied('stale')
        m=self.owner;q=vector(x,m.theta.width);stock=m.compose(q,self.context,self.roles)
        if not self.current():return denied('stale')
        if stock[-1].vector is None:return denied(stock[-1].status)
        pred=stock[-1].vector;a0=q@m.theta.basis;keys=tuple(dict.fromkeys(self.roles));relations={k:c.matrix for k,c in zip(keys,self.certs,strict=True)};covs=dict(zip(keys,self.covs,strict=True))
        a,S,I=propagate(a0,self.K,relations,self.roles,covs)
        scaled={k:(P,S*scale) for k,(P,S),scale in zip(keys,self.covs,self.scales,strict=True)}
        _,C,_=propagate(a0,self.K,relations,self.roles,scaled)
        var=[max(0.,float(np.trace(self.Ki@v))) for v in (S,I,C)];den=max(float(np.sum((pred-q)**2)),1e-12)
        if not self.current() or not np.all(np.isfinite(var)):return denied('stale' if not self.current() else 'outside_numeric')
        return Receipt('inferred',pred,*var,*(v/den for v in var))
