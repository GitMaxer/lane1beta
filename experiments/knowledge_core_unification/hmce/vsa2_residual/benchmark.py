"""Source-disjoint synthetic qualification; no native, factual, or general language claim."""
import json
import numpy as np
from .residual_operator import Pair, Theta, Memory, learn_theta

SEEDS=(814051,814069)
RANK=8


def orthogonal(rng,n):
    q,r=np.linalg.qr(rng.normal(size=(n,n)))
    q*=np.where(np.diag(r)<0,-1.,1.)
    # proper rotation; composition of independently drawn rotations is noncommutative
    if np.linalg.det(q)<0:q[:,-1]*=-1
    return q


def sample(rng,u):
    a=rng.normal(size=u.shape[1]);a/=np.linalg.norm(a)
    orth=rng.normal(size=u.shape[0]);orth-=u@(u.T@orth);orth/=np.linalg.norm(orth)
    return u@a+orth


def act(x,u,m):
    return x+(x@u@(m-np.eye(len(m))))@u.T


def pairs(rng,u,m,context,role,prefix,n,*,noise=0.):
    out=[]
    for i in range(n):
        x=sample(rng,u);y=act(x,u,m)
        if noise:y=y+rng.normal(size=len(x))*noise/np.sqrt(len(x))
        out.append(Pair(context,role,f'{prefix}-g{i}',f'{prefix}-s{i}',0,x,y))
    return out


def dense(rows):
    x=np.stack([p.x for p in rows]);d=np.stack([p.y-p.x for p in rows])
    return x,np.linalg.solve(x@x.T+1e-8*np.eye(len(x)),d)


def direct(theta,rows):
    a=np.stack([p.x@theta.basis for p in rows])
    b=np.stack([(p.y-p.x)@theta.basis for p in rows])
    return np.linalg.solve(a.T@a+1e-8*np.eye(theta.rank),a.T@b)


def evaluate(seed,width):
    rng=np.random.default_rng(seed+width);u=np.linalg.qr(rng.normal(size=(width,RANK)))[0]
    keys=[(c,r) for c in ('c0','c1') for r in ('A','B')]
    truth={k:orthogonal(rng,RANK) for k in keys}
    calibration={k:pairs(rng,u,m,*k,'basis-'+''.join(k),16) for k,m in truth.items()}
    theta=learn_theta(width,RANK,sum(calibration.values(),[]))
    fresh=Memory(theta);theta_pin=theta.pin
    trained={k:pairs(rng,u,m,*k,'fit-'+''.join(k),32) for k,m in truth.items()}
    validation={k:pairs(rng,u,m,*k,'val-'+''.join(k),24) for k,m in truth.items()}
    certs={}
    for k in keys:
        for p in trained[k]:assert fresh.acquire(p) is not None
        cert=fresh.certify(*k,validation[k]);assert cert and cert.passed
        certs[k]=cert
    direct_maps={k:direct(theta,p) for k,p in trained.items()}
    dense_maps={k:dense(p) for k,p in trained.items()}
    dense_more={k:dense(p+calibration[k]) for k,p in trained.items()}
    def dd(x,key,maps):
        a,b=maps[key]; return x+x@a.T@b
    def rank_direct(x,key):
        return x+x@theta.basis@direct_maps[key]@theta.basis.T
    result={'tested':0,'correct':0,'refused':0,'wrong':0,'dense_correct':0,
            'dense_aug_correct':0,'direct_correct':0,'reverse_correct':0,'identity_correct':0,
            'mean_error':0.,'dense_error':0.,'dense_aug_error':0.,'direct_error':0.,
            'reverse_error':0.,'identity_error':0.,'direct_max_difference':0.}
    def err(a,b,x):
        return float(np.sum((a-b)**2)/max(np.sum((b-x)**2),1e-12))
    for c in ('c0','c1'):
        for i in range(48):
            x=sample(rng,u)
            y=act(act(x,u,truth[c,'A']),u,truth[c,'B'])
            trace=fresh.compose(x,c,['A','B'])
            result['tested']+=1
            base=rank_direct(rank_direct(x,(c,'A')),(c,'B'))
            de=dd(dd(x,(c,'A'),dense_maps),(c,'B'),dense_maps)
            dm=dd(dd(x,(c,'A'),dense_more),(c,'B'),dense_more)
            rev=act(act(x,u,truth[c,'B']),u,truth[c,'A'])
            for n,z in [('dense',de),('dense_aug',dm),('direct',base),('reverse',rev),('identity',x)]:
                e=err(z,y,x);result[n+'_error']+=e;result[n+'_correct']+=int(e<1e-6)
            if trace[-1].vector is None:
                result['refused']+=1
            else:
                z=trace[-1].vector;e=err(z,y,x);result['mean_error']+=e
                result['correct']+=int(e<1e-6);result['wrong']+=int(e>=1e-6)
                result['direct_max_difference']=max(result['direct_max_difference'],float(np.max(abs(z-base))))
                assert trace[-1].cue_origin=='inferred' and not trace[-1].execution_permitted and trace[-1].witnessed is None
    for n in ('dense_error','dense_aug_error','direct_error','reverse_error','identity_error'):
        result[n]/=result['tested']
    result['mean_error']/=max(result['correct']+result['wrong'],1)
    # Equal-rank random-basis sham and shuffled targets. Validation unchanged.
    random_u=np.linalg.qr(rng.normal(size=(width,RANK)))[0]
    sham=Memory(Theta(width,random_u,theta.groups,theta.sources,theta.cue_pins))
    shuffled=Memory(theta)
    for k in keys:
        for i,p in enumerate(trained[k]):
            assert sham.acquire(p) is not None
            y=trained[k][(i+1)%len(trained[k])].y
            assert shuffled.acquire(Pair(p.context,p.role,p.group,p.source,p.revision,p.x,y)) is not None
    result['sham_admitted']=sum(bool((z:=sham.certify(*k,validation[k])) and z.passed) for k in keys)
    result['shuffle_admitted']=sum(bool((z:=shuffled.certify(*k,validation[k])) and z.passed) for k in keys)
    # Completely unsupported residual subspace with independently observed new data.
    foreign_u=np.linalg.qr((np.eye(width)-u@u.T)@rng.normal(size=(width,RANK)))[0]
    foreign=Memory(theta);m=orthogonal(rng,RANK)
    for p in pairs(rng,foreign_u,m,'c2','C','foreign-fit',32):foreign.acquire(p)
    z=foreign.certify('c2','C',pairs(rng,foreign_u,m,'c2','C','foreign-val',24))
    result['foreign_admitted']=bool(z and z.passed)
    # Same-source revised relation, old certificates removed, unrelated one exact.
    q=sample(rng,u);other0=fresh.read(q,'c1','B');assert other0.vector is not None
    key=('c0','A');new=orthogonal(rng,RANK)
    old=fresh.active(*key)
    for p in old:assert fresh.revoke(p.pin)
    assert fresh.read(q,*key).status=='unqualified'
    for p in old:
        assert fresh.acquire(p) is None
        assert fresh.acquire(Pair(p.context,p.role,p.group,p.source,p.revision+1,p.x,act(p.x,u,new))) is not None
    assert fresh.certify(*key,pairs(rng,u,new,*key,'revision-val',24)).passed
    newr=fresh.read(q,*key);other1=fresh.read(q,'c1','B')
    assert newr.vector is not None and np.array_equal(other0.vector,other1.vector)
    assert other0.memory_pin==other1.memory_pin and fresh.theta.pin==theta_pin
    result['revision_error']=err(newr.vector,act(q,u,new),q)
    result['revision_old_error']=err(newr.vector,act(q,u,truth[key]),q)
    result['revision_support']=len(fresh.active(*key))
    result['unknown_refused']=fresh.read(q,'outside','A').vector is None
    result['large_refused']=fresh.read(q*100,'c0','A').vector is None
    result['accounting']=fresh.accounting()
    result['seed']=seed;result['width']=width;result['rank']=RANK
    return result


def stress(seed,width):
    rng=np.random.default_rng(seed+width+192);u=np.linalg.qr(rng.normal(size=(width,RANK)))[0]
    # Basis calibration sees only independent rotations. New M must learn
    # nonorthogonal shears/stretch, beyond that calibration operator family.
    cal=pairs(rng,u,orthogonal(rng,RANK),'basis','rotate','cal',48,noise=.001)
    theta=learn_theta(width,RANK,cal)
    mem=Memory(theta);mats={}
    for role in ('A','B'):
        a=rng.normal(size=(RANK,RANK));a*=.5/np.linalg.norm(a,2)
        mats[role]=np.eye(RANK)+a
        for p in pairs(rng,u,mats[role],'stress',role,'fit-'+role,40,noise=.01):
            assert mem.acquire(p) is not None
        cert=mem.certify('stress',role,pairs(rng,u,mats[role],'stress',role,'val-'+role,24,noise=.01))
        assert cert and cert.passed
    got=wrong=refused=0;total_error=0.;reverse=0.
    for i in range(48):
        x=sample(rng,u);y=act(act(x,u,mats['A']),u,mats['B'])
        z=mem.compose(x,'stress',['A','B'])[-1].vector
        rev=act(act(x,u,mats['B']),u,mats['A'])
        den=max(np.sum((y-x)**2),1e-12);reverse+=float(np.sum((rev-y)**2)/den)
        if z is None:refused+=1;continue
        e=float(np.sum((z-y)**2)/den);total_error+=e
        if e<1e-3:got+=1
        else:wrong+=1
    # The same calibrated span cannot fit a varying nonlinear cross term.
    nonlinear=Memory(theta)
    def nonlinear_rows(prefix,n):
        out=[]
        for i in range(n):
            x=sample(rng,u);a=x@u
            y=x+1.5*np.sign(a[0])*np.sign(a[1])*u[:,2]
            out.append(Pair('stress','N',f'{prefix}-g{i}',f'{prefix}-s{i}',0,x,y))
        return out
    for p in nonlinear_rows('nonlin-fit',40):nonlinear.acquire(p)
    z=nonlinear.certify('stress','N',nonlinear_rows('nonlin-val',24))
    # All positive transfers are predictions, never evidence.
    return {'seed':seed,'width':width,'correct':got,'wrong':wrong,'refused':refused,
            'mean_relative':total_error/max(got+wrong,1),'reverse_relative':reverse/48,
            'nonlinear_admitted':bool(z and z.passed)}


if __name__=='__main__':
    print(json.dumps({'scope':'controlled low-rank real residuals, not actual language/knowledge acquisition',
                      'rows':[evaluate(s,w) for s in SEEDS for w in (256,512)],
                      'noise_stress':[stress(s,w) for s in SEEDS for w in (256,512)]},indent=2,allow_nan=False))
