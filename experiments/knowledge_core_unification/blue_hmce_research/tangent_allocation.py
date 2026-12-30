"""R6 per-block orthogonal physical chart transport at equal angle."""
from dyad_binding import *
SEEDS=(5623,5639,5641)
VARIANTS=('stock','full_shared','full_local','path_shared','path_local','path_canonical','role_shared','role_local','role_canonical','mix_shared25','mix_shared50','mix_shared75','mix_local50','mix_canonical50','path_sham','role_sham','mix_sham50','global_sham')
SL={'identity':slice(0,20),'role':slice(20,40),'context':slice(40,48),'path':slice(48,64)}

class Allocation(Binding):
    def canonical(self,s):
        i,j,c,a,p,h0,h1,e0,e1,ctx=self.factors(s)
        return chart(unit(h0+h1),unit(h0-h1),ctx,unit(e0[self.pp[0]]*self.ps[0]+e1[self.pp[1]]*self.ps[1]))
    def allocate(self,s,base,variant,charts):
        q=unit(np.asarray(base,float));rng=np.random.default_rng(int.from_bytes(hashlib.sha256(to_json([self.seed,'r6-channel-sham',self.semantic_key(s)]).encode()).digest()[:16],'little'))
        R=charts['shared'];P=charts['local'];C=charts['canonical'];sd={'shared':R,'local':P,'canonical':C}
        def tangent(x,sl):
            qi=q[sl];z=np.asarray(x,float);p=z-(float(z@qi)/max(float(qi@qi),1e-30))*qi;n=float(np.linalg.norm(p));t=np.zeros(64)
            if n>1e-10:t[sl]=p/n
            return t,n
        kind='stock';f=None;pn=rn=None;t=np.zeros(64);qualified=True
        if variant=='stock':out=base.copy();dose=0.
        elif variant.startswith('full') or variant=='global_sham':
            kind='global_sham'if variant=='global_sham'else variant[5:]
            if variant=='global_sham':z=rng.normal(size=64)
            else:z=sd[kind].copy();z[:20]=0
            z-=float(q@z)*q;n=float(np.linalg.norm(z));qualified=n>1e-10;t=z/n if qualified else t
        else:
            if variant.startswith('path_'):f=1.;kind=variant[5:]
            elif variant.startswith('role_'):f=0.;kind=variant[5:]
            else:kind=variant[4:-2];f=int(variant[-2:])/100
            if kind=='sham':r0=rng.normal(size=20);p0=rng.normal(size=16)
            else:r0=sd[kind][SL['role']];p0=sd[kind][SL['path']]
            rt,rn=tangent(r0,SL['role']);pt,pn=tangent(p0,SL['path']);qualified=(f==1 or rn>1e-10)and(f==0 or pn>1e-10)
            if qualified:t=math.sqrt(1-f)*rt+math.sqrt(f)*pt
        if variant!='stock':
            if qualified:
                require(abs(float(q@t))<1e-10 and abs(float(np.linalg.norm(t))-1)<1e-10,'unit orthogonal tangent');out=(math.cos(ANGLE)*q+math.sin(ANGLE)*t).astype(np.float32);dose=ANGLE
            else:out=base.copy();dose=0.
        actual=unit(out);ang=math.acos(float(np.clip(actual@q,-1,1)));energies={k:float(np.sum(t[sl]**2))for k,sl in SL.items()}
        return out,t.astype(np.float32),dict(variant=variant,qualified=bool(qualified),requested_angle=dose,actual_angle=ang,norm=float(np.linalg.norm(out)),dot_q_t=float(q@t),tangent_norm=float(np.linalg.norm(t)),role_preprojection_norm=rn,path_preprojection_norm=pn,path_requested_energy=f,realized_tangent_energy=energies)
    def charts(self,s,q):
        return {'shared':super().encode(s,q,'learned_global','typed64')[0].astype(float),'local':super().encode(s,q,'learned_local','typed64')[0].astype(float),'canonical':self.canonical(s)}
