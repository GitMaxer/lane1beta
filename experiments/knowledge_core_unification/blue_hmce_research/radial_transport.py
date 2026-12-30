"""R7 source-only CAL gate and exact radial/angular factor ablation."""
from tangent_allocation import Allocation,SL
from dyad_binding import *
SEEDS=(5651,5653,5657)
FAMILIES=('stable_local','context_local','role_hetero','path_hetero','random_view')
VARIANTS=('stock','full_shared','pathheavy_shared','qualified_full','qualified_pathheavy','adaptive_qualified','adaptive_schedule_sham','radial_shared','radial_sign_sham','angular_shared','angular_matched_sham','factor_matched_sham')

class FactorWorld(World):
    def __init__(self,seed,family):
        if family in ('role_hetero','path_hetero'):
            super().__init__(seed*10+(1 if family=='role_hetero'else 2),'context_local')
            if family=='role_hetero':self.path_maps=[self.path_maps[0]]*CONTEXTS
            else:self.role_maps=[self.role_maps[0]]*CONTEXTS
            self.family=family
        else:super().__init__(seed,family)

class Radial(Allocation):
    def gate(self):
        if 'path/global' not in self.model:return 'abstain'
        return 'pathheavy' if any(k.startswith('path/ctx')for k in self.model)else'full'
    def factors_tangent(self,s,base,charts):
        q=unit(np.asarray(base,float));z=charts['shared'].copy();z[:20]=0;T=z-float(q@z)*q;T=unit(T);r=np.zeros(64);a=np.zeros(64)
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(to_json([self.seed,'r7-factor-sham',self.semantic_key(s)]).encode()).digest()[:16],'little'));asham=np.zeros(64)
        for k,sl in SL.items():
            qi=q[sl];ti=T[sl];r[sl]=float(ti@qi)/max(float(qi@qi),1e-30)*qi;a[sl]=ti-r[sl];n=float(np.linalg.norm(a[sl]));u=rng.normal(size=len(qi));u-=float(u@qi)/max(float(qi@qi),1e-30)*qi
            if n>1e-12:asham[sl]=n*unit(u)
        require(abs(float(q@r))<1e-10 and abs(float(q@a))<1e-10 and abs(float(r@a))<1e-10 and np.max(np.abs(T-r-a))<1e-10,'exact orthogonal factorization')
        require(abs(float(np.linalg.norm(asham))-float(np.linalg.norm(a)))<1e-10,'angular sham norm')
        return T,r,a,asham
    def allocate(self,s,base,variant,charts):
        gate=self.gate();selected=variant;T,r,a,sa=self.factors_tangent(s,base,charts);nr=float(np.linalg.norm(r));na=float(np.linalg.norm(a));q=unit(np.asarray(base,float))
        if variant=='pathheavy_shared':selected='mix_shared75'
        elif variant in ('qualified_full','qualified_pathheavy','adaptive_qualified','adaptive_schedule_sham'):
            if gate=='abstain':selected='stock'
            elif variant=='qualified_full':selected='full_shared'
            elif variant=='qualified_pathheavy':selected='mix_shared75'
            elif variant=='adaptive_qualified':selected='mix_shared75'if gate=='pathheavy'else'full_shared'
            else:selected='factor_matched_sham'if gate=='full'else'mix_sham75'
        if selected in ('stock','full_shared','mix_shared75','mix_sham75'):
            out,t,ctl=super().allocate(s,base,selected,charts);ctl.update(variant=variant,selected=selected,gate=gate,radial_fraction=nr**2,angular_fraction=na**2)
            return out,t,ctl
        else:
            tt={'radial_shared':r,'radial_sign_sham':-r,'angular_shared':a,'angular_matched_sham':sa,'factor_matched_sham':-r+sa}[selected];qualified=np.linalg.norm(tt)>1e-10;t=unit(tt)if qualified else np.zeros(64);dose=ANGLE if qualified else 0.;out=(math.cos(dose)*q+math.sin(dose)*t).astype(np.float32)if qualified else base.copy();actual=unit(out);ang=math.acos(float(np.clip(actual@q,-1,1)))
            require(abs(float(q@t))<1e-10 and (not qualified or abs(float(np.linalg.norm(t))-1)<1e-10),'factor tangent')
            ctl=dict(variant=variant,qualified=bool(qualified),requested_angle=dose,actual_angle=ang,norm=float(np.linalg.norm(out)),dot_q_t=float(q@t),tangent_norm=float(np.linalg.norm(t)),role_preprojection_norm=None,path_preprojection_norm=None,path_requested_energy=None,realized_tangent_energy={k:float(np.sum(t[sl]**2))for k,sl in SL.items()},selected=selected,gate=gate,radial_fraction=nr**2,angular_fraction=na**2)
            return out,t.astype(np.float32),ctl
