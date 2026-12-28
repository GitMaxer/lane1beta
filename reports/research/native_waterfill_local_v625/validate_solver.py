"""Independent numerical SLSQP reference for synthetic bounded row problems."""
from pathlib import Path
import json,sys,numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from tools.probes.deep_research.native_waterfill_local_projector import maximum_margin

def run(seed=625,count=128):
    rng=np.random.default_rng(seed);successful=0;feasible_refs=0;max_gap=0.;max_violation=0.;worse=0;results=[]
    for i in range(count):
        n=int(rng.integers(1,9));target=float(rng.uniform(-1,1));rivals=(target+rng.uniform(-.15,1.8,n)).tolist()
        outside=float(max(rivals)-rng.uniform(0.,1.5)) if i%2 else None
        slope=float(rng.uniform(.05,4));gain=float(rng.uniform(.05,.6));tc=float(gain*rng.uniform(0,1))
        bc=(gain*rng.uniform(0,1,n)).tolist();margin=.1
        a,b,mu=maximum_margin(target,rivals,outside,slope,gain,tc,bc,margin)
        before=target-max(rivals+([] if outside is None else [outside]))
        # Native algorithm deliberately no-ops when target already meets margin.
        reference_target=min(margin,max(margin,before))
        def constraints(z):
            av=z[0];bv=z[1:n+1];m=z[-1]
            rr=[gain**2-float(np.dot(z[:-1],z[:-1]))]
            rr.extend(target+slope*av-(np.asarray(rivals)-slope*bv)-m)
            if outside is not None:rr.append(target+slope*av-outside-m)
            return np.asarray(rr)
        z=np.array([a,*b,min(mu,reference_target)])
        violation=max(0.,-float(constraints(z).min()),a-tc,max((v-c for v,c in zip(b,bc)), default=0.))
        max_violation=max(max_violation,violation)
        if violation>2e-8:raise AssertionError((i,violation))
        z0=np.array([0.]*(n+1)+[min(before,margin)])
        ref=minimize(lambda q:-q[-1],z0,method="SLSQP",
            bounds=[(0.,tc)]+[(0.,c) for c in bc]+[(min(before,margin),margin)],
            constraints=[{"type":"ineq","fun":constraints}],options={"maxiter":500,"ftol":1e-12})
        rv=float(ref.x[-1]);feasible=float(constraints(ref.x).min())>=-2e-7
        successful+=bool(ref.success);feasible_refs+=feasible
        if feasible:
            gap=rv-min(mu,margin);max_gap=max(max_gap,abs(gap))
            if gap>2e-6:worse+=1
        results.append(dict(case=i,reference_success=bool(ref.success),reference_feasible=bool(feasible),
                            model=float(min(mu,margin)),reference=rv,model_violation=violation))
    if worse:raise AssertionError(f"{worse} feasible reference objectives exceed model")
    return dict(seed=seed,cases=count,reference_successful=successful,reference_feasible=feasible_refs,
                max_absolute_objective_difference_on_feasible_reference=max_gap,
                max_model_constraint_violation=max_violation,details=results,
                synthetic_only=True,not_native_or_outward_rational_certificate=True)

if __name__=="__main__":print(json.dumps(run(),indent=2))
