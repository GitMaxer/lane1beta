"""Actual HKB controlled role-block refinement with strong full direct."""
from statistics import median
from time import perf_counter
import json
from dataclasses import replace
import numpy as np
from .test_role_refinement import world
from .role_refinement import refine_roles

def run():
    rows=[]
    for seed in (22031,22037,22051):
        for mode in ('easy','hard','misleading'):
            for n in (8,32,64):
                b,z=world(seed,n,mode);order=np.random.default_rng(seed+n*1009).permutation(n);z=tuple(replace(block,candidates=tuple(block.candidates[i]for i in order))for block in z);ns=b._owner.namespace;before=b.dumps();budget=3*(n+1)
                def trial(cap,policy):
                    start=perf_counter();r=refine_roles(b,namespace=ns,blocks=z,budget=cap,policy=policy);ms=(perf_counter()-start)*1000
                    return r,ms
                # Alternate order to avoid systematic warm-up advantage.
                if (seed+n)%4:
                    full,ft=trial(budget,'fixed');lazy,lt=trial(budget,'best_first')
                else:
                    lazy,lt=trial(budget,'best_first');full,ft=trial(budget,'fixed')
                fixed,st=trial(lazy.hkb_calls,'fixed');ordered,ot=trial(lazy.hkb_calls,'candidate_fixed');base,bt=trial(lazy.hkb_calls,'base_order')
                assert b.dumps()==before and full.recipe_sha==lazy.recipe_sha==fixed.recipe_sha
                assert full.separated_candidate is not None
                assert lazy.separated_candidate in (None,full.separated_candidate)
                assert all(r.separated_candidate in (None,full.separated_candidate)for r in (fixed,ordered,base))
                rows.append(dict(seed=seed,mode=mode,n=n,full_calls=full.hkb_calls,lazy_calls=lazy.hkb_calls,same_calls=fixed.hkb_calls,full_inspected=full.hkb_inspected,lazy_inspected=lazy.hkb_inspected,full_bytes=full.receipt_bytes,lazy_bytes=lazy.receipt_bytes,matrix_bytes=lazy.numeric_matrix_bytes,full_ms=ft,lazy_ms=lt,same_ms=st,lazy_correct=int(lazy.separated_candidate==full.separated_candidate),same_correct=int(fixed.separated_candidate==full.separated_candidate),ordered_correct=int(ordered.separated_candidate==full.separated_candidate),base_correct=int(base.separated_candidate==full.separated_candidate),ordered_ms=ot,base_ms=bt,lazy_unread=sum(len(r.unread)for r in lazy.rows),lazy_status=lazy.status))
    summary={}
    for mode in ('easy','hard','misleading'):
        r=[x for x in rows if x['mode']==mode]
        summary[mode]=dict(panels=len(r),**{k:sum(x[k]for x in r)for k in ('full_calls','lazy_calls','full_inspected','lazy_inspected','full_bytes','lazy_bytes','lazy_correct','same_correct','ordered_correct','base_correct','lazy_unread')},median_speed=median(x['full_ms']/x['lazy_ms']for x in r),median_budget_matched_speed=median(x['same_ms']/x['lazy_ms']for x in r))
    return dict(caveat='Actual HKB current source API over controlled typed independent role blocks. Synthetic observed geometry only; lazy separated with unread roles is conditional geometry, not complete source verification or native result. Fixed direct numeric work vectorized per role block; CPU includes exact source frame checks/recipe.',rows=rows,summary=summary)
if __name__=='__main__':print(json.dumps(run(),indent=2))
