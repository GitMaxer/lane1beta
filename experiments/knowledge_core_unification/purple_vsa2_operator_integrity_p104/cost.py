"""Steady repeated read and digest overhead, detached CPU only."""
import json
from time import perf_counter_ns
from statistics import median
from .repro import setup

def main():
    report={}
    for width in (256,512):
        w,m,p,maps,q,key,plan=setup(9767,width)
        def bench(fun,n=300):
            t=[]
            for _ in range(n):
                b=perf_counter_ns();fun();t.append((perf_counter_ns()-b)/1000)
            return median(t)
        report[str(width)]={"plan_bytes":plan.nbytes(),
                            "plan_digest_us":bench(plan.content_current),
                            "theta_digest_us":bench(p.content_current),
                            "compiled_read_us":bench(lambda:plan.recover(m,key)),
                            "full_read_us":bench(lambda:m.recover(key))}
    print(json.dumps(report,indent=2,sort_keys=True))
if __name__=="__main__":main()
