"""Post-event, read-only physical comparator and conductance audit."""
import numpy as np

def audit_actual(records,arms):
    """Post-event directional receipt, using actual consumed g and margins.
    Endpoint score is not a spike or language metric. Relative contrast
    uses same-role-pair physical endpoints, not a future training label.
    """
    out={k:dict(compared_slots=0,changed_conductance_slots=0,changed_cells=0,
        endpoint_toward=0,endpoint_away=0,endpoint_equal=0,actual_utility=0.,
        positive_utility_slots=0,negative_utility_slots=0,relative_toward=0,
        relative_away=0,relative_equal=0) for k in arms[1:]}
    if len(records)%(4*len(arms)):raise RuntimeError("actual quartet audit denominator")
    endpoints=[]
    for i in range(0,len(records),len(arms)):
        rr=records[i:i+len(arms)]
        if tuple(x["arm"] for x in rr)!=tuple(arms) or any(x["tick"]!=rr[0]["tick"] or x["source"]!=rr[0]["source"] for x in rr):
            raise RuntimeError("actual matched audit provenance")
        base=rr[0]["zones"];endpoints.append({x["arm"]:x["zones"] for x in rr})
        for row in rr[1:]:
            a=row["arm"];zmap=row["zones"];d=out[a]
            if set(zmap)!=set(base):raise RuntimeError("audit route mismatch")
            for z,x in base.items():
                y=zmap[z];q=x["q"];w=x["width"]
                if not np.array_equal(q,y["q"]) or not np.array_equal(w,y["width"]):raise RuntimeError("unmatched covector evidence")
                delta=(y["margin"]-x["margin"])/w;diff=y["g"]!=x["g"]
                mask=(abs(q)>max(1e-10,.05*float(np.max(abs(q),initial=0.))))&x["valid"]
                signed=np.sign(q)*delta;score=float(q@delta)
                d["compared_slots"]+=1;d["changed_conductance_slots"]+=int(diff.any());d["changed_cells"]+=int(diff.sum())
                d["endpoint_toward"]+=int(np.count_nonzero(mask&(signed>2e-6)))
                d["endpoint_away"]+=int(np.count_nonzero(mask&(signed<-2e-6)))
                d["endpoint_equal"]+=int(np.count_nonzero(mask&(abs(signed)<=2e-6)))
                d["actual_utility"]+=score
                d["positive_utility_slots"]+=int(score>1e-10);d["negative_utility_slots"]+=int(score<-1e-10)
    for i in range(0,len(endpoints),4):
        for j,k in ((i,i+1),(i+2,i+3)):
            x,y=endpoints[j],endpoints[k]
            for z in set(x["base"])&set(y["base"]):
                a,b=x["base"][z],y["base"][z];q=a["q"]-b["q"]
                before=a["margin"]/a["width"]-b["margin"]/b["width"]
                target=np.sign(q)
                supported=(abs(q)>max(1e-10,.05*float(np.max(abs(q),initial=0.))))&(target*before>2e-6)&a["valid"]&b["valid"]
                for arm in arms[1:]:
                    u,v=x[arm][z],y[arm][z];after=u["margin"]/a["width"]-v["margin"]/b["width"]
                    d=target*(after-before);o=out[arm]
                    o["relative_toward"]+=int(np.count_nonzero(supported&(d>2e-6)))
                    o["relative_away"]+=int(np.count_nonzero(supported&(d<-2e-6)))
                    o["relative_equal"]+=int(np.count_nonzero(supported&(abs(d)<=2e-6)))
    return out

