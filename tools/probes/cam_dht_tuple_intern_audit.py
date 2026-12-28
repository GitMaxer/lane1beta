"""Independent native code identity accounting and behavior parity."""
import argparse,json
from pathlib import Path
def audit(data):
    def stats(x):
        a,b=x["before"],x["after"];assert a["references"]==b["references"] and a["unique_values"]==b["unique_values"]==b["unique_tuple_owners"]
        assert a["unique_tuple_owners"]>=b["unique_tuple_owners"] and a["tuple_shallow_bytes"]>=b["tuple_shallow_bytes"]
        return dict(before=a,after=b,logical_sha256=x["logical_sha256"])
    f=data["fixtures"];assert len({x["source_sha256"] for x in f})==1;samples=[]
    for r in f:
        assert r["initial_restored"] and r["canonical"]==r["interned"]
        assert len(r["canonical"]["physical"])==48 and len(r["canonical"]["graph"])==r["load"]
        assert r["subsequent"]["native"]==r["subsequent"]["interned"]
        samples.append(dict(seed=r["seed"],load=r["load"],training_ticks=r["actual_training_ticks"],subsequent_ticks=r["subsequent"]["native"]["physical_ticks"],
                            matched_physical=48,matched_graph=r["load"],storage=stats(r["storage"]),after_new=r["subsequent"]["after_measure"]))
    for s in data["standalone"]:assert s["exact"] and s["actual_native_stores"]==s["load"] and stats(s["storage"])
    return dict(status="AUDITED_NATIVE_EXACT_DHT_TUPLE_INTERN",source_sha256=f[0]["source_sha256"],samples=samples,standalone=data["standalone"],G3_tested=False,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--input",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=audit(json.loads(a.input.read_text()))
    with a.out.open("x") as f:json.dump(res,f,indent=2,allow_nan=False)
    print(json.dumps(res,indent=2))
if __name__=="__main__":main()
