"""Independent exact-source R14 rerun in-memory; no native, no disk writes.
Replays full historical synthetic 8 worlds, compares published source packets
and compact report, repeats observed six initial retraction refusals."""
from pathlib import Path
import collections,json,hashlib,gzip,resource,itertools,time
import numpy as np
import conditional_transition_authority as R
from source_protocol_common import canonical,sha
from temporal_bridge_benchmark import observed_transition
from transition_bridge import digest

class Sink:
    def __init__(self):self.sha=hashlib.sha256();self.size=0
    def write(self,b):self.sha.update(b);self.size+=len(b);return len(b)
    def flush(self):pass

def run(root):
    official=json.loads((root/"R14_AUDIT.json").read_text())
    old={(r["seed"],r["world"]):r for r in official["results"]}
    stats=collections.Counter();paths=collections.defaultdict(list);dose=collections.defaultdict(float)
    rawhash=hashlib.sha256();sink=Sink();gz=gzip.GzipFile(filename="",mode="wb",fileobj=sink,mtime=0)
    initial=[];repair=[];errmax=0.;start=time.monotonic()
    for seed,world in itertools.product(R.SEEDS,R.WORLDS):
        key=(seed,world);rows=R.generate(seed,world)
        assert (canonical(rows)+"\n").encode()==(root/"r14_authority_initial"/f"{seed}_{world}_sources.json").read_bytes()
        fit=[r for r in rows if r["split"]=="fit"];cal=[r for r in rows if r["split"]=="cal"];held=[r for r in rows if r["split"]=="held"]
        byid={r["id"]:r for r in rows};assert len(byid)==len(rows)
        for r in rows:
            assert r["id"]==sha((r["first"]+"; "+r["second"]).encode())[:32]
            assert np.array_equal(R.source_view(r["first"])[0],r["x"]) and np.array_equal(observed_transition(r["first"].encode(),r["second"].encode()),r["y"])
        for a,b in itertools.combinations((fit,cal,held),2):
            assert not ({r["group"]for r in a}&{r["group"]for r in b})
            assert not ({tuple(r["pattern"])for r in a}&{tuple(r["pattern"])for r in b})
            assert not ({r["template"]for r in a}&{r["template"]for r in b})
        capture={}
        def emit(r):
            nonlocal errmax
            b=(canonical(r)+"\n").encode();rawhash.update(b);gz.write(b)
            kind=r["kind"];stats[kind]+=1
            if kind=="write":
                assert byid[r["source"]]["split"]=="fit"
                errmax=max(errmax,abs(r["dose"]-.02));dose[key+(r["mode"],)]+=r["dose"]
            if kind=="structure":
                assert abs(r["prune"]+r["radial"]-r["matched_path"])<2e-12
                paths[key+(r["epoch"],)].append(r["matched_path"]);dose[key+(r["mode"],)]+=r["prune"]+r["radial"]
            if kind=="frozen_gate":assert "gate" not in capture;capture["gate"]=r
            if kind=="held_after_gate":assert "gate" in capture and "held" not in capture;capture["held"]=r
        try:initial.append(R.run(seed,world,rows,emit))
        except RuntimeError as err:
            emit(dict(kind="abstain",seed=seed,world=world,reason=str(err)))
            initial.append(dict(seed=seed,world=world,abstain=str(err)))
        g=capture["gate"];h=capture["held"];ref=old[key]
        assert (g["gate"]["factor"]if g["gate"]else None)==ref["gate"]
        assert g["calibration"]==ref["calibration"]
        assert R.summarize(h["normal"])==ref["normal"] and R.summarize(h["missing_context"])==ref["missing_context"]
        # Independent positive-probability replay from exact newly frozen bank;
        # use dense distribution of 256 states instead of sparse zero keys.
        z=g["models"]["learned"];m=R.Model("learned",seed+100,fit);m.support=np.asarray(z["support"]);m.v=np.asarray(z["weights"])
        before=m.matrix().copy();assert np.array_equal(before,z["matrix"])
        m.v[0].fill(0.);after=m.matrix()
        assert np.array_equal(before[1],after[1]) and not np.count_nonzero(after[0])
        group=collections.defaultdict(list)
        for r in cal:
            if R.branch_from_observation(r)!=1:continue
            x,f=R.source_view(r["first"]);b=R.from_factor(f,g["gate"]);group[r["group"]].append(b==1 and bool(np.all(m.hypotheses(x)[1]*np.array(r["y"])>1e-8)))
        qualified=g["gate"] is not None and len(group)>=2 and all(np.mean(v)>=.9 for v in group.values())
        retained=zeros=0
        for r,oldrow in zip(held,h["normal"]["learned"]):
            x,f=R.source_view(r["first"]);b=R.from_factor(f,g["gate"])
            if not (qualified and b==1 and oldrow["authorized"]):continue
            hh=R.hypotheses(m,x,(0.,1.));oh={int(k):v for k,v in oldrow["hypotheses"].items()}
            eps=g["epsilon"]["learned"];p=np.full(256,eps/256.);op=p.copy()
            for k,v in hh.items():p[k]+=(1-eps)*v
            for k,v in oh.items():op[k]+=(1-eps)*v
            assert np.array_equal(p,op) and p[oldrow["top"]]==oldrow["confidence"] and np.argmax(p)==oldrow["top"]
            zeros+=hh!=oh;retained+=1
        assert retained==ref["retraction"]["retained"] and zeros==ref["retraction"]["irrelevant_zero_mass_key_changes"]
        assert digest(after[1])==ref["retraction"]["unaffected_matrix_after"]
        assert len(held)-retained==ref["retraction"]["withdrawn_or_unresolved"]
        repair.append(dict(seed=seed,world=world,retained=retained,refused=len(held)-retained,zero_keys=zeros,
           learned=ref["normal"]["learned"],wrong=ref["normal"]["wrong_type"],missing=ref["missing_context"]["learned"]))
        print(json.dumps(dict(seed=seed,world=world,retained=retained,refused=len(held)-retained,exact_compact=True,elapsed_s=time.monotonic()-start)),flush=True)
    gz.close()
    assert initial==json.loads((root/"r14_authority_initial"/"summary.json").read_text())
    assert len(paths)==64 and all(len(v)==5 and max(v)==min(v)for v in paths.values())
    assert dict(stats)==official["stats"]
    result=dict(source_file_sha=hashlib.sha256((root/"conditional_transition_authority.py").read_bytes()).hexdigest(),
      exact_source_files=8,exact_initial_summary=True,exact_compact_audit=True,raw_sha256=rawhash.hexdigest(),gzip_sha256=sink.sha.hexdigest(),gzip_bytes=sink.size,
      stats=dict(stats),max_update_dose_abs_error=errmax,max_total_path_difference=max(max(dose[k+(m,)]for m in R.MODES)-min(dose[k+(m,)]for m in R.MODES)for k in [(s,w)for s,w in itertools.product(R.SEEDS,R.WORLDS)]),
      repair=repair,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_s=time.monotonic()-start)
    print(json.dumps(result,sort_keys=True),flush=True)
if __name__=="__main__":
 run(Path(__file__).resolve().parents[1]/"blue_hmce_research")
