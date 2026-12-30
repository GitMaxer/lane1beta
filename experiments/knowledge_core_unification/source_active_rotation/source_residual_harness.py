"""Static/explicit-run Wave8 source residual observation harness.
Shares exact Blue donor training/curriculum and existing evaluation source
scope. Only post-A/negative/revoked evaluation captures pre/post-codec.
Default --verify-only, no native owner; --execute requires separate allocation.
"""
import argparse,contextlib,hashlib,importlib.util,inspect,json,sys,types
from pathlib import Path
from source_residual_observer import observe_source_residual,verify_source
SEED=3557
MODES=("scope_only","event_geometry")
BLUE_SHA="2749a9b46feef56ed5594e64bab7b5371656e20a0d2cff0ddbb4bb6c18bf19c7"
ORIG_SHA="478453ac1209492079ffe2844840d9273074d8bc7c5e99499c5b63ac9ea0e42d"
PANEL_SHA="a7dfe1b8558d39b412498293131c2aef47bc91a0b86576feb48982d59f112c2c"
RUN_SHA="c29243a383a0d321659bd472594038cf4a21733698f3dfcd8236444422e7f3ce"
DONOR_PINS={
"blue_event_rows/event_row_controller.py":"4938c8e6bab8076004ecae01875999c11e137f8366d2bdd727551737fdb4832c",
"blue_event_rows/event_row_scope.py":"e0f5554a141b822c9646c72a4a6b38c46b48b12e7da39523a6fca3a095b98603",
"blue_event_rows/event_row_source.py":"358fbc747021f81fb6006f28c3bfe1a215cc0267e8242c15d51b2e9957009321",
"blue_event_rows/event_row_support.py":"23bf2a8a80156cade3c04ba7521c93dfebd3b90a0122f66db5d20b1cd85bf19a",
"blue_event_rows/event_row_writer.py":"5a229348c6569dbb3380a7c872bdc142ac15ea2b26826c7d04c61bd849cfc912",
"blue_event_rows/geometry_assignment.py":"7ac29cc5b16092a0d9b8abbfff781e7aa0185c2d6e17a8f35e36f87b7c9164e1",
"context_transport/transport.py":"7bf48892de01525adb5304162f1186011d359a585536b42b12d3fa2d29c5908d",
"blue_event_context/event_source.py":"6fbb959c402cbebd9a7d0c3ce86ac6154b81a6cbcc3e800475898f53792096b9"}
PARITY_KEYS=("train-0-0-giver-north-0","heldout-0-0-giver-south-2")
TAGS=("post-A","negative","context-revoked")
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(p):return sha(Path(p).read_bytes())
def replace_once(s,find,repl):
    need(s.count(find)==1,"exact source insertion seam")
    return s.replace(find,repl)
def local_join(rows,events,scope,owner,base,tag):
    """Narrow local packet/frame join. Independent source authority and full
    owner/score/row trace audit remains separate."""
    if tag not in TAGS:
        need(not rows,"unexpected diagnostic activation outside evaluation tags");return
    need(len(rows)==1,"actual one captured first native transmission")
    a=rows[0];need(a["scope_id"]==scope and a["owner_anchor_claim"]==owner and a["episode_base_tick"]==base and a["source_current"]=="UNASSESSED" and not a["execution_permitted"],"exact episode claim")
    dc=[x for x in events if x["stage"]=="decoder_component"and x["pos"]==0]
    phys=[x for x in events if x["stage"]=="physical"and x["position"]==0]
    need(len(dc)==1 and phys and dc[0]["prefix"]==[],"actual original first-position receipt")
    need(dc[0]["q"]["sha256"]==a["q"]["sha256"] and dc[0]["presented"]["sha256"]==a["token_input"]["sha256"],"actual decoder query/input join")
    need(a["tick_before"]==a["tick_after"] and [x["tick"]for x in phys]==list(range(a["tick_after"]+1,dc[0]["tick"]+1))and all(x["before"]==x["tick"]-1 and x["input"]["sha256"]==a["token_input"]["sha256"] and x["prep"] is False for x in phys),"actual contiguous physical input join")
def load_donor(repo):
    P=repo/"experiments/knowledge_core_unification"
    path=P/"blue_event_rows/run.py";need(file_sha(path)==BLUE_SHA,"exact Blue runner")
    for rel,pin in DONOR_PINS.items():need(file_sha(P/rel)==pin,"exact current donor helper "+rel)
    name="_source_residual_blue_donor";need(name not in sys.modules,"one run per process")
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    need(file_sha(m.orig.__file__)==ORIG_SHA and all(file_sha(x.__file__)==h for x,h in(m.prior.PINS|m.orig.PINS).items()),"exact actual imported donor helper pins")
    need(tuple(m.MODES)==("scope_only","event_geometry","assignment_swap"),"current donor source modes")
    return m
def compile_staged_panel(donor):
    orig=donor.orig;source=inspect.getsource(orig.panel)
    need(sha(source.encode())==PANEL_SHA,"exact panel function")
    s=replace_once(source,'with mode_scope(core,Flat,mode,query,sham)as clone_sha,cap.observe_source(core,"stock")as events,observe(core,want,ids,1)as(ranks,receipts):',
       'with mode_scope(core,Flat,mode,query,sham)as clone_sha,cap.observe_source(core,"stock")as events,(_residual_observer(core,source_key=x["key"],scope_id=tag+":"+mode+":"+x["key"],episode_base_tick=before,owner_anchor=pin) if tag in _residual_tags else _residual_null(()))as residual,observe(core,want,ids,1)as(ranks,receipts):')
    s=replace_once(s,'   e=dict(stage="panel",tag=tag,mode=mode,key=x["key"]',
       '   _residual_join(residual,events,tag+":"+mode+":"+x["key"],pin,before,tag)\n   e=dict(source_residual=list(residual),stage="panel",tag=tag,mode=mode,key=x["key"]')
    ns=dict(vars(orig),_residual_observer=observe_source_residual,_residual_tags=TAGS,_residual_null=contextlib.nullcontext,_residual_join=local_join)
    exec(compile(s,"<exact Blue panel + residual observer>", "exec"),ns);cloned=ns["panel"]
    def panel(core,Flat,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,query,emit,guard,max_tokens=4):
        if tag in TAGS:
            need(mode in MODES and query is not None and type(query)is donor.ct.ContextTransport and query.mode=="off","exact unmodified native context transport only")
        result=cloned(core,Flat,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,query,emit,guard,max_tokens=max_tokens)
        if tag=="post-A":
            chosen=[x for x in rows if x["key"]in PARITY_KEYS];need(tuple(x["key"]for x in chosen)==PARITY_KEYS,"fixed observer parity cases")
            # Exact same freshly restored owner. Compare original evaluation
            # path without any new hook; no training or selection by outcome.
            ref=orig.panel(core,Flat,chosen,ids,nr,observe,GenerationCase,score_raw,"observer-off-parity",mode,query,emit,guard,max_tokens=max_tokens)
            fields=("actual","ranks","receipts","events","scoped","owner_after","sidecar_after")
            need(all(all(result[k][f]==ref[k][f]for f in fields)for k in PARITY_KEYS),"actual observed-vs-unobserved parity")
            emit(dict(stage="source_residual_off_parity",keys=list(PARITY_KEYS),exact=True,owner=nr.digest(core),release_permitted=False))
        return result
    return panel,s
def build(repo):
    verify_source()
    m=load_donor(repo);panel,source=compile_staged_panel(m)
    src=inspect.getsource(m.run);need(sha(src.encode())==RUN_SHA,"exact original donor run function")
    proxy=types.SimpleNamespace(**dict(vars(m.orig),panel=panel))
    ns=dict(vars(m),orig=proxy);exec(compile(src,"<exact Blue donor run unchanged>","exec"),ns)
    return ns["run"],m,dict(original_panel=PANEL_SHA,cloned_panel=sha(source.encode()),original_run=RUN_SHA,source_files=BLUE_SHA,seed=SEED,modes=MODES,verify_only_native_owner_created=False,observed_tags=TAGS,parity_keys=PARITY_KEYS)
def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--assets",type=Path);p.add_argument("--out",type=Path);p.add_argument("--mode",choices=MODES);p.add_argument("--execute",action="store_true");a=p.parse_args()
    a.repo=a.repo.resolve();run,m,manifest=build(a.repo);print(json.dumps(manifest,sort_keys=True),flush=True)
    if not a.execute:return
    need(a.assets is not None and a.out is not None and a.mode in MODES,"explicit approved native command")
    a.assets=a.assets.resolve();need(not a.out.exists(),"unique output");a.seed=SEED
    written=0
    with a.out.open("x")as f:
        def emit(r):
            nonlocal written
            l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(",",":"),ensure_ascii=True)+"\n";written+=len(l)
            need(written<=450*1024**2,"bounded capture");f.write(l);f.flush()
        try:run(a,emit)
        except m.sw.AdmissionAbstention as e:
            emit(dict(stage="terminal",status="NOT_ACCEPTED",reason=str(e),discarded_disposable_owner=True,release_permitted=False))
        except BaseException as e:
            emit(dict(stage="terminal",status="FAIL",error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=="__main__":main()
