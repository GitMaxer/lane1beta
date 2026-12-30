"""Full-vocabulary actual donor/V18 native SLL fixture, no Flat owner."""
import gc,json,resource,time,gzip
from pathlib import Path
from test_native_factorial_v17a import T,DONOR,REPO,ASSETS
from test_acquisition_v12 import _FakeMoE,_out
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from native_phase_adapter_v17a import *

def loop():
    z=SpikingLanguageLoop(_FakeMoE(),seed=13,learning_rate=.2);z.ensure_tokens(list(range(50257)));require(z.w_projector.shape==(516,50257),'actual full-vocab fixture shape');o=_out();o.language_onset=True
    for f in o.zone_event_frames:f.active_zone_ids=(0,)
    return z,o

def run():
    start=time.monotonic();T.setUpClass();t=T();ref=None;out={};initial=[]
    for arm in ('stock','phase_capped','sham_capped'):
        l,o=loop();init=h(l.w_projector);initial.append(init)
        if arm=='stock':budget=None;guard=None
        else:
            X=torch.eye(516,dtype=torch.float32)[:1].clone();Q=X.double().T.contiguous();s=(X@l.w_projector).double();targets=s.argmax(1);floor=.5*(s[0,targets[0]]-s);guard=(Q,X,targets,floor);budget=BudgetBridge(ref)
        _,r,slot=t.observed(l,o,arm,budget,guard);out[arm]=dict(init_W=init,actual=r,ledger=None if budget is None else budget.summary())
        if arm=='stock':ref=[Reference(slot,float(r['actual_applied']),True,r['receipt_sha'])]
        else:require(r['rounded_certificate']['expected_after']==r['W_after']and r['v18_match']['certificate']['error_sha']==r['actual_writer_error']['raw_sha'],'actual full-vocab consumed writer certificate')
        del l,o;gc.collect()
    require(len(set(initial))==1,'same pristine full-column fixture W')
    a,b=out['phase_capped']['actual'],out['sham_capped']['actual'];require(a['read']['raw_sha']==b['read']['raw_sha']and a['scores']['raw_sha']==b['scores']['raw_sha']and a['ordinary_error']['raw_sha']==b['ordinary_error']['raw_sha']and a['actual_writer_error']['raw_sha']!=b['actual_writer_error']['raw_sha'],'same ordinary actual pre-W input, different actual phase vs sham writer')
    return dict(scope='actual pinned donor phase local W writer on full-vocab synthetic SLL fixture, no Flat owner or acquisition',native_activation=False,W_shape=[516,50257],arms=out,phase_sham_actual_spread=abs(a['actual_applied']-b['actual_applied']),seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    r=run();p=Path(__file__).with_name('results_v17a');raw=json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
    with (p/'full_writer_fixture.json.gz').open('wb')as f:
        with gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0)as g:g.write(raw)
    s={k:v for k,v in r.items()if k!='arms'};s['raw_sha']=sha(raw);s['arms']={k:dict(actual=v['actual']['actual_applied'],matched=None if v['ledger']is None else v['ledger']['qualified'],writer_error_sha=v['actual']['actual_writer_error']['raw_sha'])for k,v in r['arms'].items()};(p/'full_writer_fixture_summary.json').write_text(json.dumps(s,indent=2,sort_keys=True)+'\n');print(json.dumps(s,indent=2))
