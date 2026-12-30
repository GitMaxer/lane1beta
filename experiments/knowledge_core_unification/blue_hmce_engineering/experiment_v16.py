"""Full 50,257-column actual SLL fixture writer, no whole owner or free-generation efficacy."""
from pathlib import Path
import gc,json,resource,time
from test_phase_plasticity_v16 import T,out
from phase_plasticity_v16 import *
from test_acquisition_v12 import _FakeMoE

def run():
    start=time.monotonic();T.setUpClass();src={'0':T.src['0']};ss={};ref=None
    for mode in MODES:
        l=SpikingLanguageLoop(_FakeMoE(),seed=13,learning_rate=.2);l.ensure_tokens(list(range(50257)));require(len(l.token_ids)==50257 and l.w_projector.shape==(516,50257),'actual full-column fixture')
        init=h(l.w_projector)
        with FixtureScope(l,mode,src,reference=ref,fixture=True)as scope:
            scope.prepared('0',src['0']);prefix=()
            for i,t in enumerate((101,EOS)):
                o=out(i,i);l.predict(o,l.token_ids);scope.learn(o,t,prefix,'0');prefix+=(t,)
        if mode=='stock':ref=DoseReference.from_scope(scope)
        else:require(scope.summary()['ledger']['qualified'],'component actual matched per-phase dose')
        ss[mode]=dict(init_w=init,final_w=h(l.w_projector),summary=scope.summary(),receipts=scope.receipts)
        del l,scope;gc.collect()
    require(len({x['init_w']for x in ss.values()})==1,'same pristine full-column fixture W')
    require(len({x['receipts'][0]['teacher_read_sha']for x in ss.values()})==1 and len({x['receipts'][0]['score_sha']for x in ss.values()})==1,'same initial actual read/score')
    spread={p:max(x['summary']['ledger']['actual'][p]for k,x in ss.items()if k!='stock')-min(x['summary']['ledger']['actual'][p]for k,x in ss.items()if k!='stock')for p in ('ONSET','STOP')}
    result=dict(scope='actual pinned SLL calls on synthetic cortical fixture, no whole owner, no free-generation accuracy or native effect',vocab=50257,W_shape=(516,50257),native_activation=False,rows=8,actual_fixture_ticks=24,actual_eventful_fixture_updates=8,spread=spread,arms=ss,seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return result
if __name__=='__main__':
    x=run();p=Path(__file__).with_name('results_v16');(p/'full_fixture.json').write_text(json.dumps(x,indent=2,sort_keys=True)+'\n');print(json.dumps({k:v for k,v in x.items()if k!='arms'},indent=2));print(json.dumps({k:v['summary'] for k,v in x['arms'].items()},indent=2))
