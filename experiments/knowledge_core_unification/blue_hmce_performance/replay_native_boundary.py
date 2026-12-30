"""P3 exact replay of measured native CA3 raw input through actual adapter."""
import argparse,base64,gzip,json,hashlib,time,statistics,resource,cProfile,pstats,io
from pathlib import Path
import numpy as np
import native_adapter as a
import source_panel as s
from cache_atlas import CachedAtlas64
from packed_cache import PackedAtlas64
from typed_geometry import TypedAtlas64

PINS={'native_adapter.py':'7394c2fad115375691f9452fc6d22ef92d50a3713980433df780ab5bd871bd52',
      'source_panel.py':'e94640c8bc973a95098e34aea8103956eb756a364cf3d2963e1826150b155bfc',
      'results/mechanical_3371.part-000.jsonl.gz':'cb127388eda193aa0e22fe64bb644c1809cc9d88507ac7bdafdefb6546a7b981'}
MODES=('baseline','typed','full','packed_typed','packed_full','packed_second_hit')
def require(c,m):
    if not c:raise RuntimeError(m)
def load():
    root=Path(a.__file__).parent
    for p,h in PINS.items():require(hashlib.sha256((root/p).read_bytes()).hexdigest()==h,'native replay source pin: '+p)
    sources={x.source_id:x for x in s.sources('A')}
    geometry={};rows=[];summary=None
    with gzip.open(root/'results/mechanical_3371.part-000.jsonl.gz','rt')as f:
        for l in f:
            x=json.loads(l);st=x.get('stage')
            if st=='atlas_fit':summary=x['summary'];require(x['first_phase']=='A','fit phase')
            if st=='hmce_begin' and x['mode']!='stock':
                k=x['mode'],x['source'];require(k not in geometry,'ambiguous source/variant begin');geometry[k]=x['geometry']
            if st=='hmce_cleanup' and x['mode']!='stock':
                k=x['mode'],x['source'];b=base64.b64decode(x['raw']['b64']);q=np.frombuffer(b,dtype='<f4').copy()
                require(a.array_receipt(q)==x['raw'],'actual input bytes')
                actual=base64.b64decode(x['actual']['b64']);require(hashlib.sha256(actual).hexdigest()==x['actual']['sha256'],'actual output bytes')
                g=geometry[k];src=sources[k[1]];require(src.digest==g['raw_sha'],'actual source digest')
                c={z:v for z,v in x['control'].items() if z!='status'}
                rows.append(dict(mode=k[0],source=src,query=q,actual=actual,g=g,control=c,tick=x['tick'],ordinal=x['ordinal']))
    require(summary is not None and len(rows)==16 and len(geometry)==8,'preregistered complete nonstock panel')
    return rows,summary

def make(mode):
    kw=dict(seed=3371,angle=a.ANGLE)
    if mode=='baseline':return a.make_atlas('A')[0]
    if mode.startswith('packed_'):m=PackedAtlas64(packed_mode=mode[7:],**kw)
    else:m=CachedAtlas64(cache_mode=mode,**kw)
    for src,split in s.fit_partition('A'):
        _,obs=a.observations(src)
        for o in obs:m.observe(o,split=split)
    m.fit();return m

def run_one(m,r):
    d,g=a.direction(m,r['source'],r['mode']);v,t=a.transport(r['query'],d,r['mode'])
    return (d.tobytes(),g,v.tobytes(),t)
def verify_recorded(r,x):
    require(x[1]==r['g'],'whole native geometry receipt mismatched')
    require(x[2]==r['actual'],'actual native transported bytes mismatched')
    require(x[3]==r['control'],'native transport scalar receipt mismatched')
def clear(m):
    if hasattr(m,'clear_cache'):m.clear_cache()
def timed(m,rows,expected,reps):
    tt=[]
    for i in range(reps):
        start=time.perf_counter_ns();got=[run_one(m,r)for r in rows];elapsed=time.perf_counter_ns()-start
        require(got==expected,'whole replay mismatch');tt.append(elapsed/1000/len(rows))
    return dict(median_us=statistics.median(tt),min_us=min(tt),max_us=max(tt),rows=len(rows),repetitions=reps)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);args=p.parse_args()
    rows,summary=load();base=make('baseline');require(json.loads(json.dumps(base.summary()))==summary,'saved geometry fit exact after literal JSON tuple/list representation')
    expected=[run_one(base,r)for r in rows]
    for r,x in zip(rows,expected):verify_recorded(r,x)
    results={}
    for mode in MODES:
        m=base if mode=='baseline'else make(mode)
        require(m.summary()==base.summary() and m.bridge_snapshot()==base.bridge_snapshot(),'wrapper fit exact')
        # Each independent cold replay begins empty; duplicate source q changes remain recorded.
        cold=[]
        for _ in range(5):clear(m);cold.append(timed(m,rows,expected,1)['median_us'])
        warm=timed(m,rows,expected,40)
        require(m.summary()==base.summary(),'read-only inference')
        results[mode]=dict(cold_median_us=statistics.median(cold),cold_values_us=cold,warm=warm,
                           cache=None if mode=='baseline' else m.allocation_audit()['cache'])
    for v in results.values():
        v['cold_speedup']=results['baseline']['cold_median_us']/v['cold_median_us']
        v['warm_speedup']=results['baseline']['warm']['median_us']/v['warm']['median_us']
    c=cProfile.Profile();c.enable()
    for _ in range(20):[run_one(base,r)for r in rows]
    c.disable();stream=io.StringIO();pstats.Stats(c,stream=stream).strip_dirs().sort_stats('cumulative').print_stats(30)
    out=dict(scope='replayed actual recorded seed3371 CA3 raw query, no new physical ticks and no whole-native speed claim',pins=PINS,
             model_sha=summary['model_sha'],actual_cleanup_records=len(rows),sources=sorted({r['source'].source_id for r in rows}),
             variants=sorted({r['mode'] for r in rows}),all_recorded_receipts_exact=True,
             matched_checks=len(rows)*45*len(MODES),results=results,baseline_profile=stream.getvalue(),peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False));print(json.dumps({k:{'cold':v['cold_speedup'],'warm':v['warm_speedup']}for k,v in results.items()},indent=2))
if __name__=='__main__':main()
