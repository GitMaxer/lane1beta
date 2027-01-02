"""Summarize frozen raw calibration; no additional timed workloads."""
import argparse,json,math,statistics
from collections import defaultdict
from pathlib import Path

M=statistics.median
KEY=('panel','seed','n','family','mode','factor','prefix')
def ranks(xs):
    ordered=sorted(range(len(xs)),key=lambda i:xs[i]);r=[0.]*len(xs);a=0
    while a<len(xs):
        b=a+1
        while b<len(xs) and xs[ordered[b]]==xs[ordered[a]]:b+=1
        for i in ordered[a:b]:r[i]=(a+b-1)/2+1
        a=b
    return r

def corr(xs,ys):
    if len(xs)<3:return None
    a,b=ranks(xs),ranks(ys);ma,mb=statistics.mean(a),statistics.mean(b);x=[i-ma for i in a];y=[i-mb for i in b];d=math.sqrt(sum(i*i for i in x)*sum(i*i for i in y))
    return sum(i*j for i,j in zip(x,y))/d if d else None

def summary(raw):
    group=defaultdict(list)
    for r in raw:group[tuple(r[k] for k in KEY)].append(r)
    cases=[]
    for k,g in group.items():
        assert len(g)==3
        cp=[r for r in g if r['measurement']=='cpu'];mem=[r for r in g if r['measurement']=='python_alloc'];assert len(cp)==2 and len(mem)==1
        assert all(r['outcome']==g[0]['outcome'] for r in g)
        warm=[x for r in cp for x in r['times'][1:]];cold=[r['times'][0] for r in cp];perrep=[M([x['cpu_ns'] for x in r['times'][1:]]) for r in cp]
        d=dict(zip(KEY,k));d.update(g[0]['outcome']);d.update(
            cold_cpu_ns=M([x['cpu_ns'] for x in cold]),warm_cpu_ns=M([x['cpu_ns'] for x in warm]),cold_wall_ns=M([x['wall_ns'] for x in cold]),warm_wall_ns=M([x['wall_ns'] for x in warm]),
            warm_cpu_replicate_ratio=max(perrep)/min(perrep),warm_cpu_replicates_ns=perrep,
            import_cpu_ns=M([r['import_time']['cpu_ns'] for r in cp]),setup_cpu_ns=M([r['setup_time']['cpu_ns'] for r in cp]),
            baseline_peak_rss_kib=M([r['baseline_peak_rss_kib'] for r in cp]),cold_peak_rss_kib=M([x['peak_rss_kib'] for x in cold]),final_peak_rss_kib=M([r['times'][-1]['peak_rss_kib'] for r in cp]),
            peak_rss_growth_cold_kib=M([r['times'][0]['peak_rss_kib']-r['baseline_peak_rss_kib'] for r in cp]),peak_rss_growth_final_kib=M([r['times'][-1]['peak_rss_kib']-r['baseline_peak_rss_kib'] for r in cp]),
            baseline_rss_kib=M([r['baseline_rss_kib'] for r in cp]),cold_rss_kib=M([x['rss_kib'] for x in cold]),
            python_peak_bytes=mem[0]['python_peak_bytes'],python_retained_bytes=mem[0]['python_retained_bytes'])
        cases.append(d)
    return sorted(cases,key=lambda d:tuple(d[k] for k in KEY))

def paired(cases,mode,subset=None):
    common=[x for x in cases if x['panel']=='common' and (subset is None or subset(x))];by={(r['seed'],r['n'],r['family'],r['mode']):r for r in common};pairs=[]
    for r in common:
        if r['mode']!='large':continue
        old=by[(r['seed'],r['n'],r['family'],mode)]
        if r['cert'] and old['cert']:
            assert r['count']==old['count'];pairs.append((r,old))
    if not pairs:return dict(n=0)
    o=dict(n=len(pairs))
    for name in ('work','cold_cpu_ns','warm_cpu_ns','warm_wall_ns','python_peak_bytes','python_retained_bytes'):
        o[name]=dict(old_sum=sum(b[name] for a,b in pairs),new_sum=sum(a[name] for a,b in pairs),median_old_over_new=M([b[name]/a[name] for a,b in pairs]),new_less=sum(a[name]<b[name] for a,b in pairs))
    return o

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();cases=summary(json.loads(a.raw.read_text()));modes=('legacy','view_selected_root','grouped_root')
    pairs={m:paired(cases,m) for m in modes}
    subgroups={m:{f'{n}:{f}':paired(cases,m,lambda r:r['n']==n and r['family']==f) for n in (128,512) for f in ('functional_pair','cycle_typed','source_rich')} for m in modes}
    corr_rows={}
    for mode in ('large',*modes):
        for n in (None,128,512):
            cs=[x for x in cases if x['panel']=='common' and x['mode']==mode and x['cert'] and (n is None or x['n']==n)]
            corr_rows[f'{mode}:{n}']=dict(n=len(cs),cpu_spearman=corr([x['work'] for x in cs],[x['warm_cpu_ns'] for x in cs]),bytes_spearman=corr([x['work'] for x in cs],[x['python_peak_bytes'] for x in cs]))
    a.output.write_text(json.dumps(dict(cases=cases,pairs=pairs,subgroups=subgroups,correlation=corr_rows),separators=(',',':')))
if __name__=='__main__':main()
