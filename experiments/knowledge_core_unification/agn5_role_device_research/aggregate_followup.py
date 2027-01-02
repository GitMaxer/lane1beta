"""AGN-5B completed receipts only. Keep Colab vs local CPU distinct; direct
throughput telemetry pairs and device residency summaries have separate schema.
"""
from __future__ import annotations
import argparse,json,collections,statistics,importlib.util
from pathlib import Path
# Actual repository layout or isolated analysis directory.
p=Path(__file__).with_name('aggregate_agn5.py');spec=importlib.util.spec_from_file_location('agn5_core_aggregate',p);a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def throughput(xs):
 groups=collections.defaultdict(list)
 for x in xs:
    groups[(x['seed'],x['columns'],x['neurons'],bool(x['stochastic']))].append(x)
 out=[]
 for k,rs in sorted(groups.items()):
    summary=[]
    for r in rs:summary.append({v:r[v] for v in ('device','telemetry','actual_ticks','median_ns','p90_ns','mean_ns','torch_version','source_sha','cue_sha','weight_sha','mesh_weight_sha','verified_ticks')})
    comps=[]
    for i,x in enumerate(rs):
        for y in rs[i+1:]:
            same_source=all(x[v]==y[v] for v in ('source_sha','cue_sha','weight_sha','mesh_weight_sha'));pairs=list(zip(x['rows'],y['rows'],strict=True));comps.append(dict(a=[x['device'],x['telemetry']],b=[y['device'],y['telemetry']],same_source=same_source,assigned=len(pairs),exact={v:sum(r[v]==s[v] for r,s in pairs) for v in ('cue_sha','spike_sha','spike_count','mesh_sha','final_sha','active_experts')},median_ratio=x['median_ns']/y['median_ns']))
    out.append(dict(seed=k[0],shape=list(k[1:3]),stochastic=k[3],runs=summary,comparisons=comps))
 return dict(pairs=out)
def resident(xs):
 rows=[r for x in xs for ph in x['phases'] for r in ph['states']];return dict(states=len(rows),exact=sum(r['exact'] for r in rows),dense_bytes=sum(r['dense_bytes'] for r in rows),resident_bytes=sum(r['resident_bytes'] for r in rows),tie_rows=sum(r['tie_rows'] for r in rows),screen_skipped=sum(r.get('screen_skipped',False) for r in rows),math_ratio=sum(r['direct_ns'] for r in rows)/max(1,sum(r['screened_ns'] for r in rows)),median_full_ns=statistics.median(r['direct_ns'] for r in rows),median_resident_ns=statistics.median(r['screened_ns'] for r in rows))
def isolation(xs):
 groups=collections.defaultdict(list)
 for x in xs:groups[(x['seed'],x['columns'],x['neurons'])].append(x)
 out=[]
 for k,rs in sorted(groups.items()):
    summary=[{v:r[v] for v in ('device','cue_mode','deterministic','actual_ticks','median_ns','max_native_cue_error','source_sha','cue_sha','cpu_table_sha','cpu_cue_sha','weight_sha','mesh_weight_sha')}|{'receipt_name':r.get('_receipt_name')} for r in rs];comp=[]
    for i,x in enumerate(rs):
      for y in rs[i+1:]:
        rows=list(zip(x['rows'],y['rows'],strict=True));exact={v:sum(a[v]==b[v] for a,b in rows) for v in ('cue_sha','spike_sha','spike_count','mesh_sha','final_sha','active_experts')};first={v:next((i+1 for i,(a,b) in enumerate(rows) if a[v]!=b[v]),None) for v in exact};comp.append(dict(a=x.get('_receipt_name'),b=y.get('_receipt_name'),same_locked_source=all(x[v]==y[v] for v in ('cpu_table_sha','cpu_cue_sha','weight_sha','mesh_weight_sha')),assigned=len(rows),exact=exact,first_divergence=first))
    out.append(dict(seed=k[0],shape=list(k[1:]),runs=summary,comparisons=comp))
 return dict(pairs=out)
def same_state(xs):
 rows=[r for x in xs for ph in x['phases'] for r in ph['pairs']];slots=[s for r in rows for s in r['slots']];fields=collections.defaultdict(list)
 for s in slots:
    for k,v in s['diff'].items():fields[k].append(v)
 return dict(pairs=len(rows),distinct_spike_pairs=sum(r['spike_bits']>0 for r in rows),total_spike_bit_differences=sum(r['spike_bits'] for r in rows),mesh_exact=sum(r['mesh_exact'] for r in rows),comparator_sign_disagree=sum(s['sign_disagree'] for s in slots),emission_disagree=sum(s['event_disagree'] for s in slots),max_disagree_margin=max((s['max_disagree_margin'] for s in slots),default=0),max_margin_abs=max((s['max_margin_abs'] for s in slots),default=0),fields={k:dict(max_abs=max(v['max_abs'] for v in rs),bits_changed=sum(v['bits_changed'] for v in rs)) for k,rs in fields.items()},cpu_ticks=sum(x['cpu_ticks'] for x in xs),cuda_ticks=sum(x['cuda_ticks'] for x in xs))
def cumulative(xs):
 out=[]
 for x in xs:
    rows=x['rows'];out.append(dict(seed=x['seed'],shape=[x['columns'],x['neurons']],actual_ticks=x['actual_ticks'],first_spike_difference=next((r['tick'] for r in rows if r['spike_bits']>0),None),rows=[dict(tick=r['tick'],spike_bits=r['spike_bits'],spike_counts=r['spike_counts'],same_route=r['same_route'],mesh_exact=r['mesh_exact'],mesh_l2=r['mesh_l2'],margin_max=max((s['max_margin_abs'] for s in r['slots']),default=0),comparator_sign_disagree=sum(s['sign_disagree'] for s in r['slots']),event_disagree=sum(s['event_disagree'] for s in r['slots']),max_disagree_margin=max((s['max_disagree_margin'] for s in r['slots']),default=0),fields={k:max((s['diff'][k]['max_abs'] for s in r['slots']),default=0) for k in ('raw_branch','g_tree','g_ampa','g_rec','g_nmda','basal','margin','theta','energy','vd','va','branch_voltage')}) for r in rows]))
 return dict(runs_detail=out)
def category(name):
 if name.startswith('native_throughput_') or name.startswith('throughput_'):return 'throughput'
 if name.startswith('device_cue_isolation_') or name.startswith('isolation_'):return 'isolation'
 if name.startswith('same_state_device_'):return 'same_state'
 if name.startswith('cumulative_device_trace_'):return 'cumulative_device'
 if name.startswith('resident_fast_bench_') or name.startswith('residentfast_'):return 'residentfast'
 if name.startswith('bounded_device_'):return 'device'
 if name.startswith('resident_bench_') or name.startswith('resident_'):return 'resident'
 if name.startswith('view_context_') or name.startswith('view_'):return 'view'
 if name.startswith('viewrep_'):return 'viewrep'
 if name.startswith('viewretain_') or name.startswith('view_retention_'):return 'viewretain'
 if name.startswith('rolecredit_') or name.startswith('role_credit_scan_'):return 'rolecredit'
 return a.kind(name)
def aggregate(paths):
 groups=collections.defaultdict(list);ticks=collections.Counter();f=[];seen=set()
 for p in sorted(paths,key=lambda v:v.name):
    if 'quick' in p.name:continue
    x=a.read(p);k=category(p.name);device=str(x['device']).split(':')[0];origin='colab' if p.name.startswith('colab_') else 'local';name=p.name.removeprefix('colab_');k=category(name);extra=(x.get('telemetry'),x.get('phases',[{}])[0].get('prefix_ticks') if k=='device' else None,p.name if k=='isolation' else None);key=(k,origin,device,x['seed'],x['columns'],x['neurons'],bool(x.get('stochastic',False)),extra)
    if key in seen:raise ValueError('duplicate complete receipt '+str(key))
    seen.add(key);x['_receipt_name']=p.name
    if device=='paired_cpu_cuda':
        if x['cpu_ticks']+x['cuda_ticks']!=x['actual_ticks']:raise ValueError('paired tick accounting')
        ticks['cpu']+=x['cpu_ticks'];ticks['cuda']+=x['cuda_ticks']
    else:ticks[device]+=x['actual_ticks']
    groups[(k,origin,device)].append(x);f.append(dict(file=p.name,kind=k,origin=origin,device=device,ticks=x['actual_ticks'],seed=x['seed'],shape=[x['columns'],x['neurons']]))
 out={};pairxs=collections.defaultdict(list)
 for (k,o,d),xs in sorted(groups.items()):
    fn=throughput if k=='throughput' else isolation if k=='isolation' else same_state if k=='same_state' else cumulative if k=='cumulative_device' else resident if k in ('resident','residentfast') else a.device if k=='device' else a.screen if k=='screen' else (lambda xs:a.screen(xs,True)) if k=='screennative' else a.replay if k=='replay' else a.credit if k in ('credit','rolecredit') else a.trajectory if k=='trajectory' else a.generic
    q=fn(xs);q.update(runs=len(xs),ticks=sum(x['actual_ticks'] for x in xs),seeds=[x['seed'] for x in xs]);
    if k=='viewretain':
        rows=[r for x in xs for ph in x['phases'] for g in ph['groups'] for r in g['context_retention']];ret={}
        for m in rows[0]['arms'] if rows else []:
            rs=[r['arms'][m] for r in rows];ret[m]={v:sum(r[v] for r in rs) for v in ('spike_distinct','mesh_distinct','typed_spike_distinct','typed_mesh_distinct')};ret[m].update(assigned=len(rs),retained_typed_spike=sum(r['typed_spike_distinct'] and r['spike_distinct'] for r in rs),retained_typed_mesh=sum(r['typed_mesh_distinct'] and r['mesh_distinct'] for r in rs),mean_spike_cosine=a.mean([r['spike_cosine'] for r in rs if r['spike_cosine'] is not None]),mean_mesh_cosine=a.mean([r['mesh_cosine'] for r in rs if r['mesh_cosine'] is not None]))
        q['context_retention']=ret
    if k=='global':q['diagnostic_typed_forks']=sum(x['diagnostic_extra_typed_forks'] for x in xs)
    if k=='null':
        ss=[s for x in xs for ph in x['phases'] for s in ph['energies']];q['null_energy_fraction']=sum(s['null_energy'] for s in ss)/max(sum(s['null_energy']+s['parallel_energy'] for s in ss),1e-30);q['max_native_dot_residual']=max(s['native_dot_residual'] for s in ss)
    if k=='contact':q['cal_qualified']=sum(x['cal_qualified'] for x in xs)
    out[' '.join((k,o,d))]=q;pairxs[(k,o)].extend(xs)
 pairs={}
 for (k,o),xs in pairxs.items():
    if k=='throughput':pairs[k+' '+o]=throughput(xs)['pairs']
    if k=='isolation':pairs[k+' '+o]=isolation(xs)['pairs']
    if k=='device':pairs[k+' '+o]=a.device(xs)['paired']
 # Compare same-seed, same-source deterministic physical panels across devices.
 panel_pairs=[]
 for (k,o),xs in pairxs.items():
    if k not in ('search','screennative','screen','resident','view','contact','null'):continue
    seeds=collections.defaultdict(list)
    for x in xs:seeds[(x['seed'],x['columns'],x['neurons'])].append(x)
    for sk,r in seeds.items():
        if len(r)!=2 or str(r[0]['device']).split(':')[0]==str(r[1]['device']).split(':')[0]:continue
        x,y=r;common=all(x[v]==y[v] for v in ('source_sha','cue_sha','weight_sha'));rows=[]
        for xx,yy in zip(x['phases'],y['phases'],strict=True):
            for u,v in zip(xx.get('pairs',[]),yy.get('pairs',[]),strict=True):
                rows.append(dict(exact={m:all(u['arms'][m][z]==v['arms'][m][z] for z in ('bits','eq_count','spikes_a','spikes_b','mesh_changed')) for m in u['arms']}))
        panel_pairs.append(dict(kind=k,origin=o,seed=sk[0],shape=list(sk[1:]),devices=[x['device'],y['device']],same_source_cue_weights=common,pairs=len(rows),exact={m:sum(r['exact'][m] for r in rows) for m in rows[0]['exact']} if rows else {}))
 return dict(complete_receipts=len(f),ticks_by_device=dict(ticks),total_actual_ticks=sum(ticks.values()),receipts=f,groups=out,device_and_throughput_pairs=pairs,panel_device_pairs=panel_pairs)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a0=p.parse_args();a0.output.write_text(json.dumps(aggregate(a0.paths),sort_keys=True,allow_nan=False,indent=2)+'\n')
