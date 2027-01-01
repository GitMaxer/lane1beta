import json, statistics, pathlib
P=pathlib.Path('.')
def load(p): return json.loads(P.joinpath(p).read_bytes())
def ms(x): return None if x is None else round(x/1e6,3)
def med(xs): return ms(statistics.median(xs)) if xs else None
W=[load(p) for p in sorted(P.glob('world-*.json'))]
G=[]
if P.joinpath('final-replay.json').exists(): G=load('final-replay.json')
raw={r['seed']:r for r in load('raw-allocation.json')} if P.joinpath('raw-allocation.json').exists() else {}
C=load('cold-heap.json') if P.joinpath('cold-heap.json').exists() else []
gm={(g['seed'],g['mode']):g for g in G}
a=[]
for w in W:
 p=w['phases'][0];i=w['initial'];qs=[r for p in w['phases'] for r in p['rows']]
 g=gm.get((w['seed'],w['mode']));z=raw.get(w['seed'],{}) if w['mode']=='raw' else p['new_memory'].get('allocated',{})
 if w['mode']=='raw':z=z.get('allocation',{})
 gp={q['phase']:q for q in g['phases']} if g else {}
 ch=[]
 for p in w['phases']:
  d=p['receiver_follow'] or {}; gg=gp.get(p['name'],{});dd=gg.get('receiver') or {};gd=gg.get('group_full') or {}
  ch.append(dict(phase=p['name'],source_update_ms=ms(p['new_update_ns']),full_receiver_ms=ms(p['old_follow_ns']),delta_receiver_ms=ms(p['receiver_follow_ns']),refresh=d.get('refresh_terminals'),reused=d.get('reused_terminals'),decoded_pages=d.get('decoded_pages'),group_receiver_ms=ms(gg.get('group_full_ns')),replay_delta_receiver_ms=ms(gg.get('receiver_ns')),group_refresh=gd.get('refresh_terminals'),group_decode=gd.get('decoded_pages'),replay_refresh=dd.get('refresh_terminals'),replay_reused=dd.get('reused_terminals'),replay_decode=dd.get('decoded_pages'),snapshot_B=p['new_memory']['snapshot_bytes'],proof_heap_estimate_B=p['new_memory']['retained_python_bytes'],replay_delta_heap_estimate_B=gg.get('delta_memory',{}).get('retained_python_bytes'),replay_group_heap_estimate_B=gg.get('group_memory',{}).get('retained_python_bytes'),pending=p['pending'] is not None,full_B=sum(x['full_bytes'] for x in p['rows']),ref_B=sum(x['ref_bytes'] for x in p['rows'])))
 a.append(dict(seed=w['seed'],mode=w['mode'],terminals=w['terminal_count'],queries=len(qs),source_boot_ms=ms(i['carrier_boot_ns']),proof_boot_ms=ms(i['new_boot_ns']),original_full_boot_ms=ms(i['old_boot_ns']),group_boot_ms=ms(g['group_bootstrap_ns']) if g else None,replay_delta_boot_ms=ms(g['bootstrap_ns']) if g else None,initial_combined_B=z.get('combined'),initial_numeric_B=z.get('m_wire'),new_median_query_ms=med([r['new_query_ns'] for r in qs]),old_median_query_ms=med([r['old_query_ns'] for r in qs]),receiver_median_query_ms=med([r['receiver_query_ns'] for r in qs]),strong_direct_median_ms=med([r['direct_verify_ns'] for r in qs if r['direct_verify_ns'] is not None]),peak_query_heap={k:int(statistics.median([r['heap'][k] for r in qs if r['heap']])) for k in ('delta','full')} if any(r['heap'] for r in qs) else {},phases=ch))
out=dict(world_arms=len(W),queries=sum(x['queries'] for x in a),final_grouped_replay=sum(q['replayed'] for g in G for q in g['phases']),arms=a,cold=C)
P.joinpath('aggregate.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
for x in a:
 print(x['terminals'],x['mode'],'boot',x['source_boot_ms'],x['proof_boot_ms'],'query',x['new_median_query_ms'],x['strong_direct_median_ms'],'logical',x['initial_combined_B'],x['initial_numeric_B'])
 for p in x['phases'][3:7]:print(' ',p['phase'],p['refresh'],p['reused'],p['decoded_pages'],p['full_receiver_ms'],p['delta_receiver_ms'],'matched',p['group_receiver_ms'],p['replay_delta_receiver_ms'])
print('TOTAL',out['queries'],out['final_grouped_replay'])
