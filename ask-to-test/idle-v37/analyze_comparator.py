"""Recompute the actual comparator outputs and native signed-teach displacement."""
import collections,gzip,json,math
from pathlib import Path
p=Path(__file__).parent/'comparator-boundary.jsonl.gz'
rows=[json.loads(l)for l in gzip.open(p,'rt')]
assert rows[-1]['status']=='completed'
stats={};flips=[];natural_margin=[];loci=set();offsets=collections.Counter()
for r in rows:
    st=r['stage']
    if st not in ('natural','boundary'):continue
    a,b=r['arms']['unit'],r['arms']['idle']
    for d in (a,b):
        assert [int(v>t and rf<=0)for v,t,rf in zip(d['v_pre'][0],d['theta'][0],d['refr'][0])]==d['spikes'][0]
    vdelta=max(abs(x-y)for x,y in zip(a['v_pre'][0],b['v_pre'][0]))
    wdelta=math.sqrt(sum((i-j)**2 for aa,bb in zip(a['weights'],b['weights'])for i,j in zip(aa,bb)))
    ddelta=max(abs(x-y)for x,y in zip(a['drive'][0],b['drive'][0]))
    edelta=math.sqrt(sum((x-y)**2 for x,y in zip(a['error'][0],b['error'][0])))
    flip=a['spikes']!=b['spikes']
    suffix=st if st=='natural' else ('boundary_flip' if flip else 'boundary_same')
    s=stats.setdefault(suffix,{'pairs':0,'any_voltage_difference':0,'spike_difference':0,'max_abs_voltage_delta':0.,'max_abs_drive_delta':0.,'max_weight_l2':0.,'max_error_l2':0.})
    s['pairs']+=1;s['any_voltage_difference']+=int(vdelta>0);s['spike_difference']+=int(flip)
    for k,v in [('max_abs_voltage_delta',vdelta),('max_abs_drive_delta',ddelta),('max_weight_l2',wdelta),('max_error_l2',edelta)]:s[k]=max(s[k],v)
    if st=='natural':
        natural_margin.extend(abs(v-t)for v,t,rf in zip(a['v_pre'][0],a['theta'][0],a['refr'][0])if rf<=0)
    else:
        j=r['cell'];assert a['refr'][0][j]==b['refr'][0][j]==0
        assert r['common_shift']==r['calibration_unit_theta']-r['calibration_unit_v']+r['offset_ulp']*r['calibration_voltage_ulp']
        offsets[(r['offset_ulp'],int(flip))]+=1
        if flip:
            assert a['spikes'][0][j]!=b['spikes'][0][j]
            flips.append({k:r[k]for k in ('seed','mode','steps','pattern','cell','offset_ulp','common_shift','calibration_voltage_ulp')}|{'unit_v':a['v_pre'][0][j],'idle_v':b['v_pre'][0][j],'unit_theta':a['theta'][0][j],'idle_theta':b['theta'][0][j],'unit_spike':a['spikes'][0][j],'idle_spike':b['spikes'][0][j],'native_signed_teach_weight_l2':wdelta,'error_l2':edelta})
            loci.add((r['seed'],r['steps'],r['pattern'],r['cell']))
print(json.dumps({'source':rows[0],'stats':stats,'natural_eligible_cell_count':len(natural_margin),'natural_min_abs_margin':min(natural_margin),'skipped_refractory_cells':sum(x['stage']=='refractory_skip' for x in rows),'offset_pairs':{str(k):sum(offsets[k,j]for j in (0,1)) for k in (-1,0,1)},'offset_flips':{str(k):offsets[k,1]for k in (-1,0,1)},'distinct_seed_interval_pattern_cell_loci':sorted(loci),'flips':flips},indent=2))
