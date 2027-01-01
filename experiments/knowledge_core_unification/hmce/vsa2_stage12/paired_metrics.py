"""Aggregate-only paired downstream displacements from actual held trajectories.
No event vector, per-source prediction or raw generation enters publication.
Post-hoc descriptive audit, never used to fit or select policy.
"""
from collections import defaultdict
from math import fsum,sqrt

def flat(a):
    if isinstance(a,list):
        for x in a:yield from flat(x)
    else:yield float(a)

def vector(events,key):
    assert len(events)==4
    if key=='branch':
        return tuple(v for e in events[1:] for d in e['dend'] for v in flat(d['branch']))
    return tuple(v for e in events[1:] for v in flat(e[key]))

class HeldPairs:
    def __init__(self):self.rows={}
    def add(self,r):
        if r['track']!='composition_physical' or ':' not in r['arm']:return
        lane,arm=r['arm'].split(':')
        assert lane in ('observed_reference','text_candidate')
        key=(r['seed'],lane,arm,r['group'])
        assert key not in self.rows
        self.rows[key]={k:vector(r['events'],k) for k in ('mesh','spikes','branch','final')}
    def aggregate(self):
        out={}
        for seed,lane in sorted({k[:2] for k in self.rows}):
            arms={arm:{g:v for (s,l,a,g),v in self.rows.items() if (s,l,a)==(seed,lane,arm)}
                  for arm in ('fixed','geometry','branch_local','branch_rotate')}
            assert all(set(v)==set(arms['fixed']) for v in arms.values())
            pairs=(('fixed','geometry'),('geometry','branch_local'),('geometry','branch_rotate'),('branch_local','branch_rotate'))
            lane_out={}
            for a,b in pairs:
                stats=defaultdict(list)
                for g in sorted(arms[a]):
                    x,y=arms[a][g],arms[b][g]
                    for k in ('mesh','spikes','branch','final'):
                        assert len(x[k])==len(y[k])
                        if k=='final':stats['changed_final_cells'].append(sum(i!=j for i,j in zip(x[k],y[k])))
                        else:stats[k+'_l2'].append(sqrt(fsum((i-j)**2 for i,j in zip(x[k],y[k]))))
                n=len(arms[a])
                assert n
                lane_out[a+'->'+b]={'paired_exposures':n,**{k:{'sum':fsum(v),'mean':fsum(v)/n,'nonzero_exposures':sum(x>1e-8 for x in v)} for k,v in stats.items()}}
            out.setdefault(seed,{})[lane]=lane_out
        return out
