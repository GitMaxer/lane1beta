from pathlib import Path
from collections import Counter,defaultdict
import json
import numpy as np
D=Path(__file__).parent

def summarize(w):
    out=defaultdict(list);structured=defaultdict(list);quant=defaultdict(list);modes=Counter();payload=Counter();extra=Counter();budget=Counter()
    for r in w:
        for a in r['adaptive'].values():modes[a['mode']]+=1
        for m,a in r['outer'].items():out[m]+=a['rows'];payload[m]+=a['payload'];extra[m]+=a['extra'];budget[m]+=a['budget']
        for g,a in r['structured'].items():
            for x in a['rows']:structured[(g,x['mode'])].append(x)
            for x in r['perturb'][g]:quant[x['bits']].append(x)
    outer={}
    for m,rs in out.items():
        pos=[r for r in rs if r['kind']!='unknown_corruption'];neg=[r for r in rs if r['kind']=='unknown_corruption'];outer[m]=dict(exact=sum(r['exact']for r in pos),known=len(pos),unknown_wrong=sum(r['exact']for r in neg),unknown=len(neg),payload_bytes=payload[m],extra_bytes=extra[m],budget=budget[m],median_ms=float(np.median([r['ms']for r in pos])),p95_ms=float(np.percentile([r['ms']for r in pos],95)),maximum_ms=max(r['ms']for r in pos))
    struct={}
    for (g,m),rs in structured.items():
        pos=[r for r in rs if r['kind']!='unknown_corruption'];neg=[r for r in rs if r['kind']=='unknown_corruption'];struct[g+'_'+m]=dict(source_qualified=sum(r['source_qualified']for r in pos),exact=sum(r['exact']for r in pos),known=len(pos),semantic_refused=sum(r['status']=='semantic_proposal'and not r['source_qualified']for r in pos),unknown=len(neg),unknown_wrong=sum(r['source_qualified']for r in neg),large={kind:dict(qualified=sum(r['source_qualified']for r in pos if r['kind']==kind and r['k']>=512),total=sum(r['kind']==kind and r['k']>=512 for r in pos))for kind in ('random','burst','word','anchor','block')})
    return dict(pages=len(w),adaptive_modes=dict(modes),outer=outer,structured=struct,quantized_proposals={str(b):dict(qualified=sum(r['source_qualified']for r in rs),total=len(rs))for b,rs in quant.items()})
if __name__=='__main__':
    result=dict(v1=summarize(json.loads((D/'held_results.json').read_text())),final=summarize(json.loads((D/'held_final.json').read_text())),integration=json.loads((D/'integration_results.json').read_text()),source_reject=json.loads((D/'source_reject_results.json').read_text()),layered=json.loads((D/'layered_results.json').read_text()),bit=json.loads((D/'bit_results.json').read_text()),memory={p.stem:json.loads(p.read_text())for p in sorted(D.glob('memory_*.json'))});(D/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
