"""One-mode acquired A1913 detached analysis, same frozen factorial math.
No modification to previous 96-row analyzer or actual owner.
"""
import argparse,hashlib,json
from pathlib import Path
from analyze_native_bridge import feature,summarize

def analyze(path,panel):
    with path.open() as f:raw=[json.loads(l) for l in f]
    expected=json.loads(panel.read_text())
    if raw[0]['stage']!='start' or raw[-1]['stage']!='terminal' or raw[-1]['rows']!=32 or not raw[-1]['exact_restore'] or raw[-1]['old_A_exact']!=8 or raw[-1]['old_A_post_match'] is not True:
        raise RuntimeError('exact acquisition terminal required')
    rows=raw[1:-1]
    if len(rows)!=32 or len(expected)!=32:raise RuntimeError('complete fixed panel required')
    for r,e in zip(rows,expected):
        if r['mode']!='consistent' or r['case_id']!=e['case'] or r['prompt']!=e['prompt'] or r['factors']!=e['factors'] or r['restored_exact'] is not True or r['pre_owner']!=r['post_owner']:
            raise RuntimeError('exact preregistered case/owner receipt mismatch')
    names=['raw','chosen','decoder_query','prep','read','read_input','read_binding','read_ET','read_rate',
           'hippo_relay','hippo_ec','hippo_dg','hippo_ca3','last_router','last_afferents','last_mesh']
    result={'eventful':sum(r['dist'][0]['eventful'] for r in rows if r['status']=='PASS'),
             'effective_mode':sum(r['query'][0]['effective']=='consistent' for r in rows if r['status']=='PASS'),
             'pass_rows':sum(r['status']=='PASS' for r in rows),'features':{},'cells':{}}
    for fam,ctx in [(0,0),(0,1),(1,0),(1,1)]:
        subset=[r for r in rows if r['factors']['family']==fam and r['factors']['context']==ctx]
        result['cells'][f'{fam}:{ctx}']={'rows':len(subset),'eventful':sum(r['dist'][0]['eventful'] for r in subset if r['status']=='PASS'),'effective':sum(r['query'][0]['effective']=='consistent' for r in subset if r['status']=='PASS')}
    for name in names:
        vals=[(r,feature(r,name)) for r in rows]
        vals=[(r,v) for r,v in vals if v is not None]
        tr=[(r,v) for r,v in vals if r['factors']['family']==0 and r['factors']['context']==0]
        fs={}
        for family,context in [(0,1),(1,0),(1,1)]:
            te=[(r,v) for r,v in vals if r['factors']['family']==family and r['factors']['context']==context]
            fs[f'{family}:{context}']={k:summarize(tr,te,k) for k in ('order','role','queried_mention')+(('identity',) if family==0 else ())}
        result['features'][name]=fs
    return {'native_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source':raw[0]['source'],'physical_ticks':raw[-1]['physical_ticks'],'rows':len(rows),'old_A_exact':8,'old_A_heldout':4,'consistent':result}
def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);p.add_argument('--panel',type=Path,default=Path(__file__).with_name('preregistered_pilot32.json'));a=p.parse_args()
    res=analyze(a.input,a.panel);a.output.write_text(json.dumps(res,indent=2))
    r=res['consistent'];print('eventful',r['eventful'],'effective',r['effective_mode'],'cells',r['cells'])
    for name in ('raw','chosen','read','read_ET','hippo_ca3','last_mesh'):
        f=r['features'][name]['1:1']
        print(name,{k:(v.get('correct'),v.get('ties'),v.get('cosine')) for k,v in f.items()})
if __name__=='__main__':main()
