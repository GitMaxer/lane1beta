"""Read-only bounded coverage of exact prior public-synthetic A2959 receipt.
No missing precodec source/raster reconstruction, no source current inference.
"""
import argparse,base64,hashlib,json,itertools,collections
from pathlib import Path
PIN='fb01acc653930d916a643313b42828992caba7a1ad5225f26ab8bb791edccd7f';SIZE=37499243

def require(v,m):
    if not v:raise ValueError(m)
def tiny(t):
    require(type(t)is dict and t['shape']==[64]and t['dtype']=='float32'and type(t['b64'])is str and len(t['b64'])==344,'actual 64D receipt');b=base64.b64decode(t['b64'],validate=True);require(len(b)==256 and hashlib.sha256(b).hexdigest()==t['sha256'],'exact observed raw packet');return t['sha256']
def compare(x,y):
    out=dict(selected_equal=x['selected']==y['selected'],native_mesh_equal=x['native_mesh']==y['native_mesh'],transported_equal=x['transported']==y['transported'],token_equal=x['token']==y['token'],feature_equal=x['feature']==y['feature'],score_equal=x['score']==y['score'])
    out['observed_transport_to_token_alias']=not out['transported_equal']and out['token_equal'];out['raster_cause']='UNOBSERVED';return out

def audit(p):
    require(p.stat().st_size==SIZE,'exact authorized prior receipt byte size');h=hashlib.sha256();inventory=collections.Counter();coverage=collections.Counter();known={};train=held=None;terminal=None
    with p.open('rb') as f:
        for line in f:
            require(len(line)<=4000000,'bounded exact prior receipt line');h.update(line);x=json.loads(line);inventory[x['stage']]+=1
            if x['stage']=='start':train=x['training'];held=x['held']
            elif x['stage']=='terminal':terminal=x['status']
            elif x['stage']=='panel':
                sc=x['scoped'];ev=x['events'];ts=[z for z in sc if z['stage']=='relation_token_transport'];os=[z for z in sc if z['stage']=='relation_token_result'];ss=[z for z in sc if z['stage']=='relation_selected'];aa=[z for z in sc if z['stage']=='relation_apical'];cc=[z for z in sc if z['stage']=='relation_apical_cue'];new=[z for z in sc+ev if z['stage']=='source_residual_transmission'];coverage['panels']+=1;coverage['actual_new_precodec_observer_rows']+=len(new)
                if ts:
                    require(len(ts)==len(os)==len(x['ranks'])==1 and ts[0]['pos']==os[0]['pos']==0,'historical exact single position only');t,o=ts[0],os[0];native=tiny(t['native_mesh']);mix=tiny(t['transported_mesh']);token=tiny(t['actual_transmitted']);require(tiny(o['actual_presented'])==token,'actual presented input');coverage['positions_with_actual_final_mix_and_token']+=1
                    phy=[z for z in ev if z['stage']=='physical'and not z['prep']and z['position']==0];require([z['tick']for z in phy]==o['physical_frame_ticks']and all(tiny(z['input'])==token for z in phy),'actual prior physical token input join');coverage['physical_frames_with_exact_token_join']+=len(phy);coverage['scoped_selection_receipts']+=len(ss);coverage['actual_authoritative_selected_rows']+=sum(z['authority']for z in ss);coverage['apical_status_receipts']+=len(aa);coverage['actual_apical_cue_sha_receipts']+=len(cc)
                    # No local mix inputs or actual raster were observed in this historical record.
                    if x['tag'].startswith('known/'):
                        require(len(ss)==1 and ss[0]['authority']and ss[0]['source']==x['key'],'actual known selected evidence');q=x['ranks'][0];known[(x['mode'],x['key'])]=dict(selected=ss[0]['selected_sha'],row=ss[0]['row'],native_mesh=native,transported=mix,token=token,feature=q['feature_sha256'],score=q['score_f32_sha256'],eventful=q['eventful'])
    require(h.hexdigest()==PIN and terminal=='MECHANICAL_COMPLETE_AUDIT_PENDING','exact prior source pin and terminal evidence');require(len(train)==len(held)==4 and len(known)==32,'fixed known held/source/mode inventory')
    pairs=[];mode_pairs={};modes=('off','context','sham','fact');order=train+held
    for m in modes:
        mode_pairs[m]=collections.Counter()
        for k,l in itertools.combinations(order,2):
            x,y=known[m,k],known[m,l];z=compare(x,y);mode_pairs[m]['pairs']+=1;mode_pairs[m]['same_selected']+=int(z['selected_equal']);mode_pairs[m]['transport_distinct_token_equal']+=int(z['observed_transport_to_token_alias']);mode_pairs[m]['token_equal']+=int(z['token_equal'])
        for k,l in ((train[0],train[1]),(train[2],train[3]),(held[0],held[1]),(held[2],held[3])):
            pairs.append(dict(mode=m,pair=[k,l],**compare(known[m,k],known[m,l])))
    arms=collections.Counter()
    for k in order:
        for a,b in itertools.combinations(modes,2):
            z=compare(known[a,k],known[b,k]);arms['pairs']+=1;arms['transport_distinct_token_equal']+=int(z['observed_transport_to_token_alias']);arms['token_equal']+=int(z['token_equal'])
    return dict(raw_sha=PIN,raw_bytes=SIZE,stages=dict(inventory),coverage=dict(coverage),known_context_pairs=pairs,all_distinct_source_pairs={k:dict(v)for k,v in mode_pairs.items()},same_source_matched_mode_pairs=dict(arms),precodec_source_components='UNOBSERVED',codec_raster='UNOBSERVED',source_current_lease_identity='NOT_IN_HISTORICAL_RECEIPT',status='HISTORICAL_DOWNSTREAM_COVERAGE_ONLY_NO_RECONSTRUCTION',execution_permitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(audit(a.raw),indent=2,allow_nan=False))
