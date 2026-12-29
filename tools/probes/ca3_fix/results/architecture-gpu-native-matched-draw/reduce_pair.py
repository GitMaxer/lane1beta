import json,hashlib,collections

def reduce_pair(raw):
 n=list(map(json.loads,raw.decode().splitlines()));a={m:[z for z in n if z['device']==m]for m in ('capture','stock','replay')};out={'format':'actual-native-matched-draw-v1','full_raw_sha256':hashlib.sha256(raw).hexdigest(),'full_raw_bytes':len(raw),'full_raw_rows':len(n)}
 out['start']={m:next((z for z in rr if z['stage']=='start'),None)for m,rr in a.items()};out['initial']={m:next((z for z in rr if z['stage']=='initial_move'),None)for m,rr in a.items()};out['training']={m:[z for z in rr if z['stage']=='train']for m,rr in a.items()};out['terminal']={m:[z for z in rr if z['stage']=='summary']for m,rr in a.items()};out['failures']=[z for z in n if z['stage']in ('train_failure','draw_mismatch')];out['draw_terminal']=[z for z in n if z['stage']=='draw_terminal']
 draws={m:{z['draw_i']:z for z in rr if z['stage']=='draw'}for m,rr in a.items()};out['draw_count']={m:len(d)for m,d in draws.items()};out['primitive_counts']={m:dict(collections.Counter(z['signature']['primitive']for z in d.values()))for m,d in draws.items()}
 out['draw_comparison']={}
 for m in ('stock','replay'):
  pairs=[(draws['capture'][i],draws[m][i])for i in sorted(set(draws['capture'])&set(draws[m]))];diff=[(x,y)for x,y in pairs if x['signature']!=y['signature']or x['delivered_draw_sha']!=y['delivered_draw_sha']];orig=[(x,y)for x,y in pairs if x['delivered_draw_sha']!=y['original_draw_sha']]
  out['draw_comparison'][m]={'paired':len(pairs),'signature_exact':sum(x['signature']==y['signature']for x,y in pairs),'delivered_exact':sum(x['delivered_draw_sha']==y['delivered_draw_sha']for x,y in pairs),'original_exact':sum(x['delivered_draw_sha']==y['original_draw_sha']for x,y in pairs),'first_delivered_difference':list(diff[0])if diff else None,'first_original_difference':list(orig[0])if orig else None}
 out['first_two_actual']={m:[z for z in rr if z['stage']in ('learn','projector')and z['learn_i']<=2]for m,rr in a.items()}
 return out
