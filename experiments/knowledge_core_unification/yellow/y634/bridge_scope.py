"""Detached bridge provenance comparison, never returns a live replacement."""
from hashlib import sha256
import json,copy
from experiments.knowledge_core_unification.yellow.y590.frontier import need
from experiments.knowledge_core_unification.yellow.y485.online import digest

def h(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def provenance(receipt,chart):return sha256((receipt['native_sha']+receipt['source_pin']+receipt['generation']+chart+'support_assisted').encode()).hexdigest()
def scope_rows(current,prior):
 a=prior['historical_A']['carrier'][0];b=current['historical_A']['carrier'][0];ar=a['receipt'];br=b['receipt'];need(ar['status']==br['status']=='qualified_online_support' and a['physical']['physical_digest']==b['physical']['physical_digest'] and all(ar[k]==br[k] for k in set(ar)-{'native_sha'}) and set(ar)==set(br),'exact actual historical raw physical field/receipt except owner-bound native SHA');need(all(digest(current[k])==digest(prior[k]) for k in ('A_bridge','B_bridge','extension','same_support','initial_chart_sha','A_bridge_sha','historical_A_numeric_drift','base_D_sha')),'exact repeated typed source, numeric bridge, append, measured old values and D');return ar,br

def verify_preimage(preimage,old_receipt,new_receipt,chart,old_id,new_id):
 # Y495 digest canonical fields. Every numeric factor and vector is pinned,
 # only the single currently verified detached observation provenance changes.
 p=copy.deepcopy(preimage);need(h(p)==new_id,'actual current live bridge digest preimage');old=provenance(old_receipt,chart);new=provenance(new_receipt,chart);rows=[i for i,r in enumerate(p[5]) if r[2]=='detached_observed_numeric'];need(len(rows)==1 and p[5][rows[0]][1]==new and p[5][rows[0]][0]==sha256(bytes.fromhex(new_receipt['values'])).hexdigest()==sha256(bytes.fromhex(old_receipt['values'])).hexdigest(),'one exact actual historical protected vector/provenance');p[5][rows[0]][1]=old;need(h(p)==old_id,'only old historical receipt-derived provenance recovers exact archived bridge identity');return dict(current_identity=new_id,archive_identity=old_id,current_preimage=preimage,old_provenance=old,new_provenance=new,numeric_factor_hashes_exact_via_archived_digest=True,live_bridge_replacement=False,physical_authority=False)

def bridge_proof(bridge,current,prior):
 ar,br=scope_rows(current,prior);need(bridge.identity==current['B_bridge_sha']==bridge.digest(),'same actual live bridge untouched');pre=json.loads(json.dumps([bridge.owner,bridge.generation,bridge.chart_sha,bridge.entries,[(sha256(f.dual).hexdigest(),sha256(f.correction).hexdigest()) for f in bridge.factors],[(sha256(p.vector).hexdigest(),p.provenance,p.kind) for p in bridge.protected]]));r=verify_preimage(pre,ar,br,current['initial_chart_sha'],prior['B_bridge_sha'],current['B_bridge_sha']);need(bridge.identity==bridge.digest()==current['B_bridge_sha'],'live bridge never changed by detached identity comparison');return r
