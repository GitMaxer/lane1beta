"use strict";
const UTF=s=>Array.from(unescape(encodeURIComponent(s)),c=>c.charCodeAt(0)),decode=a=>decodeURIComponent(escape(String.fromCharCode(...a)));
const clone=x=>JSON.parse(JSON.stringify(x)),freeze=x=>{if(x&&typeof x==="object"){for(let v of Object.values(x))freeze(v);Object.freeze(x)}return x};const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b),key=JSON.stringify,uniq=a=>[...new Set(a)],roles=["r0","r1","r2","r3"],dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=x=>Math.sqrt(dot(x,x));
const safeVec=x=>Array.isArray(x)&&x.length===16&&x.every(Number.isFinite)&&norm(x)>1e-8;
class BindingCore{
 constructor(){this.ground=[];this.charts=[];this.edits=[];this.events=new Map();this.history=new Map();this.authority_revision=0}
 addGround(r){
  if(this.ground.length>=512||!r||typeof r.source_id!=="string"||typeof r.literal!=="string"||!r.literal||!["identity","context"].includes(r.kind)||typeof r.anchor_id!=="string"||!safeVec(r.direction)||this.ground.some(z=>z.source_id===r.source_id))throw Error("ground receipt");
  if(r.literal.toLowerCase().length!==r.literal.length||this.ground.some(z=>z.kind===r.kind&&z.anchor_id===r.anchor_id&&!same(z.direction,r.direction)))throw Error("anchor instability");this.ground.push(freeze(clone(r)));this.authority_revision++;
 }
 spans(raw){
  if(typeof raw!=="string"||!raw||UTF(raw).length>4096)return{status:"unknown",spans:[]};
  const low=raw.toLowerCase(),out=[];if(low.length!==raw.length)return{status:"unknown",spans:[]};for(let lit of uniq(this.ground.map(x=>x.literal.toLowerCase()))){
   let from=0;while(from<low.length){let i=low.indexOf(lit,from);if(i<0)break;from=i+lit.length;
    if(/[\p{L}\p{N}]/u.test(low[i-1]??" ")||/[\p{L}\p{N}]/u.test(low[i+lit.length]??" "))continue;
    let records=this.ground.filter(r=>r.literal.toLowerCase()===lit),ids=uniq(records.map(r=>r.kind+":"+r.anchor_id));if(ids.length!==1)return{status:"ambiguous",spans:[]};
    let d=records[0];if(!records.every(r=>same(r.direction,d.direction)))return{status:"conflict",spans:[]};
    out.push({literal:raw.slice(i,i+lit.length),start:i,end:i+lit.length,byte_start:UTF(raw.slice(0,i)).length,byte_end:UTF(raw.slice(0,i+lit.length)).length,kind:d.kind,anchor_id:d.anchor_id,direction:d.direction.slice(),grounding_sources:records.map(r=>r.source_id)})
   }
  }out.sort((a,b)=>a.start-b.start||b.end-a.end);const clean=[];for(let x of out){let prior=clean.at(-1);if(prior&&prior.end>x.start){if(x.end<=prior.end&&x.anchor_id===prior.anchor_id&&x.kind===prior.kind)continue;return{status:"ambiguous",spans:[]}}clean.push(x)}out.splice(0,out.length,...clean);
  if(out.some(x=>decode(UTF(raw).slice(x.byte_start,x.byte_end))!==x.literal))throw Error("byte span");
  return{status:"ok",spans:out}
 }
 signature(raw,spans){let s="",i=0;for(let x of spans){s+=raw.slice(i,x.start)+(x.kind==="context"?"#":"@");i=x.end}return(s+raw.slice(i)).toLowerCase()}
 addChart(r){
  if(this.charts.length>=1024||!r||typeof r.source_id!=="string"||!Number.isInteger(r.revision)||r.revision!==1||!["event","query"].includes(r.kind)||!["positive","negative"].includes(r.polarity)||this.charts.some(z=>z.source_id===r.source_id))throw Error("chart receipt");
  let s=this.spans(r.raw);if(s.status!=="ok"||!Array.isArray(r.slots)||r.slots.length!==s.spans.length)throw Error("chart spans");
  if(r.slots.some((x,i)=>s.spans[i].kind==="context"?x!=="context":!roles.includes(x))||uniq(r.slots).length!==r.slots.length)throw Error("chart role");
  if(r.kind==="event"&&(r.slots.length!==5||!roles.every(x=>r.slots.includes(x))||!r.slots.includes("context")))throw Error("event shape");
  if(r.kind==="query"&&(!roles.includes(r.destination_role)||r.slots.includes(r.destination_role)||!r.slots.some(x=>roles.includes(x))))throw Error("query shape");
  this.charts.push(freeze({...clone(r),signature:this.signature(r.raw,s.spans)}));this.authority_revision++;
 }
 // Pair receipts are independently observed examples, not user-provided "equivalent" booleans. Compare actual previously admitted source role maps.
 addEdit(a,b){
  if(this.edits.length>=256)throw Error("edit capacity");let x=this.charts.find(z=>z.source_id===a),y=this.charts.find(z=>z.source_id===b);if(!x||!y||x.kind!==y.kind||x.polarity!==y.polarity||!same(x.slots,y.slots)||x.destination_role!==y.destination_role)throw Error("non-equivalent source role");
  let s=x.signature,t=y.signature,i=0;while(i<s.length&&i<t.length&&s[i]===t[i])i++;let j=0;while(j<s.length-i&&j<t.length-i&&s[s.length-1-j]===t[t.length-1-j])j++;
  let d={old:s.slice(i,s.length-j),new:t.slice(i,t.length-j),left:i?s[i-1]:"^",right:j?s[s.length-j]:"$"};
  if(d.old===d.new||d.old.includes("@")||d.new.includes("@")||d.old.includes("#")||d.new.includes("#")||this.edits.some(e=>e.a===a||e.b===b||e.a===b||e.b===a))throw Error("edit support");
  if(!["fit","cal"].includes(x.scope)||x.scope!==y.scope)throw Error("edit stage");this.edits.push(freeze({a,b,d,base:s,kind:x.kind,scope:x.polarity,stage:x.scope}));this.authority_revision++;
 }
 exact(sig,kind){let rows=this.charts.filter(r=>r.signature===sig&&r.kind===kind),k=uniq(rows.map(r=>key([r.slots,r.destination_role,r.polarity])));if(k.length>1)return{status:"conflict"};
  if(uniq(rows.map(r=>r.source_id)).length<2)return{status:"unknown"};let r=rows[0];return{status:"ok",slots:r.slots,destination_role:r.destination_role,polarity:r.polarity,query_chart_sources:rows.map(z=>z.source_id)}
 }
 classify(raw,kind,allowEdit=true){let z=this.spans(raw);if(z.status!=="ok")return z;let sig=this.signature(raw,z.spans),x=this.exact(sig,kind);if(x.status!=="unknown"||!allowEdit)return{...x,spans:z.spans,signature:sig};
  let groups=new Map();for(let e of this.edits.filter(e=>e.kind===kind)){let k=key([e.d,e.scope]),v=groups.get(k)??[];v.push(e);groups.set(k,v)}let hits=[];
  for(let es of groups.values()){if(uniq(es.filter(e=>e.stage==="fit").map(e=>e.base)).length<2||uniq(es.filter(e=>e.stage==="cal").map(e=>e.base)).length<2)continue;let d=es[0].d;for(let i=0;i<=sig.length-d.new.length;i++){if(sig.slice(i,i+d.new.length)!==d.new|| (i?sig[i-1]:"^")!==d.left || (i+d.new.length===sig.length?"$":sig[i+d.new.length])!==d.right)continue;
    let q=this.exact(sig.slice(0,i)+d.old+sig.slice(i+d.new.length),kind);if(q.status==="ok"&&q.polarity===es[0].scope)hits.push({...q,edit_rule_sources:es.flatMap(e=>[e.a,e.b])})
  }}let types=uniq(hits.map(q=>key([q.slots,q.destination_role,q.polarity])));return{...(types.length===1?hits[0]:types.length>1?{status:"conflict"}:x),spans:z.spans,signature:sig}
 }
 // Source-authorized fact ingestion: source says occurrence/revision and event status, chart binds actual text spans. It never relocates anchors.
 ingest(r){
  if(!r||typeof r.occurrence_id!=="string"||typeof r.source_id!=="string"||!Number.isInteger(r.revision)||r.revision<1||!["positive","negative","retracted"].includes(r.polarity))throw Error("event receipt");
  let prior=this.events.get(r.occurrence_id);if((!prior&&this.events.size>=1024)||(prior&&this.history.size>=4096))throw Error("event capacity");if(prior&&(r.revision!==prior.revision+1||r.source_id!==prior.source_id)||!prior&&r.revision!==1)throw Error("stale event");
  if([...this.events.values()].some(e=>e.source_id===r.source_id&&e.occurrence_id!==r.occurrence_id))throw Error("foreign source");
  if(r.polarity==="retracted"){if(!prior)throw Error("missing retract");this.history.set(prior.occurrence_id+"@"+prior.revision,prior);let next={...prior,revision:r.revision,polarity:"retracted"};this.events.set(r.occurrence_id,freeze(next));this.authority_revision++;return clone(next)}
  let x=this.classify(r.raw,"event");if(x.status!=="ok"||x.polarity!==r.polarity)return{status:"no-authority"};
  let binding={};for(let i=0;i<x.slots.length;i++)binding[x.slots[i]]=x.spans[i];if(!roles.every(r=>binding[r])||!binding.context)throw Error("missing binding");
  let next={occurrence_id:r.occurrence_id,source_id:r.source_id,revision:r.revision,polarity:r.polarity,context_id:binding.context.anchor_id,binding,raw:r.raw,chart_sources:x.query_chart_sources,edit_rule_sources:x.edit_rule_sources??[]};
  if(prior)this.history.set(prior.occurrence_id+"@"+prior.revision,prior);this.events.set(r.occurrence_id,freeze(next));this.authority_revision++;return clone(next)
 }
 query(raw,mode="authority"){
  let x=this.classify(raw,"query",mode!=="exact");let base={schema:"role-query-v1",authority_revision:this.authority_revision,query_raw:raw,status:x.status==="ok"?"unknown":x.status,destination_role:x.destination_role??null,candidates:[],evidence:{query_chart_sources:x.query_chart_sources??[],edit_rule_sources:x.edit_rule_sources??[],grounding_sources:(x.spans??[]).flatMap(s=>s.grounding_sources)}};
  if(x.status!=="ok")return base;let q={};for(let i=0;i<x.slots.length;i++)q[x.slots[i]]=x.spans[i];let cues=Object.keys(q).filter(k=>k!=="context"),context=q.context?.anchor_id,all=[...this.events.values()].filter(e=>e.polarity!=="retracted"&&(context===undefined||e.context_id===context)),trace=[];
  // CP-style factors: geometric conjunctive proposals only. Exact identity and typed evidence authorize result; no dense role tensor.
  let score=(a,b)=>dot(a,b)/(norm(a)*norm(b));let proposed=all.map(e=>({e,scores:cues.map(k=>score(q[k].direction,e.binding[k].direction))})).filter(z=>z.scores.every(v=>Number.isFinite(v)&&v>=.8));
  let chosen;
  if(mode==="bag"){
   chosen=all.filter(e=>cues.every(k=>roles.some(r=>e.binding[r].anchor_id===q[k].anchor_id))&&e.polarity===x.polarity);
  }else if(mode==="tensor"||mode==="tensor_guard"){
   proposed.sort((a,b)=>b.scores.reduce((s,v)=>s+v,0)-a.scores.reduce((s,v)=>s+v,0));if(mode==="tensor_guard"&&proposed.length>1){let mean=z=>z.scores.reduce((s,v)=>s+v,0)/z.scores.length;if(mean(proposed[0])-mean(proposed[1])<=.05)return{...base,status:"ambiguous"}}chosen=proposed.length?[proposed[0].e]:[];
  }else {
   // Fail closed on geometric recall loss: compare exact sparse constraints to proposal, do not silently drop valid alternatives.
   let exact=all.filter(e=>cues.every(k=>e.binding[k].anchor_id===q[k].anchor_id));let pid=new Set(proposed.map(z=>z.e.occurrence_id));if(mode!=="pointer"&&exact.some(e=>!pid.has(e.occurrence_id)))return{...base,status:"no-authority"};
   // A negative receipt of the same requested relation is not absence. Any full same-binding positive/negative contradiction is unresolved.
   for(let a of exact)for(let b of exact)if(a.polarity!==b.polarity&&roles.every(r=>a.binding[r].anchor_id===b.binding[r].anchor_id)&&a.context_id===b.context_id)return{...base,status:"conflict"};
   chosen=exact.filter(e=>e.polarity===x.polarity)
  }
  if(!chosen.length)return{...base,status:"unknown"};let ids=uniq(chosen.map(e=>e.binding[x.destination_role].anchor_id));
  let cand=chosen.map(e=>({occurrence_id:e.occurrence_id,source_id:e.source_id,revision:e.revision,context_id:e.context_id,anchor_id:e.binding[x.destination_role].anchor_id,direction:e.binding[x.destination_role].direction.slice(),source_span:{literal:e.binding[x.destination_role].literal,byte_start:e.binding[x.destination_role].byte_start,byte_end:e.binding[x.destination_role].byte_end}}));
  return{...base,status:ids.length===1?"addressed":"ambiguous",candidates:cand,evidence:{...base.evidence,occurrence_sources:chosen.map(e=>[e.source_id,e.revision]),event_chart_sources:uniq(chosen.flatMap(e=>e.chart_sources)),proposed_occurrences:proposed.map(z=>z.e.occurrence_id),requested_polarity:x.polarity}}
 }
 validate(receipt){if(receipt?.schema!=="role-query-v1"||receipt.status!=="addressed"||typeof receipt.query_raw!=="string"||!Array.isArray(receipt.candidates)||!receipt.candidates.length)return false;return same(receipt,this.query(receipt.query_raw,"authority"))}
}
return {BindingCore,UTF,decode};