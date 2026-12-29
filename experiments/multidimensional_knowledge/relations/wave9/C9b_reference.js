// C7 detached synthetic affine relational composition in dynamic sensory charts, F5^2.
const P=5, IDS=Array.from({length:25},(_,i)=>i), M=["a","b","a-","b-","id"], SEEDS=[251,257,263];
const assert=(x,m)=>{if(!x)throw Error(m)}, mod=x=>((x%P)+P)%P, key=x=>x.join(",");
const inv=x=>{for(let i=1;i<P;i++)if(mod(i*x)===1)return i;throw Error("zero inverse")};
function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
function shuf(a,r){a=[...a];for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
const vec=IDS.map(i=>[i%P,Math.floor(i/P)]);
const affine=(A,x)=>A.map(r=>mod(r[0]*x[0]+r[1]*x[1]+r[2]));
const ident=[[1,0,0],[0,1,0]];
function compose(B,A){return B.map(r=>[mod(r[0]*A[0][0]+r[1]*A[1][0]),mod(r[0]*A[0][1]+r[1]*A[1][1]),mod(r[0]*A[0][2]+r[1]*A[1][2]+r[2])])}
function fit(rows){
 if(!rows.length)return {A:null,reason:"missing"};
 // Actual finite-field Gaussian elimination, exact arithmetic and no least-squares extrapolation.
 let mat=rows.map(([x,y])=>[...x,1,...y].map(mod)),rank=0;
 for(let col=0;col<3;col++){let i=mat.findIndex((r,k)=>k>=rank&&r[col]!==0);if(i<0)continue;[mat[i],mat[rank]]=[mat[rank],mat[i]];let q=inv(mat[rank][col]);mat[rank]=mat[rank].map(v=>mod(v*q));
   for(let j=0;j<mat.length;j++)if(j!==rank){let f=mat[j][col];mat[j]=mat[j].map((v,k)=>mod(v-f*mat[rank][k]))}rank++}
 if(mat.some(r=>r.slice(0,3).every(v=>v===0)&&(r[3]!==0||r[4]!==0)))return {A:null,reason:"conflict",rank};
 if(rank!==3)return {A:null,reason:"underidentified",rank};
 let A=[mat.slice(0,3).map(r=>r[3]),mat.slice(0,3).map(r=>r[4])];
 if(!rows.every(([x,y])=>key(affine(A,x))===key(y)))return {A:null,reason:"conflict",rank};
 return {A,reason:"identified",rank};
}

const QSEEDS=[307,311,313], OPS=["a","b","a-","b-","swap","id","id-alt"], DIM=10;
const DIST=(a,b)=>Math.sqrt(a.reduce((s,x,i)=>s+(x-b[i])**2,0));
const RADIUS=.72, CAND_RADIUS=1.65, MARGIN=.40, MAX_PATHS=128;
function fixture(seed){let r=rng(seed),map=shuf(vec,r),reverse=new Map(map.map((v,u)=>[key(v),u]));
 let chartForms={x:ident,y:[[1,2,1],[1,1,3]]},raw={};for(let c of Object.keys(chartForms))raw[c]=new Map(map.map((v,u)=>[u,affine(chartForms[c],v)]));
 let op={x:{a:[[1,1,0],[0,1,0]],b:[[1,0,0],[0,1,1]],"a-":[[1,4,0],[0,1,0]],"b-":[[1,0,0],[0,1,4]],swap:[[0,1,0],[1,0,0]],id:ident,"id-alt":ident},
 y:{a:[[1,0,0],[1,1,0]],b:[[1,0,1],[0,1,0]],"a-":[[1,0,0],[4,1,0]],"b-":[[1,0,4],[0,1,0]],swap:[[0,1,0],[1,0,0]],id:ident,"id-alt":ident}};
 return {sense:(c,u)=>raw[c].get(u),registry:Object.fromEntries(Object.keys(raw).map(c=>[c,[...raw[c]]])),step:(c,u,o)=>reverse.get(key(affine(op[c][o],map[u])))}
}
function rawSignal(op,template,seed,blend=null){let r=rng(seed),v=Array(DIM).fill(0),i=OPS.indexOf(op);assert(i>=0,"known physical cue");v[i]=2;
 if(blend!==null){let j=OPS.indexOf(blend);assert(j>=0&&j!==i,"actual ambiguous input");v[i]=1;v[j]=1}
 // Rendering variants share no exact sample; nuisance sensor channels only.
 v[OPS.length+template]=.24;return Object.freeze(v.map(x=>x+(r()-.5)*.12))
}
function source(f,ctx,uid,sourceID){
 let actual=[],current=uid,request=null,closed=false,issuedPath=null;
 return {
  produce(physicalOps,template,seed,options={}){
   assert(!closed&&physicalOps.length>=1&&physicalOps.length<=8,"bounded source path");
   let raw=physicalOps.map((op,i)=>options.outOfSupport?Object.freeze(Array(DIM).fill(9)):rawSignal(options.signalOps?.[i]??op,template,seed+i*1009,options.blends?.[i]??null));
   request=Object.freeze({sourceID,ctx,startId:current,start:Object.freeze([...f.sense(ctx,current)]),signals:Object.freeze(raw)});
   for(let [i,op]of physicalOps.entries()){let before=f.sense(ctx,current),u=current;current=f.step(ctx,current,op);
    actual.push(Object.freeze({sourceID,ctx,tick:i+1,u,v:current,before:Object.freeze([...before]),after:Object.freeze([...f.sense(ctx,current)]),signal:raw[i]}))}
   closed=true;let endpoint=Object.freeze({sourceID,ctx,startId:request.startId,uid:current,coord:Object.freeze([...f.sense(ctx,current)]),ticks:actual.length});
   issuedPath=Object.freeze({request,events:Object.freeze([...actual]),endpoint});return issuedPath
  },
  owns(path){return closed&&path===issuedPath&&path.request===request&&path.events.length===actual.length&&path.events.every((x,i)=>x===actual[i])&&path.endpoint.sourceID===sourceID&&path.endpoint.ctx===ctx&&path.endpoint.uid===current&&path.endpoint.startId===request.startId&&path.endpoint.ticks===actual.length&&key(path.endpoint.coord)===key(actual.at(-1).after)}
 }
}
function makePaths(f,seed,stage){
 const r=rng(seed),starts=shuf(IDS,r),subset=stage==="train"?starts.slice(0,9):starts.slice(9,14),paths=[];
 for(let c of ["x","y"])for(let [i,u]of subset.entries()){
  let id=stage+"|"+c+"|"+i,s=source(f,c,u,id);
  paths.push({source:s,path:s.produce(["a","b","a-","b-","swap","id","id-alt"],stage==="train"?i%2:1,seed+100*i+(c==="x"?10000:20000)+(stage==="cal"?30000:0))})
 }
 return paths
}
function discover(rows){
 let uniq=new Set(rows.map(r=>r.sourceID));assert(uniq.size>=2&&rows.length<=512,"bounded training support");
 let S=rows.map(r=>r.signal),seen=new Set(),clusters=[];
 for(let i=0;i<S.length;i++){if(seen.has(i))continue;let group=[i];seen.add(i);for(let n=0;n<group.length;n++)for(let j=0;j<S.length;j++)if(!seen.has(j)&&DIST(S[group[n]],S[j])<=RADIUS){seen.add(j);group.push(j)}
 let diam=Math.max(...group.flatMap(a=>group.map(b=>DIST(S[a],S[b]))));if(diam>1.0||new Set(group.map(i=>rows[i].sourceID)).size<4)continue;
 let center=Array.from({length:DIM},(_,k)=>group.reduce((s,i)=>s+S[i][k],0)/group.length);
 clusters.push({center,rows:group.map(i=>rows[i])})
 }
 clusters.sort((a,b)=>{for(let i=0;i<DIM;i++)if(a.center[i]!==b.center[i])return a.center[i]-b.center[i];return 0});
 return clusters
}
function credible(clusters,signal){if(!Array.isArray(signal)||signal.length!==DIM||signal.some(x=>!Number.isFinite(x)))return [];
 let d=clusters.map((c,i)=>[DIST(c.center,signal),i]).sort((a,b)=>a[0]-b[0]);if(!d.length||d[0][0]>CAND_RADIUS)return [];
 return d.filter(x=>x[0]<=CAND_RADIUS&&x[0]-d[0][0]<=MARGIN).map(x=>x[1])
}
function validateEpisode(x){let {source:s,path:p}=x;return s.owns(p)&&p.events.every((r,i)=>r.sourceID===p.request.sourceID&&r.ctx===p.request.ctx&&r.tick===i+1&&r.signal===p.request.signals[i]&&(i===0?key(r.before)===key(p.request.start):key(r.before)===key(p.events[i-1].after)&&r.u===p.events[i-1].v))}
function learn(registry,train,cal){
 assert([...train,...cal].every(validateEpisode),"actual independent source provenance");
 assert(new Set([...train,...cal].map(x=>x.path.request.sourceID)).size===train.length+cal.length,"distinct source IDs");
 let tr=train.flatMap(p=>p.path.events),cv=cal.flatMap(p=>p.path.events),clusters=discover(tr),maps=new Map(),qualification={};
 for(let [i,g]of clusters.entries())for(let c of Object.keys(registry)){
  let fitRows=g.rows.filter(r=>r.ctx===c),q=cv.filter(r=>r.ctx===c&&credible(clusters,r.signal).length===1&&credible(clusters,r.signal)[0]===i),m=fit(fitRows.map(r=>[r.before,r.after]));
  if(m.A&&(new Set(q.map(r=>r.sourceID)).size<3||new Set(q.map(r=>key(r.before))).size<3||!q.every(r=>key(affine(m.A,r.before))===key(r.after))))m={A:null,reason:"qualification_failed"};
  maps.set(c+"|"+i,m);qualification[c+"|"+i]={fit:fitRows.length,qualification:q.length,reason:m.reason};
 }
 let table=new Map(),examples=[],decoder={};for(let [c,rs]of Object.entries(registry))decoder[c]=new Map(rs.map(([u,x])=>[key(x),u]));
 for(let e of [...train,...cal]){let p=e.path;
  for(let i=0;i<p.events.length;i++)for(let j=i;j<p.events.length;j++){let rr=p.events.slice(i,j+1),cc=rr.map(r=>credible(clusters,r.signal));if(cc.some(v=>v.length!==1))continue;
   let k=[p.request.ctx,key(rr[0].before),...cc.map(v=>v[0])].join("|"),uid=rr.at(-1).v;
   if(!table.has(k))table.set(k,new Set());table.get(k).add(uid);examples.push({ctx:p.request.ctx,start:key(rr[0].before),signals:rr.map(r=>r.signal),uid})}}
 function candidates(req,nearest=false){
  if(!decoder[req.ctx])return {status:"unknown_context",maps:[]};
  let choices=req.signals.map(s=>credible(clusters,s));if(choices.some(x=>!x.length))return {status:"out_of_support",maps:[]};
  if(nearest)choices=choices.map(x=>x.slice(0,1));let results=[ident];
  for(let cc of choices){let next=[];for(let i of cc){let A=maps.get(req.ctx+"|"+i)?.A;if(!A)return {status:"unqualified_operator",maps:[]};for(let p of results){next.push(compose(A,p));if(next.length>MAX_PATHS)return {status:"candidate_bound",maps:[]}}}results=[...new Map(next.map(x=>[JSON.stringify(x),x])).values()]}
  return {status:"ok",maps:results,choices:choices.map(x=>x.length)}
 }
 function predict(req,mode){
  if(!decoder[req.ctx])return {value:null,status:"unknown_context"};
  if(mode==="algebra"||mode==="nearest_algebra"){
   let x=candidates(req,mode==="nearest_algebra");if(!x.maps.length)return {value:null,status:x.status};
   let out=new Set(x.maps.map(A=>decoder[req.ctx].get(key(affine(A,req.start)))));return {value:out.size===1?[...out][0]??null:null,status:out.size===1?"conditional_consensus":"ambiguous_endpoint",candidateMaps:x.maps.length}
  }
  if(mode==="path_table"){
   let cc=req.signals.map(s=>credible(clusters,s));if(cc.some(x=>x.length!==1))return {value:null,status:"ambiguous_or_unknown"};
   let t=table.get([req.ctx,key(req.start),...cc.map(v=>v[0])].join("|"));return {value:t?.size===1?[...t][0]:null,status:t?.size===1?"observed_path":"unseen_path"}
  }
  let e=examples.filter(x=>x.ctx===req.ctx&&x.start===key(req.start)&&x.signals.length===req.signals.length).map(x=>[Math.sqrt(x.signals.reduce((a,s,i)=>a+DIST(s,req.signals[i])**2,0)/x.signals.length),x.uid]).sort((a,b)=>a[0]-b[0]);
  if(!e.length||e[0][0]>CAND_RADIUS)return {value:null,status:"no_near_observed_path"};
  let out=new Set(e.filter(x=>x[0]-e[0][0]<=.15).map(x=>x[1]));return {value:out.size===1?[...out][0]:null,status:"raw_nearest"}
 }
 function equivalentBaseline(a,b,mode){if(!validateEpisode(a)||!validateEpisode(b)||a.source===b.source||a.path.request.sourceID===b.path.request.sourceID)return false;let x=a.path.request,y=b.path.request;if(x.ctx!==y.ctx||x.startId!==y.startId||key(x.start)!==key(y.start))return false;let p=predict(x,mode),q=predict(y,mode);return p.value!==null&&p.value===q.value&&p.value===a.path.endpoint.uid&&q.value===b.path.endpoint.uid}
 function equivalent(a,b){
  if(!validateEpisode(a)||!validateEpisode(b)||a.source===b.source||a.path.request.sourceID===b.path.request.sourceID)return {equivalent:false,status:"invalid_independent_source"};
  let x=a.path.request,y=b.path.request;
  if(x.ctx!==y.ctx||x.startId!==y.startId||key(x.start)!==key(y.start))return {equivalent:false,status:"different_observed_context_or_start"};
  let X=candidates(x),Y=candidates(y);if(!X.maps.length||!Y.maps.length)return {equivalent:false,status:"unavailable_candidates"};
  let all=new Set([...X.maps,...Y.maps].map(z=>JSON.stringify(z)));if(all.size!==1)return {equivalent:false,status:"different_credible_operators"};
  let expected=key(affine(X.maps[0],x.start));
  if(key(a.path.endpoint.coord)!==expected||key(b.path.endpoint.coord)!==expected||a.path.endpoint.uid!==b.path.endpoint.uid)return {equivalent:false,status:"actual_endpoint_conflict"};
  return {equivalent:true,status:"conditional_map_and_actual_endpoint"}
 }
 return {clusters,maps,qualification,predict,equivalent,equivalentBaseline,candidates,seen:(req)=>{let cc=req.signals.map(s=>credible(clusters,s));return cc.every(x=>x.length===1)&&table.has([req.ctx,key(req.start),...cc.map(v=>v[0])].join("|"))}}
}
function actualPair(f,c,u,ops,seed,id,opts={}){let s=source(f,c,u,id),path=s.produce(ops,2,seed,opts);return {source:s,path}}
function evaluate(seed){
 let f=fixture(seed),tr=makePaths(f,seed,"train"),cal=makePaths(f,seed,"cal"),m=learn(f.registry,tr,cal),out={},eq={},examples=[],counter=0;
 function add(name,path,unknown=false){let q=path.path.request,y=path.path.endpoint.uid;
  for(let mode of ["algebra","nearest_algebra","path_table","raw_nearest"]){let z=out[name+"|"+mode]??={cases:0,correct:0,wrong:0,refused:0,unsupported:0},p=m.predict(q,mode);z.cases++;if(p.value===null)z.refused++;else if(unknown){z.unsupported++;if(p.value!==y)z.wrong++}else z[p.value===y?"correct":"wrong"]++}}
 function pair(name,a,b,expected){let q=m.equivalent(a,b);for(let mode of ["algebra","path_table","raw_nearest","nearest_algebra"]){let k=name+"|"+mode,z=eq[k]??={cases:0,accepted:0,refused:0,correct:0,wrong:0};let v=mode==="algebra"?q.equivalent:m.equivalentBaseline(a,b,mode);z.cases++;z[v?"accepted":"refused"]++;z[v===expected?"correct":"wrong"]++}if(examples.length<12)examples.push({name,expected,decision:q,actualA:a.path.endpoint,actualB:b.path.endpoint})}
 for(let c of ["x","y"])for(let u of IDS){let mk=(ops,opts={})=>actualPair(f,c,u,ops,seed+u*701+counter++*19,"test|"+c+"|"+u+"|"+counter,opts);
  for(let p of [["b","a"],["a","b","a"],["swap","a","b"],["a","id","b"]]){let a=mk(p);if(!m.seen(a.path.request))add("unseen_composition",a)}
  let a=mk(["a","a-"]),b=mk(["b","b-"]),i=mk(["id"]);pair("equivalent_inverse_paths",a,b,true);pair("equivalent_identity_alternative",a,i,true);
  let ab=mk(["a","b"]),ba=mk(["b","a"]);pair("order_sensitive",ab,ba,false);add("order_sensitive_prediction",ab);add("order_sensitive_prediction",ba);
  let sw=mk(["swap"]),id=mk(["id"]);pair("role_swap_negative",sw,id,false);
  let amb=mk(["a"],{blends:["b"]});add("ambiguous_signal",amb);pair("ambiguous_vs_a",amb,mk(["a"]),false);
  let unknown=mk(["a"],{outOfSupport:true});add("out_of_support_signal",unknown,true);
  let sameMap=mk(["id"],{blends:["id-alt"]});add("ambiguous_equivalent_operators",sameMap);pair("ambiguous_same_map",sameMap,mk(["id-alt"]),true);
  let other=actualPair(f,c==="x"?"y":"x",u,["id"],seed+counter++,"different-scope|"+counter);pair("different_context",id,other,false);
 }
 // Actual hidden physically different operation sharing EXACT measured raw signal.
 // Query true action b while source sensory cue is exactly rendered as a.
 let alias=[];for(let c of ["x","y"])for(let u of IDS){let id="alias|"+c+"|"+u,k=seed+u*953,aa=actualPair(f,c,u,["a"],k,id+"a"),bb=actualPair(f,c,u,["b"],k,id+"b",{signalOps:["a"]});assert(JSON.stringify(aa.path.request.signals)===JSON.stringify(bb.path.request.signals),"same actual signal");
  add("hidden_indistinguishable_signal",bb,true);let expected=aa.path.endpoint.uid===bb.path.endpoint.uid;let d=m.equivalent(aa,bb);alias.push({sameEndpoint:expected,accepted:d.equivalent,actualA:aa.path.endpoint.uid,actualB:bb.path.endpoint.uid})}
 let aliasEndpoint=[];for(let c of ["x","y"])for(let u of IDS){let id="alias-end|"+c+"|"+u,k=seed+u*177,aa=actualPair(f,c,u,["a"],k,id+"a"),bb=actualPair(f,c,u,["id"],k,id+"id",{signalOps:["a"]});assert(JSON.stringify(aa.path.request.signals)===JSON.stringify(bb.path.request.signals),"same actual signal");let d=m.equivalent(aa,bb);aliasEndpoint.push({sameEndpoint:aa.path.endpoint.uid===bb.path.endpoint.uid,accepted:d.equivalent,actualA:aa.path.endpoint.uid,actualB:bb.path.endpoint.uid});add("hidden_alias_endpoint_coincidence",bb,true)}
 return {seed,aliasEndpoint,trainingSources:tr.length,calibrationSources:cal.length,clusters:m.clusters.length,qualification:m.qualification,rows:out,equivalence:eq,hiddenAlias:alias,examples}
}
function runC9(){return {seeds:QSEEDS,scope:"detached synthetic learned raw sensory cue, no symbolic operator at inference",runs:QSEEDS.map(evaluate)}}
return runC9();