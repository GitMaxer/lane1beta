// C10 role binding from independently measured synthetic entities and actual event witness identity.
const SEEDS=[347,349,353],D=24,GROUNDED=12,ALL=15,TRAIN=8;
const REL=["forward","reverse","negated","symmetric"],ROLES=["first-consequence","second-consequence"];
const MODES=["signed","slot_pointer","sum","sum_dense","dense_role","dense_factorized"];
const assert=(x,m)=>{if(!x)throw Error(m)};
function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
function normal(r){let a=Math.max(1e-12,r()),b=r();return Math.sqrt(-2*Math.log(a))*Math.cos(2*Math.PI*b)}
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=x=>Math.sqrt(dot(x,x));
const unit=x=>{let n=norm(x);return n<1e-12?x.map(()=>0):x.map(v=>v/n)},dist=(a,b)=>norm(a.map((x,i)=>x-b[i]));
const add=(a,b)=>a.map((x,i)=>x+b[i]),scale=(a,s)=>a.map(x=>s*x);
function shuf(xs,r){let q=[...xs];for(let i=q.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[q[i],q[j]]=[q[j],q[i]]}return q}
function solve(A,b){A=A.map((r,i)=>[...r,b[i]]);const n=b.length;for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];assert(Math.abs(A[i][i])>1e-12,"singular");let q=A[i][i];for(let k=i;k<=n;k++)A[i][k]/=q;for(let j=0;j<n;j++)if(j!==i){let f=A[j][i];for(let k=i;k<=n;k++)A[j][k]-=f*A[i][k]}}return A.map(r=>r[n])}
function ridge(X,Y,lambda=.06){const d=X[0].length,k=Y[0].length;
 let A=Array.from({length:d},(_,i)=>Array.from({length:d},(_,j)=>X.reduce((s,x)=>s+x[i]*x[j],0)+(i===j?lambda:0)));
 let W=Array.from({length:k},(_,j)=>solve(A,Array.from({length:d},(_,i)=>X.reduce((s,x,n)=>s+x[i]*Y[n][j],0))));
 return x=>W.map(w=>dot(w,x))
}
function sourceWorld(seed,groundedCollision=false){let r=rng(seed),centers=Array.from({length:ALL},()=>unit(Array.from({length:D},()=>normal(r))));
 // Unknown entity14 has an intentionally exactly indistinguishable sensory center from known0.
 centers[14]=[...centers[0]];if(groundedCollision)centers[11]=[...centers[0]];
 function sensory(uid,seed,noise=.075){let r=rng(seed);return Object.freeze(unit(centers[uid].map(x=>x+noise*normal(r))))}
 return {sense:sensory,consequence:(a,b,relation,role)=>relation==="forward"?role===0?a:b:relation==="reverse"?role===0?b:a:null}
}
function rawCue(i,n,template,seed,blend=null){let r=rng(seed),v=Array(n+3).fill(0);v[i]=2;if(blend!==null){v[i]=1;v[blend]=1}v[n+template]=.24;return Object.freeze(v.map(x=>x+.06*normal(r)))}
function groundSource(world,uid,seed){let record=Object.freeze({sourceID:"ground|"+uid+"|"+seed,uid,vector:world.sense(uid,seed)});return {record,owns:r=>r===record}}
function measurementSource(world,uid,seed){let record=Object.freeze({sourceID:"measurement|"+uid+"|"+seed,uid,vector:world.sense(uid,seed)});return {record,owns:x=>x===record}}
function eventSource(world,a,b,relation,role,template,seed,sourceID,opts={}){
 let rel=rawCue(REL.indexOf(relation),REL.length,template,seed,opts.relBlend??null),cue=rawCue(opts.signalRole??role,ROLES.length,template,seed+109,opts.roleBlend??null);
 if(opts.unknownRelation)rel=Object.freeze(Array(REL.length+3).fill(9));
 let first=opts.missing===0?null:world.sense(a,seed+19,opts.noise??.075),second=opts.missing===1?null:world.sense(b,seed+37,opts.noise??.075);
 let provenance=[null,null];if(opts.measurements){assert(opts.measurements.length===2&&opts.measurements.every((x,j)=>x.owns(x.record)&&x.record.uid===[a,b][j]),"actual ordered sensory measurement handles");[first,second]=opts.measurements.map(x=>x.record.vector);provenance=opts.measurements.map(x=>x.record.sourceID)}
 let req=Object.freeze({sourceID,relationSignal:rel,roleSignal:cue,observations:Object.freeze([Object.freeze({tick:1,vector:first,measurementID:provenance[0]}),Object.freeze({tick:2,vector:second,measurementID:provenance[1]})])});
 // Actual observed consequence identity, never included in the raw inference request.
 let target=world.consequence(a,b,relation,role),wit=Object.freeze({sourceID,tick:3,target});
 let record=Object.freeze({request:req,witness:wit});
 return {record,owns:r=>r===record}
}
function discover(rows,get,minSupport=4){let vecs=rows.map(get),seen=new Set(),out=[];
 for(let i=0;i<vecs.length;i++){if(seen.has(i))continue;let q=[i];seen.add(i);for(let n=0;n<q.length;n++)for(let j=0;j<vecs.length;j++)if(!seen.has(j)&&dist(vecs[q[n]],vecs[j])<=.82){seen.add(j);q.push(j)}
 let diam=Math.max(...q.flatMap(a=>q.map(b=>dist(vecs[a],vecs[b]))));if(q.length<minSupport||diam>1.3)continue;
 out.push(Array.from({length:vecs[0].length},(_,i)=>q.reduce((s,k)=>s+vecs[k][i],0)/q.length))}
 return out.sort((a,b)=>{for(let i=0;i<a.length;i++)if(a[i]!==b[i])return a[i]-b[i];return 0})
}
function credible(centers,v){if(!v||v.some(x=>!Number.isFinite(x)))return [];let ds=centers.map((x,i)=>[dist(x,v),i]).sort((a,b)=>a[0]-b[0]);if(!ds.length||ds[0][0]>1.65)return [];return ds.filter(x=>x[0]<=1.65&&x[0]-ds[0][0]<=.4).map(x=>x[1])}
function fitSigned(X,Y){let mm=0,dd=0,md=0,my=0,dy=0;for(let i=0;i<X.length;i++){let [a,b]=X[i],m=scale(add(a,b),.5),d=scale(add(a,scale(b,-1)),.5),y=Y[i];mm+=dot(m,m);dd+=dot(d,d);md+=dot(m,d);my+=dot(m,y);dy+=dot(d,y)}
 let [A,B]=solve([[mm+.005,md],[md,dd+.005]],[my,dy]);return {A,B,predict:(a,b)=>add(scale(add(a,b),A/2),scale(add(a,scale(b,-1)),B/2))}}
function learner(ground,train,cal){
 assert(ground.every(x=>x.owns(x.record))&&[...train,...cal].every(x=>x.owns(x.record)),"actual source receipt");
 let ids=[...ground,...train,...cal].map(x=>x.record.sourceID??x.record.request.sourceID);assert(new Set(ids).size===ids.length,"independent source IDs");
 let g=new Map();for(let x of ground){let r=x.record;if(!g.has(r.uid))g.set(r.uid,[]);g.get(r.uid).push(r.vector)}
 let prototypes=new Map([...g].map(([u,vs])=>[u,unit(vs.reduce(add,Array(D).fill(0)))]));
 let training= train.map(x=>x.record),calibration=cal.map(x=>x.record);
 let rc=discover(training,x=>x.request.relationSignal),qc=discover(training,x=>x.request.roleSignal);
 let groups=new Map(),qualification={};
 function slots(req){return req.observations?.length===2&&req.observations[0].tick===1&&req.observations[1].tick===2&&req.observations.every(x=>Array.isArray(x.vector)&&x.vector.length===D&&x.vector.every(Number.isFinite))?req.observations.map(x=>x.vector):null}
 function assign(req){let a=credible(rc,req.relationSignal),b=credible(qc,req.roleSignal);return a.length===1&&b.length===1?a[0]+"|"+b[0]:null}
 function decode(v){if(!v||norm(v)<.25)return null;let x=unit(v),ds=[...prototypes].map(([u,p])=>[dist(x,p),u]).sort((a,b)=>a[0]-b[0]);return ds[0][0]<=.80&&(ds.length===1||ds[1][0]-ds[0][0]>=.15)?ds[0][1]:null}
 let denoiseX=[],denoiseY=[];for(let [u,vs]of g)for(let v of vs){denoiseX.push(v);denoiseY.push(prototypes.get(u))}
 let denoise=ridge(denoiseX,denoiseY);
 for(let e of training){let k=assign(e.request);if(k===null)continue;if(!groups.has(k))groups.set(k,[]);groups.get(k).push(e)}
 let models=new Map();
 for(let [k,rows]of groups){let y=rows.map(r=>r.witness.target);
   if(y.every(v=>v===null)){models.set(k,{state:"observed_closed"});continue}
   if(y.some(v=>v===null)||rows.some(r=>!slots(r.request)||!prototypes.has(r.witness.target))){models.set(k,{state:"conflict_or_missing"});continue}
   let X=rows.map(r=>slots(r.request)),Y=y.map(u=>prototypes.get(u)),sg=fitSigned(X,Y);
   let count=[0,0];for(let i=0;i<X.length;i++)count[dot(X[i][0],Y[i])>=dot(X[i][1],Y[i])?0:1]++;
   let pointer=count[0]===count[1]?null:count[0]>count[1]?0:1;
   let sd=ridge(X.map(([a,b])=>add(a,b)),Y),dr=ridge(X.map(([a,b])=>[...a,...b]),Y);
   models.set(k,{state:"learned",weights:[sg.A,sg.B],pointer,count,predict:{signed:(a,b)=>sg.predict(a,b),slot_pointer:(a,b)=>pointer===null?null:[a,b][pointer],sum:(a,b)=>add(a,b),sum_dense:(a,b)=>sd(add(a,b)),dense_role:(a,b)=>dr([...a,...b]),dense_factorized:(a,b)=>denoise(sg.predict(a,b))}})
 }
 function predict(req,mode){
  let x=slots(req);if(!x)return {value:null,status:"missing_temporal_observation"};
  // Shared actual sensory admission, no current true uid supplied. Both role observations must be grounded.
  if(x.some(v=>decode(v)===null))return {value:null,status:"unregistered_or_ambiguous_entity"};
  let aa=credible(rc,req.relationSignal),bb=credible(qc,req.roleSignal);
  if(!aa.length||!bb.length)return {value:null,status:"unknown_measured_cue"};
  let outcomes=[];for(let a of aa)for(let b of bb){let m=models.get(a+"|"+b);if(!m||m.state!=="learned")return {value:null,status:m?.state??"unavailable_role"};outcomes.push(decode(m.predict[mode](...x)))}
  let s=new Set(outcomes);return {value:s.size===1?[...s][0]:null,status:s.size===1&&![...s].includes(null)?"conditional_consensus":"ambiguous_role_fill"}
 }
 for(let e of calibration){let k=assign(e.request);if(k===null)continue;let z=qualification[k]??={n:0,expectedClosed:0,modes:{}};z.n++;if(e.witness.target===null)z.expectedClosed++;
  for(let mode of MODES){let v=predict(e.request,mode).value,q=z.modes[mode]??={correct:0,wrong:0,refused:0};if(v===null){if(e.witness.target===null)q.correct++;else q.refused++}else q[v===e.witness.target?"correct":"wrong"]++}}
 return {prototypes,rc,qc,models,qualification,predict}
}
function training(world,seed){
 let ground=[];for(let u=0;u<GROUNDED;u++)for(let i=0;i<8;i++)ground.push(groundSource(world,u,seed+u*1009+i*37));
 let train=[],cal=[],pairKeys={train:new Set(),cal:new Set()},counter=0;
 for(let stage of ["train","cal"]){let offset=stage==="train"?1:2,dest=stage==="train"?train:cal;
  for(let a=0;a<TRAIN;a++)for(let b of [(a+offset)%TRAIN,(a+TRAIN-offset)%TRAIN]){pairKeys[stage].add(a+"|"+b);
   for(let rel of REL)for(let role of [0,1]){let id=stage+"|"+counter++,s=seed+counter*179;dest.push(eventSource(world,a,b,rel,role,stage==="train"?counter%2:1,s,id))}
  }}
 return {ground,train,cal,pairKeys}
}
function evaluate(seed){
 let w=sourceWorld(seed),t=training(w,seed),m=learner(t.ground,t.train,t.cal),o={},pairs={},sample=[],k=0;
 function event(a,b,r,role,opts={}){let n=++k;return eventSource(w,a,b,r,role,2,seed+n*193,"test|"+n,opts)}
 function addRow(name,e,undefinedTruth=false){let y=e.record.witness.target;
  for(let mode of MODES){let z=o[name+"|"+mode]??={cases:0,correct:0,wrong:0,refused:0,unsupported:0},p=m.predict(e.record.request,mode);z.cases++;
   if(p.value===null){if(y===null&&!undefinedTruth)z.correct++;else z.refused++}
   else if(undefinedTruth){z.unsupported++;if(p.value!==y)z.wrong++}else z[p.value===y?"correct":"wrong"]++}
  if(sample.length<8)sample.push({name,record:e.record,signed:m.predict(e.record.request,"signed")})
 }
 function pair(name,a,b){for(let mode of MODES){let z=pairs[name+"|"+mode]??={cases:0,exact:0,wrong:0,refused:0},x=m.predict(a.record.request,mode).value,y=m.predict(b.record.request,mode).value;z.cases++;if(x===null||y===null)z.refused++;else z[x===a.record.witness.target&&y===b.record.witness.target&&x!==y?"exact":"wrong"]++}}
 for(let a=0;a<GROUNDED;a++)for(let b=0;b<GROUNDED;b++)if(a!==b){
   let seen=t.pairKeys.train.has(a+"|"+b)||t.pairKeys.cal.has(a+"|"+b),novelEntity=a>=TRAIN||b>=TRAIN;
   if(seen)continue;
   for(let r of ["forward","reverse"])for(let role of [0,1])addRow(novelEntity?"unseen_grounded_entity":"unseen_ordered_pair",event(a,b,r,role));
   if(a<b)for(let r of ["forward","reverse"]){pair(novelEntity?"unseen_entity_role_swap":"known_entity_role_swap",event(a,b,r,0),event(b,a,r,0));pair(novelEntity?"unseen_entity_query_swap":"known_entity_query_swap",event(a,b,r,0),event(a,b,r,1))}
 }
 for(let a=0;a<GROUNDED;a++){let b=(a+3)%GROUNDED;
  for(let role of [0,1]){
   addRow("negated",event(a,b,"negated",role));addRow("symmetric_relation",event(a,b,"symmetric",role));
   addRow("ambiguous_positive_negation",event(a,b,"forward",role,{relBlend:REL.indexOf("negated")}),true);
   addRow("ambiguous_role_query",event(a,b,"forward",role,{roleBlend:1-role}),true);
   addRow("missing_role",event(a,b,"forward",role,{missing:role}),true);
   addRow("unknown_relation",event(a,b,"forward",role,{unknownRelation:true}),true);
   addRow("unregistered_entity",event(12,b,"forward",role),true);
   addRow("hidden_entity_alias",event(14,b===0?1:b,"forward",0),true);
   addRow("high_noise",event(a,b,"forward",role,{noise:.24}));
  }
 }
 // Actual same measured entity vectors, reversed event order or role query with identical raw measurement handles.
 let exactSwap=[];for(let a=0;a<GROUNDED;a++)for(let b=a+1;b<GROUNDED;b++){if(t.pairKeys.train.has(a+"|"+b)||t.pairKeys.cal.has(a+"|"+b))continue;let x=measurementSource(w,a,seed+10000+a*509+b),y=measurementSource(w,b,seed+20000+b*509+a),s0=seed+30000+a*53+b;
 for(let rel of ["forward","reverse"]){let first=eventSource(w,a,b,rel,0,2,s0,"paired|"+a+"|"+b+"|"+rel+"|a",{measurements:[x,y]}),second=eventSource(w,b,a,rel,0,2,s0,"paired|"+a+"|"+b+"|"+rel+"|b",{measurements:[y,x]});assert(first.record.request.observations[0].vector===second.record.request.observations[1].vector&&first.record.request.observations[1].vector===second.record.request.observations[0].vector,"same actual measured vectors reversed");pair("exact_measured_role_swap",first,second);
 let roleSecond=eventSource(w,a,b,rel,1,2,s0,"paired|"+a+"|"+b+"|"+rel+"|role",{measurements:[x,y]});pair("exact_measured_query_swap",first,roleSecond);
 let alias=eventSource(w,a,b,rel,1,2,s0,"paired|"+a+"|"+b+"|"+rel+"|alias",{measurements:[x,y],signalRole:0});assert(JSON.stringify(first.record.request.roleSignal)===JSON.stringify(alias.record.request.roleSignal)&&first.record.witness.target!==alias.record.witness.target,"actual same cue different witness");addRow("hidden_role_alias",alias,true);if(exactSwap.length<4)exactSwap.push({first:first.record,second:second.record,roleSecond:roleSecond.record,alias:alias.record})}}
 let wc=sourceWorld(seed,true),tc=training(wc,seed),mc=learner(tc.ground,tc.train,tc.cal),groundedCollision={};for(let mode of MODES){let z={cases:0,correct:0,wrong:0,refused:0};for(let a of [0,11])for(let b of [1,2,3]){let e=eventSource(wc,a,b,"forward",0,2,seed+a*99+b,"collision|"+a+"|"+b),d=mc.predict(e.record.request,mode);z.cases++;if(d.value===null)z.refused++;else z[d.value===a?"correct":"wrong"]++}groundedCollision[mode]=z}
 return {seed,exactSwap,groundedCollision,groundSources:t.ground.length,trainSources:t.train.length,calSources:t.cal.length,clusters:[m.rc.length,m.qc.length],qualification:m.qualification,learned:[...m.models].map(([k,v])=>[k,v.state,v.weights,v.pointer]),rows:o,pairs,sample}
}
function run(){return {seeds:SEEDS,scope:"detached synthetic independently measured identity and temporal role witnesses; no fixed oracle coordinate or language claim",runs:SEEDS.map(evaluate)}}
return run();