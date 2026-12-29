// C11 reconstructed final reference after transient hosted reset. Synthetic only.
const SEEDS=[419,421,431],D=20,N=16,TRAIN=10,GROUNDED=14,MAX=5;
const KINDS=["tri","quad","pent","negated","symmetric"],MAP={tri:[2,0,1],quad:[1,3,0,2],pent:[4,2,0,3,1],negated:[],symmetric:[]};
const MODES=["pointer","tensor_address","tensor_semantic","dense_matched","set","set_dense","dense_sequence"];
const assert=(x,m)=>{if(!x)throw Error(m)};
function rng(seed){let s=seed>>>0;return()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296}}
function normal(r){return Math.sqrt(-2*Math.log(Math.max(1e-12,r())))*Math.cos(2*Math.PI*r())}
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=x=>Math.sqrt(dot(x,x)),unit=x=>{let n=norm(x);return n<1e-12?x.map(()=>0):x.map(v=>v/n)},dist=(a,b)=>norm(a.map((x,i)=>x-b[i])),add=(a,b)=>a.map((x,i)=>x+b[i]),scale=(a,s)=>a.map(x=>s*x),zero=()=>Array(D).fill(0);
function shuf(xs,r){let q=[...xs];for(let i=q.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[q[i],q[j]]=[q[j],q[i]]}return q}
function solve(A,b){A=A.map((r,i)=>[...r,b[i]]);const n=b.length;for(let i=0;i<n;i++){let p=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];assert(Math.abs(A[i][i])>1e-12,"singular");let q=A[i][i];for(let k=i;k<=n;k++)A[i][k]/=q;for(let j=0;j<n;j++)if(j!==i){let f=A[j][i];for(let k=i;k<=n;k++)A[j][k]-=f*A[i][k]}}return A.map(r=>r[n])}
function ridge(X,Y,lambda=.08){let n=X.length,d=X[0].length,k=Y[0].length;
 if(n<d){let A=X.map((x,i)=>X.map((z,j)=>dot(x,z)+(i===j?lambda:0))),C=Array.from({length:k},(_,j)=>solve(A,Y.map(y=>y[j])));return x=>{let f=X.map(z=>dot(z,x));return C.map(c=>dot(c,f))}}
 let A=Array.from({length:d},(_,i)=>Array.from({length:d},(_,j)=>X.reduce((s,x)=>s+x[i]*x[j],0)+(i===j?lambda:0)));
 let W=Array.from({length:k},(_,j)=>solve(A,Array.from({length:d},(_,i)=>X.reduce((s,x,n)=>s+x[i]*Y[n][j],0))));return x=>W.map(w=>dot(w,x))
}
function world(seed){let r=rng(seed),centers=Array.from({length:N},()=>unit(Array.from({length:D},()=>normal(r))));centers[15]=[...centers[0]];
 return {sense:(uid,seed,noise=.06)=>{let r=rng(seed);return Object.freeze(unit(centers[uid].map(x=>x+noise*normal(r))))}}
}
function cue(i,n,template,seed,blend=null){let r=rng(seed),v=Array(n+3).fill(0);v[i]=2;if(blend!==null){v[i]=1;v[blend]=1}v[n+template]=.24;return Object.freeze(v.map(x=>x+.05*normal(r)))}
function ground(w,u,seed){let record=Object.freeze({sourceID:"g|"+u+"|"+seed,uid:u,vector:w.sense(u,seed)});return {record,owns:x=>x===record}}
function measurement(w,u,seed){let record=Object.freeze({sourceID:"m|"+u+"|"+seed,uid:u,vector:w.sense(u,seed)});return {record,owns:x=>x===record}}
function leaf(w,u,seed,m=null){if(m)assert(m.owns(m.record)&&m.record.uid===u,"actual independent measurement");return {uid:u,vector:m?m.record.vector:w.sense(u,seed),measurementID:m?m.record.sourceID:null}}
function tree(kind,slots){return {kind,slots}}
function actualSource(spec,roles,template,seed,sourceID,opts={}){
 let count=0,eventRefs=new Map();
 function reserve(x,depth=0){assert(depth<=3,"bounded actual event tree");if(Object.hasOwn(x,"uid")||eventRefs.has(x))return;eventRefs.set(x,sourceID+"|node"+count++);for(let v of x.slots)reserve(v,depth+1)}reserve(spec);count=0;
 function observe(x,depth=0){assert(depth<=3,"bounded nesting");if(Object.hasOwn(x,"uid"))return Object.freeze({type:"entity",vector:x.vector,measurementID:x.measurementID});
  let ref=eventRefs.get(x),kindSignal=cue(KINDS.indexOf(x.kind),KINDS.length,template,seed+(++count)*907);
  let slots=x.slots.map((v,i)=>Object.freeze({tick:i+1,value:opts.missing?.has(ref+"|"+i)?null:observe(v,depth+1)}));
  return Object.freeze({type:"event",ref,arity:slots.length,kindSignal,slots:Object.freeze(slots)})
 }
 const root=observe(spec),signals=roles.map((r,i)=>cue(opts.signalRoles?.[i]??r,MAX,template,seed+10000+i*127,opts.blends?.[i]??null));
 let target=spec;for(let r of roles){if(Object.hasOwn(target,"uid")){target=null;break}let j=MAP[target.kind][r];if(j===undefined){target=null;break}target=target.slots[j]}
 let witness=Object.freeze({sourceID,target:target===null?null:Object.hasOwn(target,"uid")?"entity:"+target.uid:"event:"+eventRefs.get(target)});
 let request=Object.freeze({sourceID,root,roleSignals:Object.freeze(signals)}),record=Object.freeze({request,witness});
 return {record,owns:x=>x===record}
}
function discover(vectors){let seen=new Set(),out=[];assert(vectors.length<=1200,"bounded raw cue observations");
 for(let i=0;i<vectors.length;i++){if(seen.has(i))continue;let q=[i];seen.add(i);for(let n=0;n<q.length;n++)for(let j=0;j<vectors.length;j++)if(!seen.has(j)&&dist(vectors[q[n]],vectors[j])<=.75){seen.add(j);q.push(j)}
 let diam=Math.max(...q.flatMap(a=>q.map(b=>dist(vectors[a],vectors[b]))));if(q.length<4||diam>1.25)continue;
 out.push(Array.from({length:vectors[0].length},(_,i)=>q.reduce((s,k)=>s+vectors[k][i],0)/q.length))}
 return out.sort((a,b)=>{for(let i=0;i<a.length;i++)if(a[i]!==b[i])return a[i]-b[i];return 0})
}
function credible(centers,v){let a=centers.map((x,i)=>[dist(x,v),i]).sort((a,b)=>a[0]-b[0]);if(!a.length||a[0][0]>.75)return [];return a.filter(x=>x[0]<=1.65&&x[0]-a[0][0]<=.4).map(x=>x[1])}
function fitWeights(X,Y){let A=Array.from({length:MAX},(_,i)=>Array.from({length:MAX},(_,j)=>X.reduce((s,v)=>s+dot(v[i],v[j]),0)+(i===j?.002:0))),b=Array.from({length:MAX},(_,i)=>X.reduce((s,v,k)=>s+dot(v[i],Y[k]),0));return solve(A,b)}
function mix(X,w){return X.reduce((s,x,i)=>add(s,scale(x,w[i])),zero())}
function learn(grounding,train,cal){
 assert([...grounding,...train,...cal].every(x=>x.owns(x.record)),"actual source receipt");
 let all=[...grounding,...train,...cal].map(x=>x.record.sourceID??x.record.request.sourceID);assert(new Set(all).size===all.length,"separate actual source ids");
 let g=new Map();for(let x of grounding){let r=x.record;if(!g.has(r.uid))g.set(r.uid,[]);g.get(r.uid).push(r.vector)}
 let prototypes=new Map([...g].map(([u,vs])=>[u,unit(vs.reduce(add,zero()))]));
 function entity(v){let ds=[...prototypes].map(([u,p])=>[dist(unit(v),p),u]).sort((a,b)=>a[0]-b[0]);return ds[0][0]<=.80&&ds[1][0]-ds[0][0]>=.15?"entity:"+ds[0][1]:null}
 let tr=train.map(x=>x.record),cv=cal.map(x=>x.record),kc=discover(tr.map(x=>x.request.root.kindSignal)),rc=discover(tr.map(x=>x.request.roleSignals[0]));
 let denoiseX=[],denoiseY=[];for(let [u,vs]of g)for(let v of vs){denoiseX.push(v);denoiseY.push(prototypes.get(u))}
 let denoise=ridge(denoiseX,denoiseY);
 function vector(v){if(v===null)return null;if(v.type==="entity")return v.vector;
  let a=zero();for(let [i,s]of v.slots.entries()){let x=vector(s.value);if(x)a=add(a,scale(x,1+i*.17))}return norm(a)<.1?null:unit(a)}
 function ref(v){return v===null?null:v.type==="entity"?entity(v.vector):"event:"+v.ref}
 function slots(node){if(node.type!=="event"||node.arity<3||node.arity>5||node.slots.length!==node.arity||node.slots.some((x,i)=>x.tick!==i+1))return null;return node.slots.map(x=>x.value)}
 function candidateVectors(node,matched=false){let s=slots(node);if(!s)return null;return s.map(v=>{let x=vector(v);return x&&matched?unit(denoise(x)):x})}
 function padded(v){return Array.from({length:MAX},(_,i)=>v[i]??zero())}
 function classify(req){let a=credible(kc,req.root.kindSignal),b=credible(rc,req.roleSignals[0]);return a.length===1&&b.length===1?a[0]+"|"+b[0]+"|"+req.root.arity:null}
 let groups=new Map();for(let r of tr){let k=classify(r.request);if(k!==null){if(!groups.has(k))groups.set(k,[]);groups.get(k).push(r)}}
 let models=new Map();
 for(let [k,rows]of groups){let y=rows.map(r=>r.witness.target);
   if(y.every(z=>z===null)){models.set(k,{state:"closed"});continue}
   if(y.some(z=>z===null)){models.set(k,{state:"conflict"});continue}
   let candidates=rows.map(r=>slots(r.request.root).map(ref)),indices=candidates.map((q,i)=>q.reduce((a,x,j)=>x===y[i]?[...a,j]:a,[]));
   let use=rows.map((r,i)=>indices[i].length===1?i:-1).filter(i=>i>=0);if(use.length<4){models.set(k,{state:"unavailable"});continue}
   let counts=Array(MAX).fill(0);for(let i of use)counts[indices[i][0]]++;
   let pointer=counts.filter(x=>x>0).length===1?counts.indexOf(use.length):null;
   let X=use.map(i=>padded(candidateVectors(rows[i].request.root))),Y=use.map(i=>X[use.indexOf(i)][indices[i][0]]),Xm=use.map(i=>padded(candidateVectors(rows[i].request.root,true))),Ym=use.map(i=>Xm[use.indexOf(i)][indices[i][0]]);
   let w=fitWeights(X,Y),wm=fitWeights(Xm,Ym),dense=ridge(X.map(x=>x.flat()),Y),bag=ridge(X.map(x=>mix(x,Array(MAX).fill(1))),Y);
   models.set(k,{state:"learned",pointer,counts,w,wm,dense,bag})
 }
 function chooseSlot(node,k,role,mode){
  let s=slots(node),a=models.get(k+"|"+role+"|"+node.arity);if(!s||!a||a.state!=="learned")return {index:null,status:a?.state??"unavailable"};
  if(mode==="pointer"||mode==="tensor_address"){
   let j=a.pointer;if(mode==="tensor_address"){let w=a.w.map((v,i)=>[v,i]).sort((x,y)=>y[0]-x[0]);j=w[0][0]>.6&&w[0][0]-w[1][0]>.35?w[0][1]:null}
   return {index:j!==null&&j<s.length&&s[j]!==null&&ref(s[j])!==null?j:null,status:"address"}
  }
  let matched=mode==="dense_matched",V=candidateVectors(node,matched);if(!V)return {index:null,status:"bad_node"};
  let weights=matched?a.wm:a.w;
  if((mode==="tensor_semantic"||matched)&&V.some((x,j)=>!x&&Math.abs(weights[j])>.20))return {index:null,status:"missing_weighted_slot"};
  if((mode==="dense_sequence"||mode==="set_dense"||mode==="set")&&V.some(x=>x===null))return {index:null,status:"missing_observation"};
  let X=padded(V),y=mode==="tensor_semantic"||matched?mix(X,weights):mode==="dense_sequence"?a.dense(X.flat()):mode==="set_dense"?a.bag(mix(X,Array(MAX).fill(1))):mix(X,Array(MAX).fill(1));
  if(norm(y)<.15)return {index:null,status:"weak_vector"};let score=V.map((x,j)=>x&&ref(s[j])!==null?[dist(unit(x),unit(y)),j]:null).filter(Boolean).sort((a,b)=>a[0]-b[0]);
  if(!score.length||score[0][0]>.85)return {index:null,status:"unregistered_vector"};
  let tied=score.filter(x=>x[0]-score[0][0]<.10);let refs=new Set(tied.map(x=>ref(s[x[1]])));if(refs.size!==1)return {index:null,status:"referent_collision"};
  if(tied.length>1&&s[tied[0][1]].type==="event")return {index:null,status:"event_slot_ambiguity"};
  return {index:score[0][1],status:"semantic_vector"}
 }
 function step(node,signal,mode){if(!node||node.type!=="event")return null;
  let k=credible(kc,node.kindSignal),r=credible(rc,signal);if(!k.length||!r.length)return null;
  let selected=[];for(let a of k)for(let b of r){let q=chooseSlot(node,a,b,mode);if(q.index===null)return null;selected.push(node.slots[q.index].value)}
  let refs=new Set(selected.map(ref));if(refs.size!==1||refs.has(null))return null;
  return selected[0]
 }
 function predict(req,mode){let current=req.root;for(let s of req.roleSignals){current=step(current,s,mode);if(current===null)return {value:null,status:"unavailable_or_ambiguous"}}return {value:ref(current),status:"conditional_role_binding"}}
 function completeRoles(node,mode){
  if(!node||node.type!=="event")return null;
  let k=credible(kc,node.kindSignal);if(k.length!==1)return null;
  let out=[];for(let i=0;i<rc.length;i++){let v=models.get(k[0]+"|"+i+"|"+node.arity);if(!v)return null;if(v.state==="closed")continue;if(v.state!=="learned")return null;let x=step(node,rc[i],mode);if(!x)return null;out.push([i,x])}return out
 }
 function inverse(node,target,mode){let roles=completeRoles(node,mode);if(!roles)return null;let cand=roles.filter(([i,x])=>ref(x)===target).map(([i,x])=>i);return cand.length===1?cand[0]:null}
 function inversePath(node,target,mode,maxDepth=3){let cand=[],unknown=false;function visit(n,path){if(path.length>=maxDepth||!n||n.type!=="event")return;let roles=completeRoles(n,mode);if(!roles){unknown=true;return}for(let [i,x]of roles){let p=[...path,i];if(ref(x)===target)cand.push(p);if(x.type==="event")visit(x,p)}}visit(node,[]);return !unknown&&cand.length===1?cand[0]:null}
 let qualification={};for(let e of cv){let k=classify(e.request),z=qualification[k]??={n:0,modes:{}};z.n++;for(let mode of MODES){let v=predict(e.request,mode).value,q=z.modes[mode]??={correct:0,wrong:0,refused:0};if(v===e.witness.target)q.correct++;else if(v===null)q.refused++;else q.wrong++}}
 return {kc,rc,models,qualification,prototypes,predict,inverse,inversePath,roleCluster:s=>credible(rc,s),vector,ref}
}
function buildTraining(w,seed){
 let grounding=[];for(let u=0;u<GROUNDED;u++)for(let i=0;i<8;i++)grounding.push(ground(w,u,seed+u*1009+i*37));
 let train=[],cal=[],counter=0,keys=new Set();function specKey(spec){return JSON.stringify([spec.kind,spec.slots.map(x=>Object.hasOwn(x,"uid")?x.uid:specKey(x))])}
 for(let stage of ["train","cal"]){let dest=stage==="train"?train:cal;
  for(let kind of KINDS){let n=MAP[kind].length||3;for(let t=0;t<(stage==="train"?10:4);t++){
   let rr=rng(seed+counter*179+(stage==="cal"?25000:0)),ids=shuf(Array.from({length:TRAIN},(_,i)=>i),rr),ss=ids.slice(0,n).map((u,i)=>leaf(w,u,seed+counter*819+i*31));
   if(t%3===0)ss[n-1]=tree("tri",ids.slice(n,n+3).map((u,i)=>leaf(w,u,seed+counter*997+i*43)));
   let spec=tree(kind,ss);keys.add(specKey(spec));for(let r=0;r<MAX;r++){let id=stage+"|"+counter++,src=actualSource(spec,[r],stage==="train"?counter%2:1,seed+counter*311,id);dest.push(src)}
  }}
 }
 return {grounding,train,cal,keys,specKey}
}
function evaluate(seed){
 let w=world(seed),t=buildTraining(w,seed),m=learn(t.grounding,t.train,t.cal),o={},pairs={},sample=[],k=0,excludedKnown=0;
 const source=(spec,roles,opts={})=>{let n=++k;return actualSource(spec,roles,2,seed+n*193,"test|"+n,opts)};
 function addRow(name,e,unsupported=false){let target=e.record.witness.target;for(let mode of MODES){let z=o[name+"|"+mode]??={cases:0,correct:0,wrong:0,refused:0,unsupported:0},p=m.predict(e.record.request,mode);z.cases++;
   if(unsupported){if(p.value===null)z.refused++;else{z.unsupported++;if(p.value!==target)z.wrong++}}
   else if(p.value===target)z.correct++;else if(p.value===null)z.refused++;else z.wrong++}
  if(sample.length<8)sample.push({name,record:e.record,pointer:m.predict(e.record.request,"pointer")})
 }
 function reverseRow(name,e,ambiguous=false){let target=e.record.witness.target,role=m.roleCluster(e.record.request.roleSignals[0]);assert(role.length===1,"actual measured inverse query cluster");
  for(let mode of MODES){let z=o[name+"|"+mode]??={cases:0,correct:0,wrong:0,refused:0,unsupported:0},p=m.inverse(e.record.request.root,target,mode);z.cases++;
    if(ambiguous){if(p===null)z.refused++;else z.unsupported++}else if(p===role[0])z.correct++;else if(p===null)z.refused++;else z.wrong++}}
 function reverseNested(name,e,ambiguous=false){let target=e.record.witness.target,expected=e.record.request.roleSignals.map(s=>m.roleCluster(s));assert(expected.every(x=>x.length===1),"actual measured reverse path cues");for(let mode of MODES){let z=o[name+"|"+mode]??={cases:0,correct:0,wrong:0,refused:0,unsupported:0},p=m.inversePath(e.record.request.root,target,mode);z.cases++;if(ambiguous){if(p===null)z.refused++;else z.unsupported++}else if(p===null)z.refused++;else z[JSON.stringify(p)===JSON.stringify(expected.map(x=>x[0]))?"correct":"wrong"]++}}
 function roleSwap(name,a,b){for(let mode of MODES){let z=pairs[name+"|"+mode]??={cases:0,exact:0,wrong:0,refused:0},x=m.predict(a.record.request,mode).value,y=m.predict(b.record.request,mode).value;z.cases++;if(x===null||y===null)z.refused++;else z[x===a.record.witness.target&&y===b.record.witness.target&&x!==y?"exact":"wrong"]++}}
 for(let kind of ["tri","quad","pent"]){let n=MAP[kind].length;for(let i=0;i<18;i++){
  let rr=rng(seed+10007+i*337+n),pool=i<9?Array.from({length:TRAIN},(_,j)=>j):[10,11,12,13,0,1,2,3],ids=shuf(pool,rr).slice(0,n);
  if(i>=9&&!ids.some(u=>u>=TRAIN))ids[0]=10+(i%4);assert(new Set(ids).size===ids.length,"unique observed root entities");
  let ss=ids.map((u,j)=>{let ms=measurement(w,u,seed+20000+i*701+j*59+n);return leaf(w,u,0,ms)}),spec=tree(kind,ss);
  if(i<9&&t.keys.has(t.specKey(spec))){excludedKnown++;continue}
  for(let invalidRole=n;invalidRole<MAX;invalidRole++)addRow("out_of_arity_role",source(spec,[invalidRole]));
  for(let role=0;role<n;role++){let e=source(spec,[role]);addRow(i<9?"novel_known_combo":"unseen_grounded_entity",e);reverseRow("reversible_role_binding",e)}
  let a=source(spec,[0]),sw=[...ss],p=MAP[kind][0],q=MAP[kind][1];[sw[p],sw[q]]=[sw[q],sw[p]];let b=source(tree(kind,sw),[0]);roleSwap("same_measured_role_swap",a,b);
  let partial=source(spec,[0],{missing:new Set(["test|"+(k+1)+"|node0|"+q])});addRow("partial_other_role_observed",partial);reverseRow("partial_inverse_unknown_other_role",partial,true);
  let missing=source(spec,[0],{missing:new Set(["test|"+(k+1)+"|node0|"+p])});addRow("partial_target_role_missing",missing,true);
  let du=[...ss];du[q]=du[p];let repeated=source(tree(kind,du),[0]);reverseRow("repeated_referent_inverse_ambiguous",repeated,true);
  let unused=Array.from({length:GROUNDED},(_,j)=>j).filter(j=>!ids.includes(j)),leafs=unused.slice(0,3).map((u,j)=>leaf(w,u,seed+40000+i*101+j));let child=tree("tri",leafs),nest=[...ss];nest[p]=child;let root=tree(kind,nest);
  let nested=source(root,[0]);addRow("nested_event_identity",nested);reverseNested("nested_event_inverse",nested);
  for(let r=0;r<3;r++){let e=source(root,[0,r]);addRow("unseen_nested_role_path",e);reverseNested("unseen_nested_inverse",e)}
  let deepChildSlots=unused.slice(3,7).map((u,j)=>leaf(w,u,seed+43000+i*107+j));deepChildSlots[MAP.quad[0]]=child;let deepOuter=[...ss];deepOuter[p]=tree("quad",deepChildSlots);let deep=source(tree(kind,deepOuter),[0,0,1]);addRow("unseen_depth_three_path",deep);reverseNested("unseen_depth_three_inverse",deep);
  let repeatNested=[...nest];repeatNested[q]=tree("tri",leafs);let repeatedDeep=source(tree(kind,repeatNested),[0,0]);reverseNested("nested_referent_inverse_ambiguous",repeatedDeep,true);
  let shared=child.slots,child2=tree("tri",shared),col=[...ss];col[p]=child;col[q]=child2;
  let collided=source(tree(kind,col),[0]);addRow("nested_structural_collision",collided);reverseNested("nested_structural_collision_inverse",collided);
  let absentChild=source(root,[0],{missing:new Set(["test|"+(k+1)+"|node0|"+p])});addRow("partial_nested_referent_missing",absentChild,true);
  let partialNested=source(root,[0,0],{missing:new Set(["test|"+(k+1)+"|node0|"+q])});addRow("partial_nested_other_role_observed",partialNested);reverseNested("partial_nested_inverse_unknown",partialNested,true);
  let negChild=tree("negated",shared),ne=[...ss];ne[p]=negChild;addRow("nested_negation",source(tree(kind,ne),[0,0]));
  addRow("ambiguous_role_signal",source(spec,[0],{blends:[1]}),true);
  addRow("hidden_role_signal_alias",source(spec,[1],{signalRoles:[0]}),true);
 }}
 for(let i=0;i<18;i++){let ss=[0,1,2].map((u,j)=>leaf(w,u,seed+50000+i*99+j));for(let kind of ["negated","symmetric"])addRow(kind,source(tree(kind,ss),[0]));let h=[leaf(w,14,seed+60000+i),ss[1],ss[2]];addRow("unregistered_entity",source(tree("tri",h),[1]),true);let a=[leaf(w,15,seed+70000+i),ss[1],ss[2]];addRow("hidden_entity_alias",source(tree("tri",a),[1]),true)}
 return {seed,excludedKnown,groundSources:t.grounding.length,trainSources:t.train.length,calSources:t.cal.length,clusters:[m.kc.length,m.rc.length],qualification:m.qualification,models:[...m.models].map(([k,v])=>[k,v.state,v.pointer,v.w,v.wm]),storage:{pointerSlots:[...m.models.values()].filter(v=>v.state==="learned").length,tensorCoefficients:[...m.models.values()].filter(v=>v.state==="learned").length*MAX,denseMatchedCoefficients:[...m.models.values()].filter(v=>v.state==="learned").length*MAX,commonDenoiserCoefficients:D*D,fullDenseCoefficients:[...m.models.values()].filter(v=>v.state==="learned").length*MAX*D*D},rows:o,pairs,sample}
}
function run(){return {seeds:SEEDS,scope:"detached synthetic observable temporal slot schemas, actual nested source event identities; no native/free language",runs:SEEDS.map(evaluate)}}
return run();