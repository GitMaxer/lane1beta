"""Transparent JSON row-group transport; byte-exact canonical reconstruction.
All fragments ordinary valid JSON (not compressed); deterministic manifest
holds ordered tree paths, per-fragment SHA/size and original SHA/size.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,re
LIMIT=400_000;INLINE=2048;NAME=re.compile(r'part_[0-9]{5}\.json\Z')
def require(c,m):
    if not c:raise ValueError(m)
def raw(x):return (json.dumps(x,indent=2,ensure_ascii=True,allow_nan=False)+'\n').encode('utf-8')
def h(b):return sha256(b).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def split(path,out=None):
    path=Path(path);source=path.read_bytes();data=json.loads(source);require(raw(data)==source,'original not canonical indent=2 JSON; refusing non-byte-exact transport');out=Path(out)if out else path.with_suffix('.parts');out.mkdir(parents=False,exist_ok=False);parts=[]
    def emit(wrapper):
        b=raw(wrapper);require(len(b)<=LIMIT,'individual row group exceeds cap');name=f'part_{len(parts)+1:05d}.json';(out/name).write_bytes(b);parts.append(dict(file=name,bytes=len(b),sha256=h(b)));return name
    def node(v,path):
        n=len(raw(v))
        if n<=INLINE:return dict(inline=v)
        q=dict(kind='value',path=path,data=v)
        if len(raw(q))<=LIMIT:return dict(value=emit(q))
        if type(v)is dict:return dict(mapping=[[k,node(z,path+[k])]for k,z in v.items()])
        if type(v)is list:
            entries=[];i=0
            while i<len(v):
                start=i;group=[];size=0
                # Conservative per-row estimate avoids quadratic repeated
                # serialization for long arrays; final wrapper checked.
                while i<len(v):
                    row_bytes=len(raw(v[i]))+64
                    if group and size+row_bytes>LIMIT-16384:break
                    if not group and len(raw(dict(kind='rows',path=path,start=i,data=[v[i]])))>LIMIT:break
                    group.append(v[i]);size+=row_bytes;i+=1
                if group:
                    wrapper=dict(kind='rows',path=path,start=start,data=group)
                    while len(raw(wrapper))>LIMIT and len(group)>1:
                        i-=1;group.pop();wrapper['data']=group
                    require(len(raw(wrapper))<=LIMIT,'single row too large after splitting');entries.append(dict(rows=emit(wrapper),start=start,count=len(group)))
                else:entries.append(dict(item=node(v[i],path+[i]),index=i));i+=1
            return dict(sequence=entries,count=len(v))
        raise ValueError('oversized scalar cannot be split as valid row groups')
    tree=node(data,[]);m=dict(format='canonical-json-row-groups-v1',original=path.name,bytes=len(source),sha256=h(source),serializer='json.dumps(indent=2,ensure_ascii=True,allow_nan=False)+newline',max_part_bytes=LIMIT,parts=parts,tree=tree);b=raw(m);require(len(b)<=LIMIT,'manifest cap');(out/'manifest.json').write_bytes(b);rebuilt=verify(out/'manifest.json');require(rebuilt==source,'byte-exact reconstruction mismatch');return m

def verify(manifest,output=None):
    path=Path(manifest);m=read(path);require(m['format']=='canonical-json-row-groups-v1'and m['max_part_bytes']==LIMIT,'unknown row format');decl={x['file']:x for x in m['parts']};require(len(decl)==len(m['parts']),'duplicate declared fragment');used=set()
    def part(name,path,kind,start=None):
        require(type(name)is str and NAME.fullmatch(name)and name in decl and name not in used,'invalid or duplicate fragment reference');p=path_dir/name;b=p.read_bytes();d=decl[name];require(len(b)==d['bytes']<=LIMIT and h(b)==d['sha256'],'fragment byte/hash mismatch');x=json.loads(b);require(x['kind']==kind and x['path']==path and (kind!='rows'or x['start']==start),'fragment path/start mismatch');used.add(name);return x['data']
    path_dir=path.parent
    def node(n,p):
        if 'inline'in n:return n['inline']
        if 'value'in n:return part(n['value'],p,'value')
        if 'mapping'in n:
            out={}
            for k,v in n['mapping']:require(k not in out,'duplicate mapping key');out[k]=node(v,p+[k])
            return out
        if 'sequence'in n:
            out=[]
            for g in n['sequence']:
                if 'rows'in g:
                    require(g['start']==len(out),'noncontiguous row group');z=part(g['rows'],p,'rows',g['start']);require(type(z)is list and len(z)==g['count'],'row group size');out.extend(z)
                else:require(g['index']==len(out),'noncontiguous item');out.append(node(g['item'],p+[g['index']]))
            require(len(out)==n['count'],'sequence length mismatch');return out
        raise ValueError('unknown tree node')
    source=raw(node(m['tree'],[]));require(used==set(decl)and len(source)==m['bytes']and h(source)==m['sha256'],'complete original byte/hash mismatch')
    if output is not None:Path(output).write_bytes(source)
    return source

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True);a=sub.add_parser('split');a.add_argument('original');a.add_argument('--out');b=sub.add_parser('verify');b.add_argument('manifest');b.add_argument('--output');x=p.parse_args()
    if x.cmd=='split':m=split(x.original,x.out);print(m['original'],m['bytes'],m['sha256'],len(m['parts']),'valid row groups')
    else:b=verify(x.manifest,x.output);print(len(b),h(b),'byte-exact verified')
if __name__=='__main__':main()
