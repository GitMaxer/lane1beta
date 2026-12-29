"""Detached two-view occurrence projection."""
from occurrence import reverse,digest

def typed_view(receipt):
 b=bytes.fromhex(receipt['source_hex']);spans=receipt['spans'];bad=set()
 for i,a in enumerate(spans):
  if not a['eligible']:bad.add(i)
  for j in range(i+1,len(spans)):
   z=spans[j]
   if z['start']>=a['end']:break
   if a['start']<z['end'] and z['start']<a['end']:bad.update((i,j))
 out=bytearray();l=0;edits=[]
 for i,s in enumerate(spans):
  if i in bad:continue
  out.extend(b[l:s['start']]);a=len(out);label=s['role'].encode('utf-8');out.extend(label)
  edits.append(dict(canonical_start=a,canonical_end=len(out),source_hex=s['source_hex'],canonical_hex=label.hex(),occurrence=[s['start'],s['end']]))
  l=s['end']
 out.extend(b[l:]);assert reverse(bytes(out),edits)==b
 text=bytes(out).decode('utf-8','strict')
 assert text.startswith(' ')
 return dict(schema=text[1:],schema_sha=digest(bytes(out)),edits=edits,deferred_indices=sorted(bad),source_sha=receipt['source_sha'])
