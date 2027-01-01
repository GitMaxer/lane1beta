"""Actual HKB palette relation source lifecycle; no native output tokens."""
from dataclasses import dataclass
from hashlib import sha256
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import LABELS,INDEX,SPATIAL_EVENT,SPATIAL_QUERY,Query,encode
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.joint import factual
from ..hkb.relation_example import event
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
PRED='palette-measurement';SCOPE='palette-lab';TIME=7;ROLES=('agent','patient');IDENTITIES=('quartz','obsidian','amber','jade','onyx','sensor');GROUPS=('bench-a','bench-b')
ATTRIBUTE=INDEX['attribute']


def geometry(level):
    if level not in (8,56):raise ValueError('unsupported scoped relative reflectance class')
    return {'attribute':[1.,0.,0.] if level==8 else [0.,0.,1.], 'literal':[0.,0.,1.], 'empirical':[0.,0.,1.]}, {'attribute':level,'literal':63,'empirical':63}

def event_packet(subject,context,level,group,revision=0):
    geom,levels=geometry(level);key=f'{subject}.{context}.palette'
    # Sensor destination is the same in both classes: HKB geometry, not
    # source anchor identity or direct lookup of answer token, carries value.
    return event(key,group,subject,PRED,'sensor',partition='fit',revision=revision,scope=SCOPE,context=context,time=TIME,version=SPATIAL_EVENT,before={},after=geom,before_levels={},after_levels=levels)

def query(subject,context,uncertain=False):
    return encode({'version':SPATIAL_QUERY,'scope':SCOPE,'context':context,'time':TIME,'cue64':[0.]*64,'micro':{},'levels':{},'uncertain':uncertain,'provenance':'authored native transfer diagnostic','orientations':[{'predicate':PRED,'identity':subject,'from_role':ROLES[0],'to_role':ROLES[1],'confidence':1.}]})


def decode_value(levels,relations):
    level=dict(levels).get(ATTRIBUTE);w=dict(relations).get(ATTRIBUTE)
    if level not in (8,56) or w is None:return None
    expected=(1.,0.,0.) if level==8 else (0.,0.,1.)
    if len(w)!=3 or max(abs(a-b) for a,b in zip(w,expected))>1.e-8:return None
    return 'low' if level==8 else 'high'

@dataclass
class PaletteMemory:
    width:int
    interface:object
    @classmethod
    def initial(cls,width):
        owner=KnowledgeBody('palette-fixed-protocol',list(IDENTITIES),{PRED:ROLES})
        for subject,level in (('quartz',56),('obsidian',8)):
            for group in GROUPS:owner.write(event_packet(subject,'visible',level,group))
        memory=HybridMemory.acquire(owner,(PRED,),width=width,seed=18731)
        return cls(width,BodyInterface(memory,owner))
    @property
    def owner(self):return self.interface.owner
    def writes(self,rows):
        ops=[]
        for subject,context,level,revision in rows:
            for group in GROUPS:ops.append(Write(event_packet(subject,context,level,group,revision),revision-1 if revision else None))
        return self.interface.write(tuple(ops))
    def revoke_one(self,subject,context):
        source=f'{subject}.{context}.palette.{GROUPS[0]}';return self.interface.write((Revoke(_receipt(self.owner._active[source][0])),))
    def conflict(self,subject,context,level):
        return self.interface.write((Write(event_packet(subject,context,level,GROUPS[0],1),0),))
    def read(self,subject,context,*,flat=False,uncertain=False):
        packet=query(subject,context,uncertain);frame=self.interface.read(packet);value=None
        if flat:
            f=factual(self.owner,Query.parse(packet));pairs=f.paired.rows
            state=f.evidence.status;levels=tuple((i,l)for i,l,_ in pairs);relations=tuple((i,w)for i,_,w in pairs)
            if state=='observed' and not uncertain and len(f.evidence.groups)>=2:value=decode_value(levels,relations)
            evidence={'status':state,'groups':f.evidence.groups,'pins':f.evidence.pins,'identity':f.evidence.identity,'geometry':'exact_flat_field','epoch':frame.epoch,'generation':frame.generation,'request_sha':frame.request_sha,'value':value}
        else:
            state=frame.factual['status'];g=frame.geometry
            if state=='observed' and not uncertain and len(frame.factual['groups'])>=2 and g['status']=='recovered' and frame.generation is not None and g.get('proof'):
                value=decode_value(g['levels'],g['relations'])
            evidence={'status':state,'groups':frame.factual['groups'],'pins':frame.factual['pins'],'identity':frame.factual['identity'],'geometry':g['status'],'epoch':frame.epoch,'generation':frame.generation,'request_sha':frame.request_sha,'proof':g.get('proof'),'value':value}
        if value is not None and evidence['identity']!='sensor':raise ValueError('unexpected source-attested palette sensor')
        return evidence

ACQUIRE=(('amber','visible',56,0),('jade','visible',8,0),('amber','infrared',8,0),('onyx','visible',56,0))
REVISE=(('amber','visible',8,1),)
