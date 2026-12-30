"""Conservative exact observed-question schema, no answer IDs or source-key labels."""
import role_source_panel as rp
IDENTITY=rp.SCOPE
BADGE=rp.SCOPE+'|badge_color'
QUESTIONS={
 (0,'giver'):('Who gave the note?','What badge color did the giver wear?'),
 (0,'receiver'):('Who received the note?','What badge color did the receiver wear?'),
 (1,'giver'):('Name the sender.','State the sender badge color.'),
 (1,'receiver'):('Name the recipient.','State the recipient badge color.'),
 (2,'giver'):('Identify the giver.','Identify the badge color of the giver.'),
 (2,'receiver'):('Identify the receiver.','Identify the badge color of the receiver.'),
}
def scope(event):
 q=event.prompt.rsplit('. ',1)[-1]
 options=QUESTIONS.get((event.template,event.requested_role))
 if options is None:return None
 if q==options[0]:return IDENTITY
 if q==options[1]:return BADGE
 return None
def receipt(event,occ,LiteralOccurrence):
 s=scope(event)
 if s is None:return None
 rp.req(occ in event.occurrences and event.raw[occ.start:occ.end].decode('utf-8','strict')==occ.literal,'exact observed literal span')
 return LiteralOccurrence(s,event.source_id,event.revision,event.source_id+':'+occ.role+':'+str(occ.start),event.raw,occ.start,occ.end,occ.role,rp.SOURCE_CLASS,occ.literal)
