"""Author-controlled source-disjoint sense panel. Exact predicate surface shared.
Each tuple is (sense, fit 4, cal 2, held 3). The last held clause has deliberately
less lexical overlap. Training labels are external evidence, not generated facts.
"""
from dataclasses import dataclass
from ...hkb.lattice import Field

# The fields are independently declared typed annotations in this controlled
# fixture. Values are not inferred from index or text. The 64-axis schema is
# shared HMCE; absent facets remain unknown.
ITEMS={
'charge':[
('electric',('Technicians charge the battery with a regulated voltage.','Please charge the lithium battery on its dock.','Solar panels charge the power cell during daylight.','The charger can charge the cell at low current.'),
 ('We charge a depleted battery using the charging station.','Connect the cable to charge the power pack.'),
 ('They charge the battery before the experiment.','The outlet can charge the portable power cell.','Before launch they charge the spacecraft accumulator.')),
('legal',('Prosecutors can charge the suspect with fraud.','Police may charge the accused with a criminal offense.','The court can charge a defendant after an indictment.','Investigators want to charge the suspect for theft.'),
 ('The prosecutor plans to charge the defendant for a crime.','Authorities will charge the suspect after the investigation.'),
 ('The magistrate may charge the accused with robbery.','The prosecutors charge the defendant over financial fraud.','After reviewing evidence they charge the alleged offender.')),
('financial',('Hotels charge a booking fee to every guest.','Stores charge customers a price for delivery.','Vendors charge a monthly service fee.','The merchant will charge the invoice to the customer.'),
 ('Online shops charge shipping fees at checkout.','The bank may charge a customer for the transaction.'),
 ('The restaurant will charge a service fee.','The seller can charge an extra delivery price.','They charge a small amount on the receipt.'))],
'draw':[
('art',('Artists draw a portrait with a pencil.','Students draw sketches in an art class.','Illustrators draw a picture on paper.','The painter will draw a charcoal outline.'),
 ('She can draw a pencil sketch of a tree.','The artist will draw an ink portrait.'),
 ('The illustrator will draw a detailed pencil image.','Children draw pictures on white paper.','A designer will draw the silhouette by hand.')),
('pull',('Workers draw the rope through a pulley.','They draw water from a well using a bucket.','The pump can draw liquid along the pipe.','Sailors draw a heavy cable toward the ship.'),
 ('The crew can draw the rope through the opening.','A pump will draw water from the reservoir.'),
 ('They draw the cable through a ring.','The pump can draw water up the narrow pipe.','The team will draw the loaded cart closer.')),
('attract',('Festivals draw a large crowd of visitors.','The exhibition will draw tourists to the museum.','Performers draw an audience with music.','The event can draw attention from the public.'),
 ('Concerts draw crowds of listeners.','The show can draw an audience downtown.'),
 ('The festival may draw a crowd of families.','The concert will draw visitors from across town.','A remarkable discovery can draw widespread interest.'))],
'draft':[
('write',('Lawyers draft a written contract for review.','Editors draft a report before publication.','Staff draft a letter and revise the wording.','Authors draft the manuscript chapter.'),
 ('The secretary will draft a written memo.','Lawyers draft an agreement for the client.'),
 ('The editor will draft a news report.','They draft a contract on the computer.','The committee will draft a proposed resolution.')),
('recruit',('Teams draft players in the annual sports selection.','Clubs draft athletes into the professional league.','The army may draft recruits into service.','Coaches draft talented players from college.'),
 ('The club hopes to draft a young athlete.','Military officials draft eligible recruits.'),
 ('The team will draft new players from college.','The army may draft soldiers for service.','The franchise can draft a promising goalkeeper.')),
('air',('Fans draft cool air through a ventilation duct.','Ventilation systems draft fresh air into the chamber.','The chimney can draft smoke upward through the flue.','Extractors draft air from the room through vents.'),
 ('The fan will draft air through the duct.','The exhaust chimney can draft smoke outside.'),
 ('The vent can draft cool air into the room.','The chimney will draft hot smoke upward.','An extractor may draft fumes out of the enclosure.'))],
'file':[
('archive',('Clerks file documents in the archive cabinet.','Assistants file receipts by date in a folder.','The staff will file records for later retrieval.','Archivists file papers in labeled folders.'),
 ('They file the invoice in the records cabinet.','The clerk can file paper documents alphabetically.'),
 ('The assistant will file receipts in a folder.','Archivists file official records in the cabinet.','The office will file correspondence for safekeeping.')),
('legal',('Lawyers file a lawsuit in the civil court.','Citizens file a complaint with the agency.','The plaintiff may file a petition before a judge.','Attorneys file an appeal against the ruling.'),
 ('They file a legal complaint with the court.','The attorney will file an appeal.'),
 ('The lawyer will file a civil lawsuit.','Citizens can file a formal complaint.','Counsel may file a motion before the tribunal.')),
('abrasion',('Machinists file sharp metal edges with a rasp.','Workers file a steel surface to smooth it.','The jeweler can file a rough metal corner.','A technician will file the burr on the bracket.'),
 ('Use a rasp to file the metal edge.','They file the steel until it is smooth.'),
 ('The worker will file the rough steel edge.','The jeweler must file a small burr with a tool.','A craftsperson will file the protruding flange.'))],
'strike':[
('hit',('Workers strike the nail with a hammer.','The bat can strike a moving ball.','A hammer can strike a ringing bell.','A stone may strike the glass on impact.'),
 ('The hammer will strike the steel plate.','A player can strike the ball with a bat.'),
 ('The tool will strike the nail hard.','A bat may strike the ball during practice.','A falling fragment could strike the pavement.')),
('labour',('Union members strike for better wages.','Workers strike after failed labor negotiations.','Employees may strike during a pay dispute.','The union plans to strike until conditions improve.'),
 ('Factory workers strike over labor contracts.','The employees will strike for higher pay.'),
 ('Workers may strike to demand fair wages.','Union members strike after a labor dispute.','The workforce might strike to protest cuts.')),
('remove',('Editors strike a line from the document.','The lawyer may strike the disputed words from the record.','Reviewers strike a clause from the contract.','The judge can strike testimony from the transcript.'),
 ('The editor will strike the sentence from the draft.','The court can strike a statement from the record.'),
 ('They strike the clause from the agreement.','The judge may strike testimony from the record.','An editor could strike an obsolete paragraph.'))],
'run':[
('motion',('Athletes run along the track during practice.','Children run around the playground on foot.','Athletes run a marathon along city streets.','The athlete will run laps before training.'),
 ('They run along a track in the stadium.','Marathon runners run through the streets.'),
 ('The athletes run laps around the outdoor track.','Children can run across the playground.','She will run uphill before sunrise.')),
('operate',('Engineers run the machine at a steady speed.','Technicians run a computer program on the server.','Operators run equipment through a test cycle.','The lab will run a simulation on the computer.'),
 ('The engineer will run the motor for testing.','They run software on a server.'),
 ('Technicians run the test program on the computer.','The operator will run the machine for an hour.','The lab may run a numerical solver overnight.')),
('manage',('Managers run a company with several employees.','The director will run a business in the city.','Families run small shops for a living.','An administrator can run the organization.'),
 ('They run a company and manage its staff.','The owner will run the retail business.'),
 ('The director will run the company next year.','Families run small businesses in the market.','An executive will run the institution.'))],
}
# Axis properties describe observed typed evidence, not distinct senses as extra axes.
# Four explicit local positions per sense. Same predicate facet may carry multiple
# independent regions with distinct level / barycentric position.
FIELDS={
'electric':((10,12,(.75,.15,.10)),(11,10,(.70,.20,.10)),(14,11,(.65,.25,.10)),(49,17,(.8,.1,.1))),
'legal':((10,36,(.12,.78,.10)),(15,35,(.1,.8,.1)),(58,49,(.1,.75,.15)),(24,27,(.1,.8,.1))),
'financial':((10,53,(.10,.15,.75)),(12,48,(.15,.1,.75)),(57,52,(.1,.2,.7)),(58,30,(.2,.2,.6))),
'art':((10,10,(.76,.14,.10)),(11,11,(.75,.15,.1)),(16,14,(.8,.1,.1)),(62,18,(.7,.2,.1))),
'pull':((10,32,(.18,.72,.10)),(4,26,(.1,.8,.1)),(11,40,(.1,.7,.2)),(14,30,(.1,.8,.1))),
'attract':((10,52,(.10,.18,.72)),(14,52,(.12,.18,.70)),(17,44,(.1,.2,.7)),(51,47,(.15,.1,.75))),
'write':((10,12,(.74,.16,.10)),(11,10,(.8,.1,.1)),(56,15,(.75,.15,.1)),(62,16,(.8,.1,.1))),
'recruit':((10,36,(.12,.76,.12)),(8,38,(.15,.75,.1)),(9,35,(.1,.8,.1)),(58,47,(.1,.8,.1))),
'air':((10,53,(.12,.14,.74)),(11,51,(.1,.15,.75)),(14,49,(.1,.2,.7)),(50,55,(.15,.1,.75))),
'archive':((10,10,(.74,.16,.10)),(2,12,(.7,.2,.1)),(32,18,(.8,.1,.1)),(56,14,(.7,.2,.1))),
'abrasion':((10,52,(.1,.14,.76)),(11,54,(.1,.15,.75)),(12,43,(.1,.1,.8)),(49,48,(.1,.15,.75))),
'hit':((10,11,(.76,.12,.12)),(11,11,(.75,.15,.1)),(14,13,(.8,.1,.1)),(32,14,(.8,.1,.1))),
'labour':((10,35,(.12,.76,.12)),(8,35,(.1,.8,.1)),(51,33,(.1,.8,.1)),(58,39,(.1,.8,.1))),
'remove':((10,54,(.12,.12,.76)),(11,55,(.1,.15,.75)),(32,51,(.1,.2,.7)),(56,44,(.1,.15,.75))),
'motion':((10,11,(.76,.12,.12)),(4,12,(.75,.15,.1)),(8,13,(.8,.1,.1)),(33,14,(.8,.1,.1))),
'operate':((10,33,(.12,.76,.12)),(11,32,(.1,.8,.1)),(49,35,(.1,.8,.1)),(57,42,(.1,.8,.1))),
'manage':((10,53,(.12,.12,.76)),(8,52,(.1,.15,.75)),(51,51,(.1,.2,.7)),(57,44,(.1,.15,.75))),
}
@dataclass(frozen=True)
class Row:
    group:str
    split:str
    predicate:str
    sense:str|None
    text:str
    annotation:Field|None
    @property
    def span(self):
        # Corpus supplies the span; an external observer would supply it live.
        s=' '+self.predicate+' '
        if self.text.count(s)!=1:raise ValueError((self.predicate,self.text))
        a=self.text.index(s)+1
        return a,a+len(self.predicate)

def rows():
    out=[]
    for word,senses in ITEMS.items():
        for j,(sense,fit,cal,held) in enumerate(senses):
            field=Field(tuple(sorted(FIELDS[sense])))
            for split,ss in (('fit',fit),('cal',cal),('held',held)):
                for k,text in enumerate(ss):
                    out.append(Row(f'{word}:{sense}:{split}:{k}',split,word,sense,text,field))
        # Deliberately underspecified, not factual negative. No accepted sense desired.
        for split,ss in (('cal_unknown',(f"They may {word} later.",f"I heard that they {word} sometimes.")),
                         ('held_unknown',(f"Someone will {word} at some point.",f"The word {word} is ambiguous.",f"Do they {word} now or tomorrow?"))):
            for k,t in enumerate(ss):out.append(Row(f'{word}:{split}:{k}',split,word,None,t,None))
    assert len({r.text for r in out})==len(out)
    for r in out:r.span
    return tuple(out)

# Added independent calibration cohorts and completely fresh holdout after
# exploratory Stage6.1 (global gate). No reuse of its held texts as evidence.
EXTRA={
('charge','electric'):('Operators charge a battery pack at a fixed voltage.','A power charger will charge the spare cell.','Plug the power bank in to charge its battery.','The solar array can charge the storage cell.'),
('charge','legal'):('The prosecutor may charge the accused with assault.','The police will charge a criminal suspect with theft.','A district attorney can charge the defendant with misconduct.','They charge the alleged offender with a criminal act.'),
('charge','financial'):('The hotel may charge a customer an additional fee.','Retailers charge delivery costs at checkout.','A merchant can charge a handling fee on the invoice.','The airline will charge passengers for extra baggage.'),
('draw','art'):('The illustrator can draw a portrait in charcoal.','Artists draw sketches of buildings with a pencil.','The student will draw a picture of a flower.','An artist may draw the figure in a sketchbook.'),
('draw','pull'):('The well pump will draw water through the hose.','Sailors draw the rigging cable through a pulley.','The crew will draw the rope toward the dock.','The pump can draw liquid out of the tank.'),
('draw','attract'):('The performance may draw an audience of listeners.','Tourist attractions draw crowds of visitors.','The museum hopes to draw visitors with a new exhibition.','The speaker can draw public attention to the issue.'),
('draft','write'):('The editor can draft a short written letter.','Lawyers draft a preliminary contract for discussion.','An author will draft the article for publication.','The staff may draft a written policy for review.'),
('draft','recruit'):('The coach may draft college players into the league.','An army can draft recruits for military service.','Professional teams draft athletes at the selection event.','The military might draft reservists into active service.'),
('draft','air'):('A duct will draft air from the ventilation fan.','The flue can draft smoke out of the fireplace.','The exhaust fan can draft fresh air through a vent.','The chimney will draft fumes through the flue.'),
('file','archive'):('Clerks file official records in the correct folder.','The archivist will file paper invoices in the cabinet.','Assistants file documents for later retrieval.','Please file the receipt in its labeled folder.'),
('file','legal'):('An attorney can file a court complaint for a client.','The plaintiff will file a formal petition in court.','The lawyer may file a lawsuit against the contractor.','They file an appeal to challenge the judgment.'),
('file','abrasion'):('Use a metal rasp to file the sharp corner.','A mechanic will file the steel bracket until smooth.','The technician may file a burr from the metal edge.','The jeweler can file the rough side of the ring.'),
('strike','hit'):('The hammer can strike a nail into wood.','The player will strike the ball with a bat.','The hammer may strike the metal plate.','A ball could strike the wall after bouncing.'),
('strike','labour'):('Union employees may strike during wage negotiations.','Workers strike after an unresolved labor dispute.','Factory employees may strike for improved pay.','The union may strike after the talks collapse.'),
('strike','remove'):('The editor can strike redundant words from the draft.','A judge may strike a phrase from the court record.','Reviewers strike a disputed clause from the contract.','The lawyer will strike the sentence from the document.'),
('run','motion'):('The athlete will run laps on the training track.','Children run around a field on foot.','The athletes will run along the forest trail.','The athletes may run a race through the park.'),
('run','operate'):('Operators run the machine during a scheduled test.','The programmer can run a simulation on the server.','A technician may run equipment through a test cycle.','They run software on the new computer.'),
('run','manage'):('A director will run the company and manage employees.','The owner can run a small family business.','Managers run a retail company with multiple stores.','The administrator will run the organization next year.'),
}
def fresh_rows():
    out=[]
    for (word,sense),ss in EXTRA.items():
        field=Field(tuple(sorted(FIELDS[sense])))
        for i,text in enumerate(ss):
            p='cal' if i<2 else 'fresh'
            out.append(Row(f'{word}:{sense}:{p}:extra-{i}',p,word,sense,text,field))
    for word in ITEMS:
        for i,t in enumerate((f"The instruction was only to {word} something.",
                              f"Did somebody ask them to {word} it?",
                              f"We cannot tell what they mean by {word} here.",
                              f"They could {word} if needed.")):
            p='cal_unknown' if i<2 else 'fresh_unknown'
            out.append(Row(f'{word}:{p}:extra-{i}',p,word,None,t,None))
    assert not {r.text for r in out}&{r.text for r in rows()}
    assert len({r.text for r in out})==len(out)
    for r in out:r.span
    return tuple(out)
