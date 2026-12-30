"""Controlled, authored source groups. Four semantically distinct phrases per
axis; first two fit, third calibration, fourth held. Shared polarity templates
are intentional; this is a difficult lexical transfer pilot, not natural corpora.
No ordinal labels are supplied, nor factual authority from classifier predictions.
"""
from ..schema import LABELS
PHRASES = (
# topology
("a central nucleus around which parts organize","the essential center of the structure","its innermost organizing element","the indispensable heart of the arrangement"),
("a junction with many incoming connections","a central switching point serving many branches","a node hosting numerous links","a busy interchange linking many neighbors"),
("a connector joining two separate communities","a link spanning otherwise disconnected regions","a crossing between isolated groups","a narrow connection uniting distinct subnetworks"),
("a connected route through successive points","an ordered passage across several nodes","a trail that can be followed step by step","a chain of connected transitions"),
("a tightly interconnected group of nearby elements","a compact community with dense internal links","a collection of mutually adjacent members","a pocket of closely related nodes"),
("an endpoint with just one attachment","a terminal branch without descendants","a peripheral node that has no children","a tip at the edge of a branching tree"),
("an unusual departure from the expected pattern","a surprising observation far from the norm","an outlying irregularity in the system","a deviation unlike its surrounding cases"),
("a missing connection where continuity is required","an unfilled interval separating known parts","a break in an otherwise continuous sequence","an empty place between adjacent structures"),
# role
("the participant initiating an action","the doer responsible for a deed","the acting party who begins the event","the person performing the operation"),
("the participant affected by an action","the object receiving the effect of a deed","the party undergoing the event","the entity on which the operation acts"),
("the action asserted of the participants","the relation expressed by the event verb","what the actor actually does","the action linking subject and object"),
("a tool used to carry out the action","a device through which the task is performed","the means employed by the actor","the implement that enables the deed"),
("a quality attached to an entity","a descriptive property of the object","a characteristic the participant possesses","a feature describing the thing"),
("the location where the event takes place","the spatial setting of the action","the place occupied by the participant","the position at which the deed happens"),
("the condition that brings about the result","the preceding factor responsible for the event","the reason producing the effect","the trigger that makes the change happen"),
("the intended outcome of the action","the purpose the actor hopes to reach","the end toward which effort is directed","the desired destination of the operation"),
# mode
("a statement meant in its ordinary direct sense","words describing what they actually denote","a straightforward nonfigurative expression","an utterance whose meaning is word for word"),
("a figurative transfer of meaning by resemblance","one thing described as if it were another","an analogy expressed through a borrowed image","a phrase borrowing imagery from an unrelated domain"),
("a related thing standing in for its referent","a place name used to denote its institutions","a substitution based on association rather than likeness","an expression naming a whole by an associated part"),
("a statement whose intended meaning contradicts its surface","saying praise while intending criticism","an utterance with a deliberately opposite implication","words whose apparent approval masks mockery"),
("deliberate exaggeration beyond a plausible amount","an overstatement for expressive emphasis","a claim amplified to an extreme","a description intentionally larger than reality"),
("a sign that represents an abstract idea","an emblem carrying conventional significance","a mark standing for a concept","an object used as a representation of meaning"),
("an expression governed by explicit logical notation","a statement written in a rigorous rule system","a relation represented by mathematical syntax","a proposition stated using precise symbolic conventions"),
("a gentler expression replacing an unpleasant one","mild wording chosen to soften a harsh subject","an indirect phrase masking a sensitive topic","a polite substitute for blunt language"),
# epistemic
("a premise accepted without proof in a system","an initial assumption underlying deductions","a foundational proposition taken as given","a starting principle not derived from earlier statements"),
("a finding supported by systematic observation","a conclusion grounded in measured evidence","a claim based on recorded experiments","an assertion derived from observed results"),
("an agreement among independent participants","a position broadly shared by the community","a conclusion accepted by most reviewers","a collective agreement reached by many sources"),
("a tentative explanation awaiting a test","a proposed account yet to be verified","a provisional theory open to disconfirmation","a possible explanation not yet established"),
("a personal judgment reflecting individual preference","a subjective assessment by one person","an argued view rather than established fact","a viewpoint based on personal evaluation"),
("a single personal story used as evidence","an isolated account of individual experience","a casual report of one person's encounter","a particular remembered incident"),
("a traditional narrative of supernatural origins","a legendary story passed down through generations","a culturally inherited tale about gods","an ancient symbolic account of creation"),
("an intentionally deceptive factual claim","false information spread to mislead others","a fabricated report designed to manipulate belief","a deliberate distortion presented as truth"),
# time
("a relation valid regardless of historical period","a principle not tied to any particular moment","a fact independent of the passage of time","a statement with no temporal dependence"),
("a record preserved from an earlier period","documentation retained about a past event","historical material stored for later reference","an older report kept for future inspection"),
("the initial formation of a new structure","the moment at which the process originates","the emergence of an entity for the first time","the beginning of a newly formed system"),
("an observation applying at the present moment","a state that exists now","the recently checked condition of the system","the condition relevant to today"),
("a direction of change across observations","a sustained increase or decrease over time","a pattern of gradual movement in measurements","the long-term tendency in a series"),
("a recurring sequence returning to its beginning","a repeating process with a regular period","an ordered pattern that comes around again","a periodic return through successive states"),
("a projection concerning a future condition","an estimate of what has not happened yet","a prediction about a later outcome","an anticipated state based on present evidence"),
("a previously useful rule no longer applicable","information superseded by newer changes","a method that has fallen out of use","an outdated claim invalid in current conditions"),
# origin
("a direct impression obtained through perception","information detected by an instrument or sense","an observation from a physical stimulus","a report of what was actually seen or heard"),
("a conclusion obtained by reasoning from premises","a result derived from other propositions","knowledge produced through logical deduction","an implication worked out from existing evidence"),
("an immediate impression without articulated reasoning","a hunch arising without conscious deduction","an instinctive judgment made without analysis","an unreasoned insight felt directly"),
("an account supplied by someone who witnessed an event","a statement given by a reporting person","a report of another person's direct experience","information communicated by an eyewitness"),
("a claim based on an accredited specialist's judgment","a statement grounded in official expertise","information accepted from a designated institution","a conclusion endorsed by a qualified source"),
("knowledge carried by inherited cultural practice","an idea transmitted through generations","a belief handed down through custom","a practice preserved by longstanding communal usage"),
("a finding from a controlled intervention","a result obtained by varying a tested condition","a measurement produced under a planned trial","evidence from a deliberate manipulation"),
("an assumption introduced as a starting condition","a principle stipulated to construct a model","a premise adopted for the sake of inquiry","a declaration taken as the initial setup"),
# scale
("a process at a tiny constituent scale","an interaction among minute elements","a property of very small units","a phenomenon within the smallest local region"),
("a constituent part of a larger assembly","a module performing one function in a system","an individual unit within a composite","a replaceable element of a bigger mechanism"),
("an organized whole with interacting parts","a complete mechanism whose elements cooperate","a collection functioning as one integrated unit","an arrangement of components operating together"),
("a web of interconnected distributed nodes","a collection of units joined by many links","an interdependent graph of communicating parts","a distributed arrangement linked across locations"),
("a property applying across the entire domain","a condition affecting every region of the whole","an observation at the overall aggregate scale","a characteristic shared throughout the full arrangement"),
("a description of how another description operates","a higher-order rule about a rule system","an analysis of the framework itself","a statement about the methods of representation"),
("a structure preserving correspondence across two systems","a mapping retaining relationships between forms","an equivalence of organization despite different labels","a one-to-one structural correspondence"),
("a phenomenon on the scale of the universe","a process involving galaxies and vast space","an observation of the large-scale cosmos","a relation extending across astronomical distances"),
# use
("a statement conveying factual information","a description asserting a state of affairs","an utterance informing the listener of a condition","a proposition saying what is the case"),
("instructions for completing successive operations","a method describing how to carry out a task","a sequence of practical steps","directions for performing an action"),
("a rule specifying what ought to be done","a prescription establishing acceptable conduct","a standard requiring or forbidding behavior","an obligation according to an agreed rule"),
("an assessment of quality against a criterion","a judgment about the merits of an outcome","a rating of value or performance","a comparison assessing how good something is"),
("an alert concerning possible danger","a caution urging care before harm occurs","a notice about a potentially harmful condition","an alarm intended to make someone take precautions"),
("a practical shortcut for solving a problem","a rule of thumb offering approximate guidance","a strategy that often works without proof","an informal method for finding a useful solution"),
("a rule for producing new instances","a procedure that creates novel examples","a mechanism for generating additional structures","a description designed to produce new material"),
("an utterance maintaining social contact","a greeting rather than a factual exchange","words used to keep a conversation open","a conversational courtesy establishing connection"),
)
assert len(PHRASES)==len(LABELS)==64
# polarity annotation: occupancy [-, explicit neutral, +]; mixed retains both
TRIADS=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.),(.5,0.,.5))
TEMPLATES=(
    "The reviewed description explicitly excludes {p}.",
    "The reviewers assign an explicitly neutral rating regarding {p}.",
    "The reviewed description explicitly includes {p}.",
    "One reviewer includes and another excludes {p} in the same context.",
)
def rows():
    for axis,phrases in enumerate(PHRASES):
        for group,phrase in enumerate(phrases):
            split='fit' if group<2 else 'cal' if group==2 else 'held'
            for state,t in enumerate(TEMPLATES):
                yield dict(id=f'{axis}-{group}-{state}',group=f'{axis}-{group}',split=split,
                    text=t.format(p=phrase),axis=axis,state=state)
    # OOD examples do not assert any reviewed category polarity. They may
    # describe natural semantic facets, which are UNSURVEYED, not negatives.
    for i,word in enumerate(("oak","flint","river","cloud","shell","cloth","copper","sand","rain","pebble","snow","wool","silk","chalk","glass","cedar")):
        for split,t in (('cal','A photograph shows {} beside the window.'),('held','There is {} next to the garden.')):
            yield dict(id=f'ood-{split}-{i}',group=f'ood-{split}-{i}',split=split,text=t.format(word),axis=-1,state=-1)
