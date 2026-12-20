# ZIWAGO
*Building a digital organism that learns throughout its lifetime*

**Continual learning　·　Spiking neural networks　·　Computational neuroscience**

> How does a moment of experience become knowledge that a machine can use months later, in a situation it has never encountered?

Ziwago is an experimental AI architecture built to investigate that question. Our long-term goal is a system that learns through interaction, revises its understanding when corrected, and carries what it has learned into new tasks.

Imagine an AI research assistant that learns about a change in a lab protocol. Months and hundreds of conversations later, it can apply the change to a new experiment, explain why the procedure changed, and recognize when the original procedure still applies. That is the kind of learning we want to make possible.

## The idea behind a digital organism

We call Ziwago a **digital organism** because its systems for perception, memory, learning, and language share a continuous history. As its neural circuits process one sentence, their activity changes the conditions under which they will interpret the next.

Our central hypothesis is that the ability to use knowledge depends both on what neural connections have learned and on the state of the network when that knowledge is needed. Ziwago lets us vary those two factors independently and observe their effects on behavior.

```text
                  Memory of past events
                            ↓
  New input ──────→ Spiking regions ─────→ NeuroMesh ─────→ Language decoder
       ↑                    ↑                  ↑                    │
       │                    └─ Internal state ─┘                    │
       └──────────── The system hears its own words ────────────────┘
```

Specialized regions communicate through brief pulses of simulated neural activity called **spikes**. A recurrent network we call **NeuroMesh** combines signals from these regions over time. Simulated neuromodulators influence which signals travel through the network and which connections can change. A single decoder turns the resulting pattern into language, one token at a time.

During learning, feedback reaches the connections involved in a prediction. During simulated sleep, the system can replay experiences and reorganize connections. We are investigating when these processes help new knowledge survive later learning.

## A memory experiment you can read

A single word can tell us whether a memory is still guiding a decision.

In a small experiment with a 19-token vocabulary, we described a scene in which Jack gave John a watch. We supplied the words “Jack gave it to” and let Ziwago choose the next word. We held the current neural activity and learned weights fixed, then changed only a short-lived memory trace associated with the recipient.

| Memory intervention | Supplied words | Ziwago’s choice |
|---|---|---|
| Kept the original trace | Jack gave it to | **John** |
| Borrowed the trace from a scene involving Lisa | Jack gave it to | **Lisa** |
| Restored the original trace | Jack gave it to | **John** |

Across **32 comparisons** using two independently initialized networks, Ziwago chose the other scene’s name **29 times** when we swapped the trace. The trace contained neither written names nor token identifiers.

```text
Selection of the original person's name             out of 32

Original memory trace      ███████████████▌           31
Trace cleared              █▌                          3
Trace from another scene                               0
Original trace restored    ███████████████▌           31
```

The effect was reversible. That gives us a practical way to investigate why a system can begin an answer correctly and lose track of a person halfway through it.

## From a working prototype to lifelong learning

In a separate study, Ziwago generated entire replies one token at a time. We described the same event from different perspectives during training, then tested the system on new pairings of familiar people.

> **Today Alice received a book from Bob.**  
> Who sent it and to whom?　→　**Bob to Alice.**  
> Who received it and from whom?　→　**Alice from Bob.**

Across two networks, Ziwago generated **47 of 64 complete answers** correctly, choosing each token from a vocabulary of 50,257. These were short, structured questions. Reliable conversation on unfamiliar, open-ended topics remains a research goal.

| Research direction | What we aim to demonstrate |
|---|---|
| **Language that transfers** | Learn who did what to whom across unfamiliar wording, longer conversations, and entirely new situations. |
| **Memory that adapts** | Recognize gaps in knowledge, ask for clarification, and learn from a correction while preserving its source and unrelated skills. |
| **Learning at scale** | Run longer neural simulations in parallel, measure the cost of acquiring a lasting skill, and extend the same learning mechanisms from language to perception and action. |

## An invitation to collaborate

Ziwago offers a way to study learning at two scales, from the neural activity behind a single word to the knowledge an AI system retains over a lifetime. We welcome collaborators interested in connecting these scales through experiments that others can reproduce.

**We would be grateful to have Ziwago considered for your program.** We look forward to sharing our prototype, experimental methods, and findings with your community and exploring how we can advance this research together.
