<p align="right"><strong>English</strong> &nbsp;·&nbsp; <a href="translations/ru/README.md">Русский</a></p>

[![SDO Lab — Lane 1 Beta · Spiking Digital Organism](docs/media/lane-1.webp)](https://lane.digital-spik-1411.chatgpt.site/)

<p align="center">
  <a href="https://lane.digital-spik-1411.chatgpt.site/#lab/42"><strong>Explore the recording</strong></a> &nbsp;·&nbsp;
  <a href="https://lane.digital-spik-1411.chatgpt.site/#architecture/answer">Architecture</a> &nbsp;·&nbsp;
  <a href="docs/STATUS.md">Results</a> &nbsp;·&nbsp;
  <a href="docs/wiki/Home.md"><strong>Research Wiki</strong></a> &nbsp;·&nbsp;
  <a href="https://lane.digital-spik-1411.chatgpt.site/#partnership">Collaborate</a>
</p>

# Lane 1 · A spiking digital organism

**Can a network’s energy reserves change its answer when the prompt and weights stay the same?**

[SDO Lab](https://lane.digital-spik-1411.chatgpt.site/#about) is a nonprofit research lab studying recurrent spiking neural networks. **Lane 1** is the first model built on the **Lane** architecture. It carries its internal state from one generation step to the next. The next token depends in part on which neurons fire and when.

Our goal is to build a digital organism that can keep learning throughout its lifetime. We study how the interplay between physiology, memory and language might help it adapt to new conditions and find creative solutions.

## One response in 34 ticks

> **Prompt**　What do neurons transmit?
>
> **Lane 1**　`electrical... electrical..`

We trained a compact version of Lane 1 on a single question–answer pair, then asked it the same question. The output above preserves every repetition and punctuation mark. [Step through the recording in your browser](https://lane.digital-spik-1411.chatgpt.site/#lab/40) without installing software or downloading weights.

[![Lane 1 selected electrical at tick 40. Activity peaked at 110 spikes at tick 42. The response ended at tick 68. ATP fell while adenosine rose.](docs/media/response.en.svg)](https://lane.digital-spik-1411.chatgpt.site/#lab/42)

Lane 1 first selected `electrical` at [tick 40](https://lane.digital-spik-1411.chatgpt.site/#lab/40). Activity peaked **two ticks later**. Of the 110 spikes recorded at that peak, 89 came from column C1 and 21 from C2. At [tick 68](https://lane.digital-spik-1411.chatgpt.site/#lab/68), the network selected the end-of-sequence token (EOS).

Mean ATP fell and mean adenosine rose during the response. To test whether either change affected token selection, we would need to repeat the prompt with fixed weights and vary one state variable at a time.

<details>
<summary>Recording details and how to read the chart</summary>

Recorded on December 27, 2026 at [commit 1a05553](https://github.com/GitMaxer/lane1beta/commit/1a055539cb67f38c68f983d349c4dc9464847e33) · 4 columns × 128 neurons · seed 42 · [recording setup](https://lane.digital-spik-1411.chatgpt.site/capture.txt).

- Each bar counts the entries in the `spikes` array of a `type=tick` record in the [JSONL trace](https://lane.digital-spik-1411.chatgpt.site/lane-1-4x128.jsonl). Ticks 35–68 contain 701 recorded spikes. The `active` list identifies the observed columns. We cannot infer silence in unobserved columns.
- The two lines show mean `atp` and `ado` across all four columns at each tick. Each line has its own scale. One tick represents 1 ms of model time.
- The token row uses `choice.tick`, `choice.piece` and `choice.token`. Eight decisions produced seven text tokens and EOS (`50256`). The response comes from `final.text`. The recorded stop condition was `final.reason = learned_eos`.

</details>

## Architecture

[![The prompt and memory provide context. Cortex and NeuroMesh send events to Coincidence SLL. Each selected token extends the context for the next step.](docs/media/architecture.en.svg)](docs/ARCHITECTURE.md)

At each tick, the thalamus routes signals to active cortical columns. Within the Cortex step, **NeuroMesh** integrates events across zones. **Coincidence SLL** detects events that coincide in time and uses `w_projector` to score tokens. The selected token extends the response so far.

The main Lane 1 class is [`Flat`](ziwago/organism/flat.py) in the `ziwago` package. The query mode and the settings for memory, chemistry and plasticity determine which connections are active at each step.

<details>
<summary>Modules and feedback loops</summary>

```mermaid
flowchart TD
    Input["Text or sensory vector"] --> Query["Lane 1 · prepare query and poles"]
    Query --> Life["IntegratedOrganism · physical tick"]
    Chem["Physiology and local chemistry"] --> Life
    Life --> Relay["Thalamus · FO, HO, TRN and routing"]
    Relay --> Cortex["MoE · active columns, dendrites, FF/FB/REC"]
    Life --> Cortex
    Cortex --> Mesh["NeuroMesh · integrate events across zones"]
    Mesh --> Frames["Mesh events and zone frames"]
    Cortex --> Frames
    Frames --> SLL["Coincidence SLL · temporal features → w_projector"]
    SLL --> Token["Token scores → selection"]
    Cortex --> Feedback["L5/L6, workspace, AST, interoception"]
    Feedback --> Life
    Life --> Chem
    Life --> Hippo["Hippocampus · episodic state"]
    Query --> Context["Context · readout, TDR, episodes, BA44, CA3 when available"]
    Hippo --> Context
    Context --> Drive["Lane 1 · assemble context and feed it to Mesh"]
    Query --> Drive
    Drive --> Life
    Token --> Prefix["Prefix for the next token"]
    Prefix --> Drive
```

Cortex calls `CorticalSynapticMesh.integrate()` within its step. Memory and syntax shape the input before decoding. Neither adds a separate term to the SLL output logits. Column feedback and chemistry influence subsequent ticks. See the [architecture notes](docs/ARCHITECTURE.md).

</details>

<details>
<summary>How generation starts and stops</summary>

```mermaid
flowchart TD
    Prompt["Prompt"] --> History{"Request for recorded dialogue history?"}
    History -->|Yes| Recall["Read the dialogue log without decoding"]
    History -->|No| Prep["Lane 1 · BPE, VSA and query preparation"]
    Prep --> Cue["Context · prompt, prefix, available memory and syntax"]
    Cue --> Window["SLL requests a window of IntegratedOrganism ticks"]
    Window --> Events["Cortex → NeuroMesh → temporal frames"]
    Events --> Read["SLL · features → w_projector"]
    Read --> Valid{"Valid event and distribution?"}
    Valid -->|No| Stop["Stop and record the reason"]
    Valid -->|Yes| Pick["Select token and branch"]
    Pick --> End{"EOS or length limit reached?"}
    End -->|No| Prefix["Update the prefix and dynamic state"]
    Prefix --> Cue
    End -->|Yes| Reply["Decode the response and save the branch state"]
```

`pure_neural_generate_response()` calls `_language_token_distribution()` and `_language_token_components()`. Diagnostics distinguish missing events, invalid logits, EOS and a length limit. Requests for dialogue history use a separate memory path. Query preparation modes and extra recovery windows require explicit activation.

</details>

<details>
<summary>Wakefulness, learning and sleep</summary>

```mermaid
flowchart TD
    Wake["Wakefulness"] --> Tick["IntegratedOrganism.tick · 1 ms"]
    Tick --> Sense["Chemistry, thalamus, hippocampus, Cortex and Mesh"]
    Sense --> Observe["Observations, feedback and load"]
    Observe --> Gate{"Plasticity enabled?"}
    Gate -->|Yes| Learn["Local updates using available credit"]
    Gate -->|No| State["Continue state dynamics without learning"]
    Learn --> State
    State --> SleepGate{"Does the state trigger a phase change?"}
    SleepGate -->|No| Tick
    SleepGate -->|Yes| Sleep["NREM, SWS or REM as conditions allow"]
    Sleep --> Replay["Replay and consolidation when available and permitted"]
    Replay --> Wake
```

Generating a token does not trigger a full sleep cycle. External training and package transfer require separate validation in the native loop. See the [protocols](docs/PROTOCOLS.md).

</details>

<details>
<summary>Where to verify and update the diagrams</summary>

| Component | Source |
|---|---|
| Query preparation, tick window, selection and stopping | [flat.py](ziwago/organism/flat.py) — `_prepare_language_query`, `_language_token_components`, `_language_token_distribution`, `pure_neural_generate_response` |
| Clock, chemistry, memory and feedback | [integrated.py](ziwago/organism/integrated.py) — `tick`, `present`, `present_fast` |
| Columns and Mesh events | [moe_cortex.py](ziwago/cortex/moe_cortex.py) — `SparselyGatedCorticalMoE.step`, `CorticalSynapticMesh.integrate` |
| Features and local credit assignment | [spiking_language.py](ziwago/cortex/spiking_language.py), [coincidence_sll.py](ziwago/cognition/language/coincidence_sll.py) |

When changing routing, state ownership, plasticity conditions or stopping rules, update the corresponding diagram with the code. Verify the actual calls and flags. Record measurements in [STATUS](docs/STATUS.md).

</details>

## Generalization to new examples

**Naming a color and matching it to the right object are different tasks.** A separate [CPU experiment](reports/research/native_full_vocab_retention/README.md) compared two ways to train the output matrix `W`. During generation, Lane 1 chose from all **50,257 tokens** in the GPT-2 BPE vocabulary. An answer counted as correct only if the model generated the exact text and then selected EOS on its own.

[![On held-out prompts, Ridge and CE scored 1/2 and 2/2 on A. Both scored 2/2 on B. On the object–color questions in R, Ridge scored 2/4 and CE scored 0/4.](docs/media/heldout.en.svg)](reports/research/native_full_vocab_retention/README.md)

Each prompt in **A** and **B** names one color. In **R**, the model must keep track of two objects and their colors.

> The blanket is green and the window is yellow. State the color of the blanket.

The next prompt asks about the window in the same scene. We then swap the colors and repeat both questions.

| Blanket / window | Asked about | Target | Ridge | CE |
|---|---|---|---|---|
| green / yellow | blanket | `green` | `yellow` | `""` |
| green / yellow | window | `yellow` | `yellow` | `""` |
| yellow / green | blanket | `yellow` | `yellow` | `""` |
| yellow / green | window | `green` | `yellow` | `""` |

Both methods scored **4/4** on the R training examples. With new objects, Ridge returned `yellow` four times and CE immediately selected EOS every time (`""`). Neither method answered both questions correctly for either color assignment (**0/2** for each). This test found no evidence that the model could match colors to new objects.

<details>
<summary>Experiment setup, all A and B responses, and source data</summary>

[Commit fe508f8](https://github.com/GitMaxer/lane1beta/commit/fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267) · 4 columns × 256 neurons · seed 71 · `tiny` panel · A+B+R stage. We fitted `W` externally, then let the organism generate each response. This test covers eight held-out examples with a single seed. It cannot establish general language ability.

| Task | Expected | Centered Ridge | Frozen-competitor CE |
|---|---|---|---|
| A · ribbon color | `green`, `yellow` | `green`, `orange` | `green`, `yellow` |
| B · kite color | `orange`, `purple` | `orange`, `purple` | `orange`, `purple` |

- [Experiment script](tools/probes/native_full_vocab_retention.py) and [reproduction commands](reports/research/native_full_vocab_retention/README.md).
- In the [response log](reports/research/native_full_vocab_retention/full-vocab-4x256.jsonl.gz), inspect `rows[].observed_output`, `rows[].exact_eos` and `rows[].finish_reason` for stages `ABR_centered_ridge` and `ABR_frozen_competitor_ce`.
- In the [summary](reports/research/native_full_vocab_retention/summary.json), open `full_vocabulary.summary.comparison.cumulative_ABR` and look under `performance` for each method. The chart and training counts use `exact_eos` and `attempts` for `A_heldout`, `B_heldout`, `R_heldout` and `R_train`. The paired comparison uses `same_scene_both_exact` and `same_scene_pairs` under `role_heldout`.

</details>

## Quick start

Explore the [interactive lab](https://lane.digital-spik-1411.chatgpt.site/#lab) in a browser, or use Git and Python 3.11 or later to explore the code locally. These commands create a virtual environment, install the CPU dependencies and display the CLI help. No checkpoint is required.

```bash
git clone https://github.com/GitMaxer/lane1beta.git
cd lane1beta
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m ziwago --help
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1` instead of `source .venv/bin/activate`.

<details>
<summary>Training commands and installation checks</summary>

```bash
python -m training.native.run_ziwago_v19 --help
python tools/prepare_trace_corpus.py --help
python -m training.trace_first.train_trace_first --help
python -m training.readout.slot_reintegration_candidate --help
```

In a fresh checkout, prepare the Wave42 files, collect the tests and run the archive boundary check as in [GitHub Actions](.github/workflows/tests.yml).

```bash
python -m tools.probes.prepare_wave42_release_source_qualification --record wave42-release-01d21b2
python -m pytest tests -q --collect-only
python -m pytest tests/test_archive_boundary.py -q
```

</details>

Read the [lab guidelines](AGENTS.md) before running experiments. On Windows, run resource-intensive jobs through [limited_run.py](tools/limited_run.py). Specify the source explicitly and write results to a new path. Never overwrite the master checkpoint.

## Project guide

The technical guides and measurement log are in Russian. The Wave42 and full-vocabulary reports are in English.

| Research question | Resources |
|---|---|
| How do spikes, memory and speech interact? | [Architecture](docs/ARCHITECTURE.md) · [Interactive map](https://lane.digital-spik-1411.chatgpt.site/#architecture) |
| How can I train individual modules? | [Trainers and entry points](training/README.md) |
| How can I verify a transfer and restore the original state? | [Protocols](docs/PROTOCOLS.md) |
| Which results are reproducible and what remains unresolved? | [Measurement log](docs/STATUS.md) · [Wave42 qualification](docs/archive/PRIMARY_RELEASE_WAVE42_QUALIFICATION_2026-12-28.md) |

A lower training loss alone cannot establish that the organism has learned a skill. After transferring the update to an exact copy of the original state, we check free generation, retention of prior skills, continued plasticity and the ability to roll back.

**Work with SDO Lab** · [Get in touch](https://lane.digital-spik-1411.chatgpt.site/#partnership) to propose an experiment, reproduce a result or contribute to development. You can also [report a bug on GitHub](https://github.com/GitMaxer/lane1beta/issues) with a reproducible example.

## License

The original Lane 1 (Ziwago) source code is available under the [PolyForm Noncommercial License 1.0.0](LICENSE) (SPDX `PolyForm-Noncommercial-1.0.0`). This is a source-available license. It does not meet the OSI definition of open source. It permits use, modification and distribution under its terms, including for qualifying noncommercial research. Other uses require separate permission from the rights holder. Contact the project owner through GitHub about commercial licensing.

As detailed in [NOTICE](NOTICE), this license does not automatically cover weights, checkpoints, trained state, datasets, corpora, tokenizer assets, generated outputs, experimental results, the archived SpikingConnectome lab or third-party materials. Third-party licenses remain in effect.

## Archived research

[SpikingConnectome](docs/archive/connectome/README.md) is a separate, archived lab. Its code, CLI, tests, tokenizers and historical results are outside the scope of Lane 1. The default test suite excludes the archived lab. Shared low-level Lane 1 components remain in place.
