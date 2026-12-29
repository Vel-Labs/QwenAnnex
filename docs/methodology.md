# Methodology

[Qwen Annex](../README.md) / Freedoom E1M1 · [Overview and demonstrations](https://portfolio.velcrafting.com/gallery#qwenannex/trailer)

**Who saw the screen, who chose the key, and who decided to switch?** We changed these roles across experiments. Three different counts describe three different tests.

| Result | What varied | What stayed fixed |
|---|---|---|
| 3 of 10 finishes | Starting inputs for the Qwen 3.8 navigator | Familiar level and expanded navigation policy |
| 0 of 4 finishes | Qwen 4 driving interfaces and history | Same release save, no navigator or steering head |
| 3 of 36 finishes | Sampling seed and temperature for a new visual specialist | Same release save and trained controller |

These counts cannot rank two base models. The 3.8 checkpoint included a learned navigation skill, whereas the four Qwen 4 driving trials deliberately removed it.

## The original Qwen 3.8 run

**Runs 132 and 135.** [The exact personal save](../evidence/qwen38/personal-grades.json) took 824 actions with either a demonstration-trained route or a blind tape. The expanded controller was tested on ten starts, including two new ones. It finished Fire in 738 actions, Right–Fire in 736 and the seven-input release handoff in 722. The other new start failed.

The seven-input handoff had [no exact training start or first-frame match](../evidence/qwen38/handoff-overlap.json). The area was familiar. The offline teacher used geometry. At runtime the [compiled navigator](../source/qwen38/circuit.py) used calibrated route data, live views and accepted inputs. The host recognized a fixed command and managed the save. [Training-start comparison](../evidence/qwen38/grades.json) · [Frozen and replay controls](../evidence/qwen38/ablations.json)

Follow the [opening and save](../evidence/qwen38/create.jsonl) into the [resumed journal](../evidence/qwen38/finish.jsonl). Line 1 describes the restored state. Lines 2–723 contain QwenAuto’s keys. Line 724 records the visual stop, and line 725 records Right through the manual interface. A [separate interruption](../evidence/qwen38/interrupt.jsonl) returned control after three automatic keys. The [test harness](../source/qwen38/verified_test.py) sent the manual inputs.

## The port

**Runs 017 and 033.** Match the original journal against the [transferred navigator](../evidence/assisted/transferred.jsonl) by turn, accepted key and output frame hash. All 723 agree. Then compare the transferred journal to the [release candidate](../evidence/assisted/assisted-key-journal.json) on all five hashes per turn. The original 3.8 journal only records frame hashes. The full five-way comparison is between the two port runs.

## Independent driving

**Run 007.** Qwen4-35B-A3B IQ1_S chose all controls from screenshots without the 3.8 navigator or the new specialist. The four variants had different budgets. Runs stopped at plan boundaries. All ended alive in gameplay, with no intermission across 6,135 verified ticks.

| Interface | Matched game ticks |
|---|---:|
| [Paired views and three-action plans](../evidence/native/steering/paired-views.json) | 1,614 |
| [Keys with explicit durations](../evidence/native/steering/raw-keys.json) | 1,620 |
| [Model-written notes](../evidence/native/steering/self-notes.json) | 1,293 |
| [Key plans without previous text history](../evidence/native/steering/fresh-views.json) | 1,608 |

**Run 018** separately asked Qwen to finish, recognize intermission and return control. It [stopped at the start](../evidence/native/early-stop.json). Under a revised prompt it chose [Forward 38 times](../evidence/native/forward-loop.json) and exhausted 1,200 game ticks. These two tests are outside the four above.

## The exit switch

**Run 005.** The transferred navigator identified five possible interactions. The [host](../source/steering/takeover.py#L82-L96) hid the proposed key from Qwen 4. The navigator supplied 717 inputs. Qwen chose Wait on tick 574, then Use at 620, 668, 715 and 721. Without that last Use, the game was still in progress at 722. With it, the vision check recognized intermission and the [manual key](../evidence/exit-switch/handback.json) was accepted.

The switch trial differed from the transferred route by one key at tick 574. All 722 displayed frames matched, even though 149 RAM snapshots differed. Watching the video alone would miss that decision.

[Prompt](../evidence/exit-switch/key-720-request.json) · [Answer](../evidence/exit-switch/key-720-response.json) · [Journal](../evidence/exit-switch/turns.jsonl#L721) · [Control without Use](../evidence/exit-switch/oracle.json)

## A different specialist

**Run 006.** We then removed the 3.8 navigator and trained a new visual controller. This study asked whether Qwen 4 could steer at selected turns. It used neither the original 722-action trajectory nor the five-interaction protocol above.

**Unit of comparison.** Two runs from the same save, with the same controller weights, sampling temperature and random seed. A tick is one game input. A finish means entering intermission within 1,150 ticks.

## What each controller knew

| | Visual specialist | Qwen 4 at a handoff |
|---|---|---|
| Input | Current 32 × 24 screen, previous accepted key and recurrent state | The current screenshot and a [steering prompt](../evidence/steering/hybrid-seed20/steer-501-request.json) |
| Prior experience | A geometric teacher supplied demonstrations using the map and an earlier route | No route, action history or specialist recommendation in the prompt |
| Decision | Sample a key from the trained policy | Choose left, right or forward. The host accepts the answer. |

The specialist uses [32 frozen visual channels](../source/steering/teaching/adapter.py) from Qwen 4 and a trained convolutional and recurrent network. It bypasses the language decoder. [Teacher](../source/steering/teaching/collect.py) · [Training](../source/steering/teaching/train.py)

## Protocol

1. **Screen one save.** Run seeds 0–35, cycling temperatures 0.5, 0.8 and 1.1. Three reached intermission. Repeat those three in the packaged game. [Sampling code](../source/steering/teaching/sampling.py) · [All 36 outcomes](../evidence/steering/sampling-audit.json)
2. **Replay the winners.** Starting at ticks 49, 201, 351 and 501, wait for the first proposed left or right turn. Ask Qwen to steer, even if it agrees. This rule selects moments when the specialist wanted to turn. [Handoff code](../source/steering/head_live.py#L21-L43)
3. **Follow each branch.** Feed the accepted key back into the controller. Subsequent observations and choices follow the new trajectory. Compare both journals up to the first different key, then read each run’s recorded outcome.

## Paired results

Each row links to the corresponding decision in both journals. The agreement count compares Qwen’s answer with the specialist’s proposal **in the handoff run**, including later turns after the paths split.

| Seed | First split | Specialist alone | With handoffs | Agreements |
|---|---:|---|---|---:|
| 20 | 501 | [Left](../evidence/steering/visual-seed20/turns.jsonl#L501) · exit 645 | [Forward](../evidence/steering/hybrid-seed20/turns.jsonl#L501) · first death 804 | 3/4 |
| 23 | 202 | [Right](../evidence/steering/visual-seed23/turns.jsonl#L202) · exit 693 | [Forward](../evidence/steering/hybrid-seed23/turns.jsonl#L202) · first death 604 | 3/4 |
| 27 | 49 | [Left](../evidence/steering/visual-seed27/turns.jsonl#L49) · exit 736 | [Right](../evidence/steering/hybrid-seed27/turns.jsonl#L49) · first death 500 | 2/4 |

None of the handoff runs reached intermission by tick 1,150. In seed 27, the first death preceded the fourth handoff. Death and the end of the recording are separate events.

## Reconstruct tick 501

![Seed 20 with the new specialist. Left led to the exit and forward to a later death.](decision.png)

1. Compare the two seed 20 journals through line 500. Each key matches, as do the hashes for RAM, CPU state, frame, console and disk.
2. At line 501, compare the input frame digest (`before`) and the specialist’s action scores. Both match. The specialist sampled `a` (left). The [screenshot](../evidence/steering/hybrid-seed20/steer-501.png) elicited [FORWARD](../evidence/steering/hybrid-seed20/steer-501-response.json), so the host sent `w`.
3. Read the [specialist outcome](../evidence/steering/visual-seed20/oracle.json) and [handoff outcome](../evidence/steering/hybrid-seed20/oracle.json). The first disagreement locates the split. Subsequent actions also changed.

## What would change our interpretation?

**Selection.** We picked winners on one familiar level. A fair test would include unseen starts and failures, then compare always using the specialist, fixed handoffs, random handoffs at the same frequency and a learned policy. Count rescues and spoiled finishes separately.

**Information.** Qwen got one screenshot. The specialist had history. Give both comparable history before attributing the difference to judgment. The [frozen-screen control](../evidence/steering/frozen-seed20/oracle.json) lost the seed 20 finish. Matched random filters would help isolate the value of Qwen’s visual features.

**Transfer.** These runs involve an external controller. We have yet to test whether a model can infer when a weight edit helps or whether that decision saves computation. [Proposed memory study](synapse.md)

## Verify offline

```sh
python3 verify.py
python3 verify.py --json
```

Both commands check the same archive. The JSON report separates the 3.8 release, the port, native driving, document tests and specialist runs. It includes the sample selection, the first split in each pair, the four handoff ticks and the outcomes. The verifier checks the manifest and journal consistency against archived summaries. It cannot authenticate the original measurements, replay the game or run inference.
