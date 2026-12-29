# Methodology

[Qwen Annex](../README.md) / Steering experiment · Freedoom E1M1

**Question.** What changes when Qwen 4 gets the final say at four turns in a run that a small steering controller can already finish?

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

Both commands check the same archive. The JSON report includes the sample selection, the first split in each pair, the four handoff ticks and the outcomes. The verifier checks the manifest and journal consistency against archived summaries. It cannot authenticate the original measurements, replay the game or run inference.

The [portfolio](https://velcrafting-portfolio.velcrafting.chatgpt.site/qwenannex) shows the broader project. The [722-key assisted finish](journey.md#the-longer-route) used an earlier navigator. It is separate from these paired trials.
