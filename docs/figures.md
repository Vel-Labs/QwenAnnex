# Reading the figures

[Qwen Annex](../README.md) · [Methods](methodology.md) · [Research log](journey.md)

The charts use the archived runs. The layer stack is a schematic, and the final panel shows the proposed study’s answer key. No model has been scored on that study here.

## Rebuild

Run from the repository root with Python 3.9 or newer. Verification uses only the standard library. Drawing also needs Pillow and the `rsvg-convert` executable from librsvg.

```sh
python3 verify.py --json
python3 docs/figures.py
```

The [builder](figures.py) checks the archive first and writes seven PNGs into [figures](figures/). It does not fetch data or run a model. Font rendering can vary across platforms. Compare counts, positions and labels when reviewing a rebuild.

## 01 · Where the keys diverge

[View figure](figures/01-turn.png) · [Input image](../evidence/steering/hybrid-seed20/steer-501.png) · [Specialist](../evidence/steering/visual-seed20/turns.jsonl#L501) · [Handoffs](../evidence/steering/hybrid-seed20/turns.jsonl#L501)

Each stripe represents one accepted key. Both strips stop at 645, the end of the shorter run. The lower run continues in the archive to tick 1,150. The decision image is the actual screenshot in the Qwen request. The connecting lines show which action preceded each outcome, not a spatial reconstruction. The screenshot lacks the specialist’s recurrent history.

For each paired run, find the earliest tick with different accepted keys. Check the five hashes and input frames for the entire preceding sequence. At the split, check that the input frame digest and specialist scores still match. [Verifier](../verify.py) · [Handoff procedure](../source/steering/head_live.py#L21-L43)

## 02A · Pause and resume

[View figure](figures/02-guest.png) · [3.8 output](../evidence/dense/prefill.json) · [Qwen 4 trace](../evidence/guest/trace.json) · [Interruption code](../source/guest/trace.py#L65-L99)

The stack counts distinct guest layers in the trace. The program executed three guest steps. Image processing occurred between the first two. The Qwen 4 run additionally records before and after cache digests and a second program with a changed immediate value. The two execution paths below the trace summarize separate test setups.

## 02B · Navigation controls

[View figure](figures/02b-navigation.png) · [Original save](../evidence/qwen38/personal-grades.json) · [Expanded policy](../evidence/qwen38/grades.json) · [Control runs](../evidence/qwen38/ablations.json)

Read the finish flag and action count from each start’s `atlas-expanded` entry. Join only the three finishes to the replay and frozen controls. The original 824-action run used another starting condition. The 36 training rollouts for this navigator are unrelated to the 36 sampling seeds in Figure 05.

## 03 · The display buffer

[View figure](figures/03-display.png) · [Indexed display](../evidence/doorway/guest-lcd.bin) · [Original RGB frame](../evidence/doorway/after-use.png) · [Recorded hashes](../evidence/doorway/frame-verified.json) · [Next request](../evidence/doorway/next-request.json)

Read pixel (10x + 5, 10y + 5) for each cell of the 32 × 24 grid. The verifier checks the full and compact digests. The builder obtains the palette by matching display indices to RGB values in the archived frame. Both views occupy the same width so the lost spatial detail is visible.

## 04 · Equal frames, unequal state

[View figure](figures/04-transfer.png) · [Transferred journal](../evidence/assisted/transferred.jsonl#L574) · [Five-decision journal](../evidence/exit-switch/turns.jsonl#L574)

Align the first 722 turns, excluding the manual handback. Compare the accepted keys and five output digests at each tick. Gold marks a difference. Dots enlarge isolated ticks for visibility. The original Qwen 3.8 journal supplies keys and frame hashes only. The five-channel comparison shown here uses two Qwen 4 runs.

## 05 · The selected pairs

[View figure](figures/05-pairs.png) · [Screening results](../evidence/steering/sampling-audit.json) · [Three paired comparisons](methodology.md#paired-results)

Read the dots left to right, seeds 0 through 35. The three highlighted seeds reached intermission. Each lower timeline uses one tick per accepted input. Gold marks the first disagreement, teal the specialist’s exit and a cross the first death with handoffs. Death did not end the recording. All three handoff trials ran to the 1,150-tick limit.

## 06 · A prospective test

[View figure](figures/06-synapse.png) · [Protocol and scoring](synapse.md) · [Competing explanations](../research/spectral/README.md)

The four columns are calendar cases specified in the protocol. Labels describe the expected decisions before any experiment. Keep any future measured scores in a separate figure with the model, data split, baselines and uncertainty.

Freedoom display captures are covered by the [included credit and redistribution terms](../FREEDOOM-COPYING.adoc).
