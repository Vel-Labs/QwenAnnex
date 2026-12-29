# Qwen Annex

**“Finish the level for me.”** On a 16 GB M1 Pro, our Qwen 3.8 system reopened a saved game, played 722 moves, recognized the finish and gave the controls back.

[**Watch the overview and explore all four views →**](https://portfolio.velcrafting.com/gallery#qwenannex/trailer) · [Research log](docs/journey.md) · [Methodology](docs/methodology.md) · [Agent review](#for-agents)

## What worked on Qwen 3.8

The project grew into three experiments. **QwenAuto** navigated from live game frames. **QwenMirror** let us compare the full display with the tiny image the model saw. **QwenMemoryCard** carried state across restarts. In a document viewer, the system reused a learned page control and replaced it when the key changed.

The first route finished in 824 actions, but a recording could do that too. The stronger test came after seven extra manual inputs changed the starting point. Our expanded navigator finished in 722 actions. Replaying the old keys or freezing the view failed. [See the original run and controls](docs/journey.md#finish-the-level-for-me)

## What changed on Qwen 4?

We carried the same save and the 3.8 navigation skill into Qwen 4. Then we changed who chose the keys.

| Who had control? | What happened? |
|---|---|
| [Transferred 3.8 navigator](docs/methodology.md#the-port) | Reproduced all 722 actions and frames, then accepted manual Right. |
| [Qwen 4 alone](docs/methodology.md#independent-driving) | Finished **0 of 4** driving trials. In a separate retry it called Forward 38 times. |
| [Qwen 4 at five interactions](docs/methodology.md#the-exit-switch) | It chose Use at tick 721. Removing that input prevented the finish at 722. |
| [Qwen 4 overriding a new steering specialist](docs/methodology.md#paired-results) | None of three previously successful runs finished. The first disagreements came at ticks 501, 202 and 49. |

The host chose when Qwen could intervene. **Could the model learn when to trust a skill and when to take over?**

## From control to memory

We call the full model the **head**. The **gut** would learn from the outcomes of the head’s own decisions. Our [proposed Synapse study](docs/synapse.md) starts with a question prompted by [Daniel Woods’s spectral writes](https://github.com/danveloper/high-mode-spectral-writes).

> Could the same directions that help a model write a memory tell it when to use it?

A model that remembers Alex climbs on Tuesdays should flag a conflict, honor a one-week cancellation, then flag it again next week. If it learns that distinction, can it also learn which computations to skip?

[Seven memory questions](docs/memory.md) · [Two tests of spectral writes](research/spectral/README.md) · [Source and evidence](source/README.md)

## For agents

Run `python3 verify.py --json` with Python 3.9+ from the repository root. It checks archived records offline. No weights or GPU required.

<details>
<summary><strong>Copy a review prompt</strong></summary>

```text
Read docs/journey.md and docs/methodology.md. Run python3 verify.py --json
offline. Start with the original Qwen 3.8 save, controls, exit and handback.
Compare its keys and frames with the port. Separate Qwen 4 driving alone,
the five switch decisions and the new specialist’s four steering handoffs.
Who chose when to ask? Who picked each key? Which results used selected starts?
Check the document memory and rendering claims separately. Then read
docs/synapse.md and research/spectral/README.md. Give a short evidence table
with file citations, the strongest alternative explanation, and one test
that could disprove the proposed connection. Separate results from proposals.
Report failed checks. Keep files unchanged. No network or model downloads.
```

</details>
