# Qwen Annex

**When should a model trust a learned skill, and when should it take over?**

[Watch the project on Velcrafting](https://velcrafting-portfolio.velcrafting.chatgpt.site/qwenannex) · [Methodology](docs/methodology.md) · [Research log](docs/journey.md) · [Agent review](#for-agents)

We attached a small computer to Qwen 3.8 and showed it could resume a program after Qwen processed an image. With Qwen 4, we wanted to know when to switch control in a running game.

## One decision, two outcomes

We replayed a successful Freedoom run and gave Qwen four chances to steer. It agreed with our small visual controller three times. For 500 ticks, every key and recorded game state matched. Then they saw this scene.

[![At tick 501 the specialist chose left and later reached the exit on tick 645. Qwen 4 chose forward and the player died on tick 804.](docs/decision.png)](docs/methodology.md#reconstruct-tick-501)

The controller finished **3 of 36** runs from one save. We tried handoffs only on those three winners. None finished with Qwen intervening. That selection gave Qwen no chance to rescue a losing run.

**We chose when Qwen got a say. Could the model learn that decision for itself?**

## From steering to memory

We call the full model the **head**. The **gut** would be a small controller trained on the outcomes of the head’s own decisions. The steering experiment used a teacher and fixed handoffs. Learning when to intervene is still open.

[Daniel Woods’s High-Mode Spectral Writes](https://github.com/danveloper/high-mode-spectral-writes) asks where to write a memory. We want to know whether activity in those same directions can predict **when to use it**.

If Alex climbs every Tuesday, flag a conflicting appointment. If Alex cancels once, let it through. Next Tuesday, flag it again. [Synapse](docs/synapse.md) proposes testing that judgment before asking whether a dense model can learn to skip unnecessary work.

| Explore | Start here |
|---|---|
| What happened at each handoff? | [Three paired runs](docs/methodology.md#paired-results) · [Controller code](source/steering/head_live.py#L21-L43) |
| What did we actually demonstrate? | [Seven memory questions](docs/memory.md) · [Evidence guide](source/README.md) |
| What could disprove the connection? | [Two tests of spectral writes](research/spectral/README.md) · [Study design](docs/synapse.md#the-first-experiment) |

## For agents

Run `python3 verify.py --json` with Python 3.9+ from the repository root. It checks archived records offline. No weights or GPU required.

<details>
<summary><strong>Copy a review prompt</strong></summary>

```text
Read docs/methodology.md and run python3 verify.py --json offline.
Trace the first disagreement in each pair back to both journals and the
handoff code. Explain selection bias and what the verifier cannot establish.
Compare docs/synapse.md with research/spectral/README.md. Distinguish
where a memory can be written from when the edit should affect a decision.
Return a short evidence table with file citations, the strongest alternative
explanation, and one test that could falsify the proposed connection.
Keep observed results separate from proposals. Report any failed checks.
Do not change files, use the network, or download models.
```

</details>
