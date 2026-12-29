# Qwen Annex

**When should a model trust a skill it’s learned, and when should it take over?**

We ran the same game twice. For 500 ticks, every key and every recorded game state matched. Then a tiny steering controller and Qwen 4 looked at the same scene and disagreed.

| At tick 501 | What happened next |
|---|---|
| The controller turned **left**. | The player reached the exit on tick 645. |
| Qwen 4 chose **forward**. | The player died on tick 804. |

We picked a run we already knew the controller could finish. The controller finished only **3 of 36** sampled runs from that save. What caught our attention was that we could pinpoint the exact moment the two paths split. **Could the model have known which move to trust before seeing the outcome?**

[Inspect the decision](docs/journey.md#who-gets-the-next-turn) · [See the screenshot](evidence/steering/hybrid-seed20/steer-501.png) · [Read Qwen’s prompt](evidence/steering/hybrid-seed20/steer-501-request.json)

## How we got here

We started by attaching a small computer to Qwen 3.8. Could it pause a program, let Qwen look at an image, and resume where it left off? It could. We carried that work into Qwen 4 and used Freedoom to give each choice a visible consequence.

![A closed door, the Use and Wait actions, and the player crossing on tick 43](evidence/crossing/crossing.png)

In the game above, a CPU ran the world. Qwen chose **Use → Wait → Walk**. Take away Use and the door stays shut. A whole level was harder. In one attempt Qwen chose Forward 38 times in a row. That’s why we tried giving a small specialist the controls.

[Follow the experiments](docs/journey.md) · [Watch the crossing](evidence/crossing/crossing.gif) · [See how we later rendered one frame in neural layers](docs/journey.md#one-frame-the-long-way)

## Head brain, gut brain

The **head** is the full model. The **gut** is our idea for a small controller that learns from the model’s own experience. It might learn when to use a familiar skill, when to make an exception, and when to ask the full model to work through a problem.

Our steering specialist learned from a teacher. We programmed the handoffs. **Learning the handoff itself is the next experiment.**

[Dan Woods’s High-Mode Spectral Writes](https://github.com/danveloper/high-mode-spectral-writes) gave us a way to ask that question inside a model. If you find directions in a model that help you write a memory, could activity along those same directions tell you **when to use it**?

Imagine a model that remembers Alex climbs on Tuesdays. It should catch a scheduling conflict, let it go the week Alex cancels, and catch it again the following Tuesday. Our proposed study, **Synapse**, would test that judgment first. Eventually we want a dense model to teach its own controller how much computation each decision needs, without retraining the whole model.

[What each project has shown](docs/memory.md) · [The proposed test](docs/synapse.md) · [Two questions about spectral writes](research/spectral/README.md)

## Check the records

Run `python3 verify.py` from the repository root with Python 3.9 or later. It compares archived records offline. No weights or GPU are needed. [Source guide and limits of the check](source/README.md)

## For agents

Copy this into a coding agent with the repository open.

```text
Review Qwen Annex from the repository root. Read README.md, docs/journey.md,
docs/memory.md, docs/synapse.md and research/spectral/README.md.
Run python3 verify.py offline. Report any checks you could not run.
Using the two seed 20 journals, explain who chose the move at tick 501,
what each controller knew, and why these runs cannot establish a win rate
for learned handoffs. Cite files. Separate observations, interpretations
and proposed experiments. Then suggest one controlled test of whether
the directions used to write a memory predict when to apply it.
Keep the checkout unchanged. No model downloads or network access.
```
