# Synapse · Can a model learn when a memory matters?

[Qwen Annex](../README.md) / Proposed experiment

Qwen 3.8’s navigator finished the level. On the port, Qwen 4 chose the decisive exit switch when the navigator brought it there. In a separate steering test, taking over a turn spoiled a successful route. The host determined when to ask in both cases. [The experiments](methodology.md) left us with a question. Can a model learn when an intervention will help?

The analogy to complementary learning systems is the difference between picking up an experience quickly and integrating it into a lasting habit more slowly. We want to separate three decisions. What is worth keeping? When should it affect behavior? Can we act on it at lower cost? The first experiment below isolates the second question.

## One memory, four decisions

In [Daniel Woods’s persona experiment](https://github.com/danveloper/high-mode-spectral-writes/blob/ef60817ce4f36aaacc833f45fcad8117b1affca8/experiments/persona_facts_64.py#L89-L90), Alex climbs on Tuesdays and Thursdays from 6:30 to 8 in the morning. Woods already tests whether a Tuesday dentist appointment conflicts with climbing. We’d extend that test with one change.

| Same person, same 7 a.m. appointment | What a useful memory should do |
|---|---|
| Tuesday, usual week | Flag the climbing conflict. |
| Wednesday, usual week | Leave the appointment alone as far as climbing is concerned. |
| Tuesday, Alex canceled climbing just this once | Honor the exception this week. |
| Following Tuesday | Flag the conflict again. |

The last two rows are the interesting pair. A permanent change could make the model forget next week’s climb. Ignoring the cancellation could make it reject a perfectly good appointment today.

## What drew us to spectral writes

Our earlier work on [guest state and control](journey.md) got us interested in when a model should switch behaviors. Woods’s [open question about selecting experiences for permanent writes](https://github.com/danveloper/high-mode-spectral-writes/blob/ef60817ce4f36aaacc833f45fcad8117b1affca8/README.md#7-open-problems--limitations) approaches the same problem from the other end.

**Could the internal directions identified while editing a memory also help predict when the edit will improve a decision?**

We could start with the directions Woods calls Recall. Before the first edited layer changes anything, we’d measure how strongly the incoming hidden state points along those directions. Then we’d check whether that signal predicts when the edit helps. The answer could be no. A good place to change a model may carry little information about when to use that change.

## The first experiment

1. **Supply the memory.** Start with a small dense model and a reversible update for a synthetic schedule. In each case, ask only whether climbing conflicts with the appointment. Keep the original weights frozen. Include exceptions in the current request. Score the final scheduling decision against a calendar, including the reason for any conflict.
2. **Let the model supply examples.** Run each development case twice, with the update enabled and disabled. Label which version helped, hurt or made no difference. If one version always wins, there’s no case for a controller on this task.
3. **Predict before acting.** Train a small controller using only signals available before the first edited layer. At the same layer, compare the fitted Recall directions against random directions of the same size and ordinary model activations. Use a basis fitted without the held-out cases. Keep the controller budget fixed.
4. **Try to break it.** Hold out people, language and exception types from controller training. Give the writer the relevant schedules. Compare against always on, always off and a calendar lookup. Count missed conflicts, invented conflicts and stale advice after corrections.

**What would count as evidence?** On held-out schedules, compare the share of correct final decisions for each controller. Report the usual week, exception week and following week separately. Keep each person’s cases together when estimating uncertainty. A controller that beats always-on edits but ties random directions would support selective use while leaving the specific value of Recall directions unproven.

If a simple lookup wins, keep it. The research question is whether the controller can learn the distinction and transfer it to a new setting, such as respecting a developer’s usual library preference while honoring an older project’s dependency rules.

[Technical note, archive calculations and CPU checks](../research/spectral/README.md)

## Two later questions

**What should become permanent?** Let the controller choose among doing nothing, keeping a temporary note and proposing a reversible update. Judge it on future outcomes. A one-week cancellation should expire. A permanent schedule change should replace the old rule. Check unrelated tasks and rollback after a clean restart.

**Can a learned habit save computation?** The original Synapse idea was to let a dense model teach a router which groups of weights it needs for each token. That requires a runtime that can skip those reads. We would time the complete system at matched quality and check that the faster path still honors the latest correction. A successful memory edit alone tells us nothing about speed.
