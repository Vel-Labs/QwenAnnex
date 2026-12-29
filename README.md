# Qwen Annex

**When should a language model take control from a skill that already works?**

Qwen 3.8’s Annex finished a saved game and handed control back. We carried its navigator into Qwen 4, then trained a second specialist to study what happens when the model disagrees with a learned skill.

[Explore the experiment ↗](https://portfolio.velcrafting.com/gallery#qwenannex/trailer) · [Research log](docs/journey.md) · [Methods](docs/methodology.md) · [Figure data](docs/figures.md) · [Roadmap](#research-roadmap) · [Agent review](#for-agents)

![Seed 20. The specialist turned left at tick 501 and reached the exit at 645. Qwen 4 chose forward at the same point. That run first died at 804 and never finished.](docs/figures/01-turn.png)

*The screenshot Qwen 4 received and the first 645 accepted keys in each run. The branches shared all five machine-state hashes through tick 500. [Reconstruct the decision](docs/methodology.md#reconstruct-tick-501)*

**The handoff mattered.** Qwen 4 operated the exit switch when the original navigator brought it there. In a separate experiment with a new steering specialist, three successful runs failed after we introduced handoffs. In both tests, the host chose when to ask.

## 1. Keeping a computation alive

We started with a question. Could Qwen leave a running program, look at an image and pick up where it left off?

We added a small computer to dense Qwen3.8-27B. Eleven extra neural layers implement its instruction set. The guest has its own state, so the host can pause it while Qwen processes an image.

![The guest emitted 42 after image processing. A changed instruction produced 43. The neural path executes guest tokens and the playable path uses a CPU and screenshots.](docs/figures/02-guest.png)

The program printed 42 on both hosts. On Qwen 4, the guest cache matched before and after the interruption. Changing one instruction made the program print 43. We also checked [firmware execution and disk I/O](evidence/guest/verified.json).

The distinction between the two paths matters. **The playable game ran on a native CPU.** We tested full neural execution separately, down to a single rendered frame. [Guest trace](evidence/guest/trace.json) · [Implementation](source/README.md)

## 2. “Finish the level for me.”

On a 16 GB M1 Pro, the first QwenAuto navigator finished a personal save of Freedoom E1M1 in 824 actions. So did a recording. **One extra Fire input defeated both.**

We expanded the navigator using 36 demonstration rollouts, including failures. During play, the compiled policy used visual landmarks, motion estimates and accepted keys. Qwen vision helped select the route and recognize the exit.

![Of ten starts, three finished with live views. Fire took 738 actions, Right then Fire took 736, and seven new inputs took 722. Replay and a frozen view failed on all three.](docs/figures/02b-navigation.png)

For the release run, we entered seven new inputs, saved and closed the process. QwenAuto resumed, played **722 actions**, recognized the exit and stopped. The test harness sent **Right** through the manual interface on turn **723**. A separate test reclaimed control after just three automatic moves.

The starting frame was new, but the area was familiar. [Training overlap](evidence/qwen38/handoff-overlap.json) · [Ten starts](evidence/qwen38/grades.json) · [Controls](evidence/qwen38/ablations.json) · [Handback](evidence/qwen38/finish.jsonl#L722-L725)

## 3. What could the system see and remember?

[QwenMirror](https://portfolio.velcrafting.com/qwenmirror) lets us compare a human view with the compact observation used by the visual controller. Here is the same doorway at both resolutions.

![The full 320 by 240 doorway frame and the 32 by 24 sample reconstructed from the guest display. One pixel in each ten by ten block is retained.](docs/figures/03-display.png)

*The neural guest produced the full frame on an M5 Max. The compact view is reconstructed from its display buffer. Qwen 4 received the full frame for the next decision.*

In this separate neural run, the first **Use** opened a two-unit gap. **Wait** from the same state left it closed. Completing the frame took about 9 hours 38 minutes of recorded guest time, with a checkpoint recovery after an interrupted attempt. Qwen chose **Use** again and the player stayed put. [Frame and follow-up](docs/journey.md#one-frame-the-long-way)

[QwenMemoryCard](https://portfolio.velcrafting.com/qwenmemorycard) tested what survived a restart. The 3.8 system learned that **B** advanced a document. We reopened it on a different manual and asked for two page advances.

| Document controls | Blank card | Saved card |
|---|---|---|
| B still works | 3 inputs | **2 inputs** |
| C replaces B | 4 inputs | 4 inputs, including a failed B |

The saved binding helped while the rule held. After the rule changed, the system found C but saved no work. Across scripted revisits, the 3.8 system found the right page 16 times out of 16. The Qwen 4 suite recorded 87 correct revisits across 45 pages. Both used external memory. [3.8 audit](evidence/qwen38/package-audit.json) · [Qwen 4 suite](evidence/assisted/module-verification.json) · [Seven kinds of memory and their evidence](docs/memory.md)

## 4. Transferring the skill to Qwen 4

We kept the release save and varied who chose the keys. These conditions answer different questions. They cannot rank the two base models.

| Who chose the actions? | What happened? |
|---|---|
| [Transferred 3.8 navigator](docs/methodology.md#the-port) | All 722 actions and the manual handback matched the original keys and frames. The two port runs also matched on five state hashes at every turn. |
| [Qwen 4 alone](docs/methodology.md#independent-driving) | **0 of 4** driving trials finished across 6,135 ticks. A separate retry repeated Forward 38 times. |
| [Navigator plus five Qwen 4 decisions](docs/methodology.md#the-exit-switch) | The navigator supplied 717 inputs. Qwen chose **Use** at 721. Without that input, the game was still running at 722. |

![The five-decision trial differed from the navigator on one key and one disk record. All 722 frames matched while RAM and CPU state differed on 149 ticks.](docs/figures/04-transfer.png)

At tick 574, Qwen chose **Wait**. The navigator had pressed **Use**. Every displayed frame still matched. Watching the replay alone would have missed the difference.

Even a successful action left room for doubt. In [two prepared door tests](docs/journey.md#the-second-door), Qwen crossed both thresholds, yet it still chose **Use** when the second door was already open.

## 5. When intervention broke a working route

We replaced the navigator with a new **172,887-parameter steering specialist**. It used 32 frozen channels from Qwen 4’s first visual projection, the last accepted key and recurrent state. It skipped the language decoder. The full model saw a screenshot at each handoff, without the specialist’s history or suggested turn.

We screened 36 seeds on one save. For the three that finished, we repeated the run with the same weights, seed and temperature. This time the host let Qwen 4 steer at four selected turns.

![The first split was at 501, 202 and 49 for seeds 20, 23 and 27. The specialist finished at 645, 693 and 736. No handoff run finished within 1,150 ticks.](docs/figures/05-pairs.png)

**None of the three handoff runs finished.** On seed 20, Qwen agreed three times before the [turn at tick 501](docs/methodology.md#reconstruct-tick-501). The specialist continued from the new scene after the override. The player first died 303 ticks later.

> **What the comparison leaves open**
>
> We selected winners, so Qwen had no opportunity to rescue a failed run. To measure whether intervention helps overall, we need unseen starts, successes and failures, comparable history, and a count of both rescues and lost finishes.

[Selection protocol](docs/methodology.md#protocol) · [Paired journals](docs/methodology.md#paired-results) · [All 36 outcomes](evidence/steering/sampling-audit.json)

## 6. Can the model learn when to defer?

We call the full model the **head**. The proposed **gut** is a smaller mechanism trained on the outcomes of the model’s own decisions. It would learn when to rely on a skill, when to intervene and which experiences should change future behavior. The Annex gave us a place to observe those decisions. The host still sets the handoff rules.

Daniel Woods’s [High-Mode Spectral Writes](https://github.com/danveloper/high-mode-spectral-writes) asks where a model can write knowledge while protecting other capabilities. That suggests an experiment we call **Synapse**.

**Can the directions that help write a memory also predict when using it will improve a decision?**

![Proposed test. A standing Tuesday commitment should trigger a conflict on Tuesday, stay quiet on Wednesday, respect a one-week cancellation and apply again the following Tuesday. These are expected answers.](docs/figures/06-synapse.png)

The idea is to let the model learn from its own outcomes. Try the same decision with a memory edit switched on and off. Where the answers differ, did the edit help or hurt? The gut would have to predict that **before** the model acts.

The longer-term goal is to train a router from a dense model’s own activations and package them together without retraining the base model. **Learned routing, internal memory edits and faster generation remain open here.**

[Synapse study design](docs/synapse.md) · [How to separate writing from protecting](research/spectral/README.md)

## Research roadmap

A check means we ran the experiment, including tests where the system failed.

**What we tested**

- [x] [Pause and resume](docs/journey.md#an-interruption) — the guest completed its program after Qwen processed an image.
- [x] [Navigate from a changed save](docs/methodology.md#the-original-qwen-38-run) — the 3.8 navigator finished three starts where replay and frozen views failed.
- [x] [Reuse and revise a control](docs/journey.md#what-else-survived-a-restart) — remembering B saved one input until the key changed.
- [x] [Transfer the navigator](docs/methodology.md#the-port) — all 723 keys and frames matched. [Qwen 4 alone](docs/methodology.md#independent-driving) finished 0 of 4 trials.
- [x] [Change who steers](docs/methodology.md#paired-results) — none of the three selected winners finished with handoffs.

**What we want to find out next**

- [ ] **When does intervention help?** On [unseen starts](docs/methodology.md#what-would-change-our-interpretation), can a learned handoff rescue more runs than it spoils?
- [ ] **What carries a new fact?** How much of a [trained spectral edit](research/spectral/README.md#1-what-carries-the-memory) still works if we remove its Recall component?
- [ ] **When should a memory matter?** Can the same directions [predict when to use the edit](docs/synapse.md#the-first-experiment) better than ordinary activations or random directions?
- [ ] **What should last?** Can the system [honor a temporary exception](docs/synapse.md#two-later-questions) without forgetting the standing rule?
- [ ] **Can experience save computation?** Can a dense model [learn which work to skip](docs/synapse.md#two-later-questions) and run faster at the same quality?

## Verify the archive

```sh
python3 verify.py --json
```

Python 3.9+ checks **99 evidence files** offline, including the recorded controls and paired journals. It needs no model weights or GPU. It checks consistency within the archive. It cannot rerun inference or independently authenticate the original measurements.

[Figure sources and rebuild instructions](docs/figures.md) · [Source map](source/README.md) · [Evidence manifest](SHA256SUMS) · [Freedoom credits](FREEDOOM-COPYING.adoc)

## For agents

<details>
<summary><strong>Copy a research review prompt</strong></summary>

```text
Read docs/journey.md, docs/methodology.md and docs/figures.md. Inspect
verify.py and run python3 verify.py --json offline. Report any failed checks.
Trace the 3.8 save, replay controls, exit and manual handback through the port.
Separate independent driving, five switch choices and four steering handoffs.
Reconstruct seed 20 at tick 501. Who chose when to ask? What could each see?
Account for the other seeds, winner selection and unequal information.
Separate the CPU game, neural frame and external document memory.
Read docs/synapse.md and research/spectral/README.md. Return an evidence table
with file citations, the strongest alternative explanation and one test that
could disprove the proposed link. Distinguish measured outcomes from plans.
Leave files unchanged. No network or model downloads.
```

</details>
