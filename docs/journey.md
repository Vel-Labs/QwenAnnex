# How we got here

[Qwen Annex](../README.md) / Research log

[Watch the overview](https://portfolio.velcrafting.com/gallery#qwenannex/trailer) · [QwenAuto](https://portfolio.velcrafting.com/qwenauto) · [QwenMirror](https://portfolio.velcrafting.com/qwenmirror) · [QwenMemoryCard](https://portfolio.velcrafting.com/qwenmemorycard)

We started with a question about continuity. Could a model leave a running program, look at something else, then pick up where it left off? Once that worked, we wanted to hand it a game we had already started and ask it to finish.

## An interruption

**November 27.** We attached a small computer to dense Qwen3.8-27B. Its instruction set was compiled into 11 additional neural layers, with its own vocabulary and working state. The host could switch between this guest and the main model.

The program was supposed to print the byte 42. Partway through, Qwen processed an image. When we switched back, the program finished correctly. In the Qwen 4 port the guest cache had the same digest before and after image processing. Changing one instruction produced 43 instead.

This gave us a place to keep a computation alive across an interruption. It says nothing yet about whether the model knew when to switch.

[Dense checkpoint record](../evidence/dense/prefill.json) · [Qwen 4 trace and control](../evidence/guest/trace.json) · [Firmware and disk tests](../evidence/guest/verified.json)

## Finish the level for me

**November 30 · Qwen 3.8 on a 16 GB M1 Pro.** The first QwenAuto route learned from a demonstration starting at our exact personal save. It finished E1M1 in 824 actions. So did blind replay. Adding a single Fire input defeated both. We needed to move the starting point and see whether watching the screen made a difference.

We expanded the navigator’s landmark library using 36 training rollouts, including failures. A movement model read successive screens. Accepted keys updated its estimate of heading and velocity. Nearby visual landmarks helped correct its location. Qwen vision supported route selection and exit recognition. The compiled navigator made the movement decisions. The base language model did not plan 722 moves.

1. **Create a new handoff.** Boot QwenOS and Freedoom. Replay 83 recorded player inputs, then enter Back, Back, Right, Right, Forward, Forward, Left. Save and close the process.
2. **Reopen and delegate.** The terminal test sent “finish the level for me.” QwenAuto chose 722 actions from the resumed game, recognized the intermission screen and stopped. The manual interface accepted Right on turn 723. In a separate copy, the tester could take back control after just three automatic moves.
3. **Challenge the result.** The expanded controller finished 3 of 10 starts on this familiar level. On those three starts, neither replaying the demonstration nor freezing the screen finished. The seven-key start was unseen but only 2.47 map units from the nearest training start.

[Original save comparison](../evidence/qwen38/personal-grades.json) · [Release journal](../evidence/qwen38/finish.jsonl#L722-L725) · [Terminal test](../source/qwen38/verified_test.py#L17-L29) · [Ten starts](../evidence/qwen38/grades.json) · [Replay and frozen controls](../evidence/qwen38/ablations.json)

## What else survived a restart?

**QwenMemoryCard.** The same 3.8 package learned that B advanced a document. Reopened on an unfamiliar manual, it needed two inputs for two advances, versus three with a blank card. When the control changed, it discarded B and found C. Both conditions took four inputs. It indexed nine pages and matched all 16 scripted revisits, taking nine extra looks. The binding lived in external saved state. In the Qwen 4 suite, five documents covered 45 pages and 87 correct revisits.

**QwenMirror.** We compared the 320 × 240 guest display with the 32 × 24 observation. The dense experiment used scripted Use and Wait. The later neural guest test let Qwen 4 pick the key and produced a full frame. The playable level ran on a packed CPU backend. The distinction matters when comparing render time and model decisions.

[3.8 checkpoint and document audit](../evidence/qwen38/package-audit.json) · [Qwen 4 module results](../evidence/assisted/module-verification.json) · [Display verification](../evidence/dense/verification.json) · [Neural frame](#one-frame-the-long-way)

## December 4 · A door we could measure

A full neural frame was costly, so the playable setup used a native CPU backend. It let us test decisions quickly. We could also run an independent RISC-V interpreter over the same inputs and compare the resulting machine state.

On a prepared approach to one door, Qwen 4 got a small screenshot, recent actions, three tools and a prompt that described how to cross. It selected Use, Wait and Walk. The host turned those choices into 1, 32 and 16 game ticks. The player passed the far edge on tick 43. Removing Use prevented the crossing.

The prompt gave strong guidance. This demonstrates a model choosing working controls in a bounded situation. It leaves open how much the model inferred from vision alone.

[Prompt](../evidence/crossing/request-tool-0.json) · [Choices and all 49 ticks](../evidence/crossing/trace.json) · [Counterfactual](../evidence/crossing/oracle.json)

## The second door

Would the same sequence work somewhere else? We lined the player up with another door on the same level and gave Qwen the same tools. It chose Use, Wait and Walk again. The player crossed on tick 45. Removing Use again prevented the crossing.

There was a catch. When we started with that door already open, the first choice was still Use. The second crossing shows the routine worked in two prepared settings. We still need to know whether Qwen recognized when it could skip a step.

[Second approach](../evidence/crossing/transfer-trace.json) · [Replay without Use](../evidence/crossing/transfer-oracle.json) · [Already open](../evidence/crossing/open-control.json)

## The longer route

**December 4–6 · Qwen 4.** The first question was whether the working skill survived the port. It did. The transferred 3.8 navigator regenerated all 722 movement keys and output frames. In the release candidate, Qwen 4 vision recognized intermission and the harness tested manual Right. The two port journals match on all five machine hashes across 723 ticks. The original 3.8 terminal journal lets us compare keys and frames directly.

| Restored save | Before Use, tick 721 | Intermission, tick 722 |
|---|---|---|
| ![Release start](../evidence/assisted/release-start.png) | ![Exit switch](../evidence/exit-switch/key-720.png) | ![Intermission](../evidence/exit-switch/final.png) |

*Screens from the port. The original 3.8 run and the five-interaction trial shared the same starting view and all 722 output frame hashes.*

What happened when we gave Qwen 4 more authority? It chose the decisive exit switch when the navigator brought it there. Given the whole drive, it finished none of four trials. In separate tests it declared success before moving, then repeated Forward 38 times under a revised prompt.

[Transfer comparison](../evidence/assisted/transfer-check.json) · [Switch decision](methodology.md#the-exit-switch) · [Independent driving](methodology.md#independent-driving) · [Release check](../evidence/assisted/assisted-verification.json)

## Who gets the next turn?

[Methodology and all three paired results](methodology.md) · [Verify the first disagreement](methodology.md#reconstruct-tick-501)

In a separate experiment we trained a small steering controller on demonstrations from a teacher that knew the map and an earlier route. During play it saw only the current 32 × 24 screen and its own last accepted key, with a recurrent state to carry history. It used 32 frozen channels from Qwen 4’s first visual projection and 172,887 trainable parameters. It skipped the rest of the vision stack and the language decoder.

We tried [36 random seeds](../evidence/steering/sampling-audit.json) from one save on the familiar level, cycling three sampling temperatures. Three reached the exit. We repeated those three successes in the packaged game, then tried each again with a twist.

At the first proposed turn on or after ticks 49, 201, 351 and 501, the host gave Qwen 4 the screenshot and a choice of left, right or forward. It hid the specialist’s proposal. Qwen’s answer became the next key. The specialist then continued from what actually happened.

| Selected seed | Specialist alone reached the exit | With four handoffs to Qwen |
|---|---:|---|
| 20 | [Tick 645](../evidence/steering/visual-seed20/oracle.json) | [No exit in 1,150 ticks](../evidence/steering/hybrid-seed20/oracle.json) |
| 23 | [Tick 693](../evidence/steering/visual-seed23/oracle.json) | [No exit in 1,150 ticks](../evidence/steering/hybrid-seed23/oracle.json) |
| 27 | [Tick 736](../evidence/steering/visual-seed27/oracle.json) | [No exit in 1,150 ticks](../evidence/steering/hybrid-seed27/oracle.json) |

**Seed 20 lets us follow a single disagreement.** Qwen agreed on the first three turns. Through tick 500 the keys and all five state hashes matched. At tick 501 the specialist sampled left. Qwen saw the same scene, without the specialist’s history, and chose forward. The specialist’s original run finished. The branch that went forward died on tick 804. Subsequent actions depended on each branch’s own observations.

[Scene](../evidence/steering/hybrid-seed20/steer-501.png) · [Prompt](../evidence/steering/hybrid-seed20/steer-501-request.json) · [Answer](../evidence/steering/hybrid-seed20/steer-501-response.json) · [Specialist log](../evidence/steering/visual-seed20/turns.jsonl#L501) · [Handoff log](../evidence/steering/hybrid-seed20/turns.jsonl#L501)

Choosing only known winners gave Qwen no opportunity to rescue a failure. We need both kinds of example to train or judge a handoff policy. We also [froze the screen](../evidence/steering/frozen-seed20/oracle.json) on seed 20 and lost the finish. We haven’t compared the frozen Qwen filters with matched random filters, so their specific contribution remains unknown.

## One frame the long way

**December 8–9.** We returned to the neural guest on an M5 Max, at a different door from the crossing above.

1. Qwen chose Use. After 55,083 guest tokens the gap rose from zero to two map units. Waiting from the identical starting state left it at zero.
2. We replayed that first choice through the full render. The first attempt exited with status 137. A checkpoint at token 2,424,832 let us resume. The completed frame took 2,759,852 guest tokens and 1,189 disk reads. Recorded guest time was about 9 hours 38 minutes, excluding repeated work.
3. Qwen received the resulting screen and chose Use again. This was a fresh decision. The next 119,545 guest tokens took the game through the player update. The player stayed at (2256, 280).

![The actual 320 by 240 frame supplied to Qwen after the first Use](../evidence/doorway/after-use.png)

*The door has only just started to rise. The next decision produced no displacement.*

The lab independently replayed both token streams and checked the RAM digests, player position and displayed pixels. A guest token encodes machine execution. These numbers are not text-generation rates. The game program drew the scene through the compiled guest.

[Use](../evidence/doorway/live.json) · [Wait](../evidence/doorway/wait-control.json) · [Frame](../evidence/doorway/frame-verified.json) · [Next prompt](../evidence/doorway/next-request.json) · [Answer](../evidence/doorway/next-response.json) · [Outcome](../evidence/doorway/outcome.json)

## December 19 onward · The next decision

Watching Daniel Woods run Qwen and Muse locally on an M3 Max got us thinking about the cost of each decision. Could a dense model observe its own activity and teach a smaller network which computations it could safely skip?

Then Woods published [High-Mode Spectral Writes](https://github.com/danveloper/high-mode-spectral-writes). He’d written facts into a model and left open how to select which experiences deserve to stay. Our game gave us the other half of that question. Even when the right skill is available, what tells the model to use it?

[Continue to Synapse →](synapse.md)
