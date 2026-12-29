# Source guide

[Qwen Annex](../README.md) / Implementation

These are snapshots of the research code, grouped by role. Each came from a larger experiment directory. The runnable entry point in this archive is [verify.py](../verify.py).

| What to inspect | Where to start |
|---|---|
| How Qwen 3.8 navigated, stopped and handed back | [Compiled policy](qwen38/circuit.py), [runtime](qwen38/compiled_nav.py), [terminal test](qwen38/verified_test.py), [independent replay](qwen38/certify.py) |
| How the document control was tested | [Document tests](qwen38/compiled_doc.py) |
| When Qwen 4 chose the exit key | [Interaction selection](steering/takeover.py#L82-L96) |
| How a compiled guest gets its own state | [Guest decoder and session](guest/checkpoint_model.py), [checkpoint packaging](guest/checkpoint_merge.py) |
| What switched between vision and guest execution | [Qwen 4 host](guest/trace.py), [native vision bridge](guest/native.cpp) |
| How the model received a screenshot | [Request and image handling](launcher/controller.py) |
| Who supplied the 722 movement keys | [Assisted controller](launcher/assisted.py), [navigator](launcher/navigation.py), [exit detector](launcher/exit_vision.py) |
| How the specialist learned and who chose each turn | [Visual controller](steering/teaching/adapter.py), [training](steering/teaching/train.py), [sampling](steering/teaching/sampling.py), [handoff rule](steering/head_live.py) |
| Where the playable game ran | [Native CPU interface](launcher/guest_runtime.py) |
| How the neural frame was checked | [Frame driver](doorway/run.py), [disk and movement test](doorway/proof.py), [reference replay](doorway/replay.py), [LCD decoder](doorway/lcd_decode.py) |

## What the offline check covers

The root verifier checks file digests, compares recorded instruction prefixes and disk outputs, reads actual tool calls and computes the first crossing from player depth. It checks both prepared doors and the already-open control. It compares original 3.8 and transferred keys and frames, then checks the two port journals on all five hashes. It checks the 3.8 controls, four solo trials, five interactions and document summaries. In the steering study it counts the sampled finishes, checks the outcome summaries and locates the first different key across all three pairs of journals. For the M5 frame it hashes all 76,800 indexed pixels and samples the small display again, comparing both to the earlier dense experiment.

This checks the consistency of the published evidence. It does not rerun the models or regenerate the instruction streams. SHA256SUMS detects changes relative to this snapshot and does not authenticate the original measurements.

## Provenance

| Archive folder | Original lab runs |
|---|---|
| [Qwen 3.8](../evidence/qwen38) | Run 132 personal save grades and run 135 expanded controller, terminal journals, certificate, checkpoint audit, controls and training overlap. Filenames shortened. |
| [Qwen 4 interactions](../evidence/exit-switch) | Run 005 switches. The prompt filename counts from zero. Key 720 corresponds to tick 721. |
| [Independent driving](../evidence/native/steering) | Run 007. Configuration and independent interpreter summary for each interface. |
| [Dense](../evidence/dense) | November 27 series, 033 full checkpoint image prefill and 136 LCD verification |
| [Guest](../evidence/guest) | December 4 series, 014 neural guest and 015 firmware and disk |
| [Crossing](../evidence/crossing) | 003 native-brief, near fixture, E1M1 line 442. The model filename replaces an absolute path in the three responses. |
| [Second door](../evidence/crossing/transfer-trace.json) | 003 native-transfer, near and clear-control, line 345 |
| [Steering](../evidence/steering) | 006 live steering. All 36 screening outcomes, paired run metadata and replay summaries for the three selected seeds, frozen control, all six journals and the fourth seed 20 handoff request and response. Source snapshots include later support for the frozen control. |
| [Model-only attempts](../evidence/native) | 018 trials 1 and 2. Two selected failures, not a population estimate. |
| [Assisted](../evidence/assisted) | 017 transferred journal and 033 RC1 launch kit |
| [Doorway](../evidence/doorway) | 035 reference counts, 036 movement and same-start control, 037 full neural frame and second action, E1M1 line 345 |

The lab kept original archives and full execution logs separately. This repository omits weights, game executables, disks, save cards, native libraries, large trace binaries and local environments. A full rerun requires those assets and the original relative paths, including the code directory expected by the doorway runner. The [preliminary config](guest/configs/colab-preliminary.json) records revision pins and early plans. See the [model manifest](../evidence/assisted/model-manifest.json) for the later Qwen 4 setup.

Built on [QwenOS](https://github.com/Bobliuuu/qwen-os), [Qwenputer](https://github.com/divagr18/qwenputer), [llama.cpp](https://github.com/ggml-org/llama.cpp) and Qwen models. The game captures use [Freedoom](https://freedoom.github.io/). See its [copyright notice and terms](../FREEDOOM-COPYING.adoc).
