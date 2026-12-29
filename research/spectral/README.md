# A question for the editor and the router

[Synapse](../../docs/synapse.md) / Technical note

Daniel Woods’s [High-Mode Spectral Writes](https://github.com/danveloper/high-mode-spectral-writes/tree/ef60817ce4f36aaacc833f45fcad8117b1affca8) fits directions in a model’s hidden state and restricts which changes training can make. Our earlier Synapse question was how a model might learn when to use a capability. The two ideas meet at a testable question.

**If a direction helps store a fact, does it also help predict when that fact will matter?**

## 1. What carries the memory?

**How much of the recall gain comes from writing along particular directions, and how much comes from protecting other directions while the model learns?** Both could contribute.

Woods already [trained a narrow Recall-only edit and a broader one](https://github.com/danveloper/high-mode-spectral-writes/blob/ef60817ce4f36aaacc833f45fcad8117b1affca8/README.md#L152-L169). The narrow result shows that those directions can carry a write. We want to know how much the broader edit actually depends on them.

The broad writer protects five fitted groups of directions. The remaining space includes 128 designated Recall directions and thousands of others. Using the final persona logs and interpreting both reported norms as comparable Frobenius norms gives these estimates.

| Model | Available output dimensions | Recall share of squared update norm | Uniform reference |
|---|---:|---:|---:|
| Muse | 6,016 | 2.62% | 2.13% |
| Qwen | 4,480 | 3.52% | 2.86% |

A small component could have a large effect. Take one successful update D and its orthonormal Recall basis R. Split it into C = R Rᵀ D and the remainder D − C. Compare the original model, the whole edit, C alone and the remainder alone. Repeat with random directions of equal rank inside the permitted space, then match the amount removed. This asks what the trained update uses. Training a new narrow update answers a different question.

To isolate protection, repeat training with the same input key lock, examples, optimization budget and writable width. Compare the five fitted protected bands with random protected directions of equal rank that also leave Recall available. Score new facts, earlier facts and unrelated behavior. A benefit on unrelated behavior could coexist with a small effect on new recall.

## 2. Can the model tell when to use it?

**Before the edit acts, could those same directions distinguish a real scheduling conflict from a one-week exception?** Test the usual Tuesday, the canceled session and the following Tuesday. Grade the actual scheduling decision, even when the model mentions the right facts.

Train equal-size controllers on pre-edit features to predict when enabling the edit helps. Compare Recall, random and general hidden-state features. Include explicit overrides. A negative result would tell us to separate the geometry of learning from the decision to act.

## What we checked locally

We inspected the published results, without rerunning the large models. The intended category ranked first in 48 of 48 held-out knockout rows and 46 of 48 out-of-distribution rows. In one useful counterexample both models retrieved the correct gym name while giving the wrong schedule. We want the next test to grade the decision that follows recall.

All four upstream tests passed on CPU. In the tiny end-to-end fixture the fitted operators were zero. The public implementation skips the last prompt position, which matters for that toy model. We also observed additional drift after BF16 storage compared with the internal FP32 accumulator. Neither diagnostic measures the effect on the larger models.

[Recalculated metrics](results_audit.txt) · [CPU results](cpu_results.txt)

To repeat the checks, use a separate, reviewed checkout of Woods’s commit ef60817ce4f36aaacc833f45fcad8117b1affca8. The first script reads JSON using the standard library. The second executes the upstream tests and needs PyTorch, locally 2.11.0.

```sh
python3 audit_results.py /path/to/high-mode-spectral-writes
python3 cpu_checks.py /path/to/high-mode-spectral-writes
```

Relevant precedents include [WISE](https://arxiv.org/abs/2405.14768) for routing between base and edited knowledge, [SEAL](https://arxiv.org/abs/2506.10943) for learning self-edits from outcomes, and [Deja Vu](https://proceedings.mlr.press/v202/liu23am.html) for predicting computation that can be skipped. The joint test above is proposed.
