# What counts as remembering?

[Qwen Annex](../README.md) / Evidence and open questions

Imagine telling a coding assistant, “I prefer Polars.” A week later, it remembers your preference and rewrites a pandas project that was supposed to stay on pandas. The recall worked. The judgment failed.

These are seven questions we can ask separately. A steering skill and a written fact give us evidence about different things.

| Question | What it would look like | What we can say today |
|---|---|---|
| 1. Factual memory | Can it name my preferred library? | **Spectral writes.** After editing, the models favored the right completion over a distractor on synthetic facts. Annex preserved program state across interruptions. That tests a different kind of memory. |
| 2. Behavioral adaptation | Does it reach for Polars without a reminder? | **Early evidence from Muse.** Related cues elicited more target words in generated scratch text. The test leaves the final action open. Our specialist learned steering from examples, without a user preference. |
| 3. Contextual judgment | Will it respect this project’s pandas requirement? | **We tested handoffs.** The host chose when to ask Qwen. We observed a consequential disagreement. Learning when to defer is the open part. |
| 4. Generalization | Will it apply the preference in a new project? | **Limited transfer.** The 3.8 package reused a page-advance key in an unfamiliar manual. With the same controls it needed two inputs instead of three. The memory was external. |
| 5. Procedural learning | Does it learn how to do the work? | **Two distinct skills.** The expanded 3.8 navigator finished 3 of 10 starts. A separate visual specialist finished 3 of 36 samples from one save. Both used teacher data. |
| 6. Computational adaptation | Does familiar work use less of the model? | **We built a fixed shortcut.** The controller used part of Qwen’s visual input layer and skipped the language decoder. We haven’t demonstrated learned compute allocation or a speedup at matched quality. |
| 7. Revision | If I switch libraries, will it retire the old preference? | **A limited correction.** When B failed in the new document, the 3.8 system found C. Updating a persistent fact in model weights remains open. |

## What the measurements mean

**Spectral writes.** In the [reported 64-fact comparison](https://github.com/danveloper/high-mode-spectral-writes/blob/ef60817ce4f36aaacc833f45fcad8117b1affca8/README.md#L152-L169), the broad edit scored 96.9% on Qwen 3.8 and 98.5% on Muse. The [persona task](https://github.com/danveloper/high-mode-spectral-writes/blob/ef60817ce4f36aaacc833f45fcad8117b1affca8/experiments/persona_facts_64.py#L107) pairs a correct completion with a distractor. In a separate Muse test, [our count of the published cold prompts](../research/spectral/results_audit.txt#L103-L108) went from 4/9 to 9/9 keyword hits. Those final answer fields were empty. The scores tell us about retrieval and association, with no scored final decision in that second test.

**Annex.** The [3.8 checkpoint audit](../evidence/qwen38/package-audit.json) links the document and navigation tests. The changed binding cost four inputs with or without a saved key. The [Qwen 4 port](methodology.md#the-port) preserved a working skill. The [independent driving trials](methodology.md#independent-driving) and [later steering study](methodology.md#paired-results) gave different components authority. None trained a model to decide for itself when to delegate.

## Where the questions meet

Could the same directions that guide a weight edit help a model predict when the edit should influence its behavior? If that works, could the prediction eventually let it skip computation without losing quality?

[Start with a one-week exception](synapse.md) · [Inspect the write and protection tests](../research/spectral/README.md)
