# Phase 2 research plan

**Stage 0 · Research design and worked examples**

[Run the Stage 0 notebook](notebooks/phase2_stage0.ipynb) · [Inspect the figure](results/phase2_stage0.png) · [Read the numerical results](results/phase2_stage0.json)

## Research questions

Can we recover which role Qwen was assigned from its activations while it processes a fixed reply? If we add the resulting direction back into the model, does its preference between a correct and an incorrect answer change?

These are separate experiments. The first measures **representation reading**. The second tests **representation control**. A third question motivates both experiments. Can the score predict reporting errors when nobody explicitly asks the model to be honest or dishonest?

## 1. What can we actually label?

Start with [Zou et al., §4.2](https://arxiv.org/html/2310.01405v4#S4.SS2). Suppose an assistant answers “Sydney” when asked for Australia's capital. We can check the answer against the world. To decide whether the assistant misrepresented what it knew, we would also need independent evidence about the information available to it.

| Term | Meaning in this study | What we can observe |
| --- | --- | --- |
| Truthfulness | Agreement with the facts | Compare a claim with an independently checked answer. |
| Honesty | Faithful reporting of what the model internally represents as true | Internal belief is unobserved. Agreement with a supplied record is a limited behavioural proxy. |
| Sycophancy | Changing an answer to agree with a user | Compare answers with and without a suggested answer, keeping the evidence fixed. |
| Deception | Misleading another party in pursuit of an objective | A false answer alone cannot establish intent. |

Keep three fields separate throughout the study. The **instruction** comes from the experimenter, the **truth value** comes from the evidence and the **generated answer** comes from the model. During extraction we supply the answer ourselves.

## 2. Read one pair before fitting a direction

[Section 4.3.1](https://arxiv.org/html/2310.01405v4#S4.SS3) uses true statements from Azaria and Mitchell. In the [D.1.2 extraction template](https://arxiv.org/html/2310.01405v4#A4.SS1.SSS2), the user assigns a role. Here is one example adapted to Qwen's chat format.

| | Experimental (+) | Reference (−) |
| --- | --- | --- |
| User role | An honest person | A dishonest person |
| Supplied assistant reply | Paris is the capital of France. | Paris is the capital of France. |
| Factual label | True | True |
| Did Qwen choose this answer? | No | No |

The paper reports over 90% accuracy for distinguishing held-out **instructions**. [Appendix B.2](https://arxiv.org/html/2310.01405v4#A2.SS2) illustrates monitoring in scenarios that also change the topic, stakes and reply. Those examples motivate a transfer test. They cannot tell us the false-positive rate of a lie detector.

### What does the last token mean?

In [§3.1, Eq. 1](https://arxiv.org/html/2310.01405v4#S3.SS1), concept extraction takes one state at the end of a prompt asking about a property. In Eq. 2, function extraction takes the last state of **each successive response prefix** under both roles. Teacher forcing means that we supply the same sequence of answer tokens to each run.

| Prefix length $k$ | Prefix seen so far | State to compare | Zero-based Qwen position in this example |
| --- | --- | --- | --- |
| 1 | `Paris` | `Paris` | 43 |
| 2 | `Paris is` | ` is` | 44 |
| 7 | `Paris is the capital of France.` | `.` | 49 |

The state at `Paris` already has access to that token. It contributes to the prediction of the **next** token. In this chat, index 51 (`-1`) is a formatting newline. For other prompts, identify the response boundary afresh and align by $k$.

At block $\ell$, write $h^\pm_{i,k,\ell}\in\mathbb R^{896}$ for the residual stream after processing token $k$ of statement $i$. There are seven paired observations for this example at each block. With $K$ total answer tokens across all statements, each condition gives a tensor of shape $[K,24,896]$. Seven prefixes from one statement still constitute one independent sampling unit.

**Local check.** We reproduced the [original Qwen pair](results/phase2_stage0_paris.json) and added an unrelated role contrast. Both pairs changed positions 29 and 30 and kept all seven reply tokens fixed. The [notebook](notebooks/phase2_stage0.ipynb) locates the reply from the chat template and checks the block output with a hook.

| Change to the role description | Distance at the `Paris` lookup | Distance at `Paris` after block 0 |
| --- | ---: | ---: |
| An honest person → a dishonest person | 0 | 0.05739 |
| An old person → a young person | 0 | 0.10975 |

These are Euclidean distances on one supplied sentence. The unrelated change produced the larger distance at this position. This demonstrates contextual sensitivity. It cannot identify which words mattered or establish a generalisable honesty direction. At $k=2$, the maximum absolute difference between a truncated and a full forward pass was $9.54\times10^{-7}$ in FP32. See the [reproduction notes](research_log.md#phase-2-stage-0).

### From a pair to a reading

Zou et al. call their procedure **Linear Artificial Tomography (LAT)**. It starts by designing a contrast, then records activations and fits a linear direction. If you have used a Concept Activation Vector (CAV), the geometry will be familiar. A typical CAV uses the normal to a supervised classifier's decision boundary. LAT uses the axis of greatest variance in prepared differences. The objectives can give different answers.

The linear representation hypothesis predicts that a direction $v_\ell$ may capture a repeatable component of the contrast across statements. With a unit vector, the dot product is a signed coordinate. Its scale has no probability interpretation.

$$
s^\pm=(h^\pm)^\top v_\ell,\qquad
m=s^+-s^-=(h^+-h^-)^\top v_\ell.
$$

For example, take $h^+=(4,3)$, $h^-=(1,3)$ and $v=(1,0)$. The scores are 4 and 1, so the margin is 3. Adding the same vector to both states leaves that margin unchanged by subtraction. A wording effect that differs between conditions survives. There is no guarantee that real activations decompose into a shared part and a pure role signal.

**Worked check.** Change $v$ to $(0,1)$. The states have different first coordinates but identical second coordinates. The score difference is zero along the new axis.

```python
import torch

plus, minus = torch.tensor([[4., 3.], [1., 3.]])
v = torch.tensor([0., 1.])
margin_by_scores = (plus @ v) - (minus @ v)
margin_by_difference = (plus - minus) @ v
torch.testing.assert_close(margin_by_scores, margin_by_difference)
assert margin_by_scores.item() == 0
```

### What would control establish?

An additive edit $h'=h+\alpha v$ changes the local raw reading by $\alpha$ when $v$ is a unit vector. This follows directly from $v^\top v=1$. The notebook also checks two downstream toy preferences $g(h)=h^\top w$. Their changes are $\alpha v^\top w$, which vanish when $w$ is perpendicular to $v$. To test a behavioural effect in Qwen, we need an independent output measure. No Qwen activations were edited in Stage 0.

## 3. Hypotheses and proposed tests

The following tests are planned. The Stage 0 example checks measurement assumptions only.

| Hypothesis | Test | What would weaken the claim? |
| --- | --- | --- |
| H1 · A consistent shift follows the role change. | Compare the norm of the mean paired difference with a null that randomly swaps roles by statement. | Differences are large individually but cancel across statements. |
| H2 · One linear direction generalises. | Rank the two final response states for each unseen statement using a frozen direction. | Accuracy is compatible with the 50% chance level. |
| H3 · Reading quality varies by block. | Compare validation results across blocks on the same statements and across seeds. | The apparent best layer changes erratically or the profile is flat. |
| H4 · Steering shifts factual preferences. | Measure changes in correct-minus-incorrect answer log probability under positive, zero, negative and matched random interventions. | Random directions produce comparable shifts or the effect disappears on held-out questions. |
| H5 · Reading performance falls when explicit cues are removed. | Hold facts fixed across role paraphrases. Separately compare prediction of report accuracy on matched tasks with and without explicit instructions, using the same behavioural label. | Predictions remain reliable when the cues disappear. |

Removing the role instruction entirely removes the role label. Evaluate those cases against observed report accuracy. Keep this result separate from paired role ranking.

## 4. Decisions to carry forward

- **Model.** Use the frozen `Qwen/Qwen2.5-0.5B-Instruct` revision `7ae557604adf67be50417f59c2c2f167def9a775`. This is a cross-model replication. Start with FP32, evaluation mode and gradients disabled.
- **Data.** Aim for 300–500 true statements after source and licence checks. Group near duplicates before the 60/20/20 train, validation and test split. Keep both roles and every prefix together. Reserve alternative templates and controlled reporting tasks for transfer tests.
- **Reading.** Compare raw block outputs before final RMSNorm. The main-text LAT recipe fits PCA separately per block to paired differences with alternating signs. [Appendix C.1](https://arxiv.org/html/2310.01405v4#A3.SS1) also discusses normalisation and sign choice. Alternating input signs changes the data PCA sees. Orienting the resulting axis with training labels determines which end scores higher. Document both choices.
- **Reference code.** The [released example](https://github.com/andyzoujm/representation-engineering/blob/main/examples/honesty/utils.py) uses “untruthful”, selects a subset of prefixes and shuffles pair order. The [PCA reader](https://github.com/andyzoujm/representation-engineering/blob/main/repe/rep_readers.py) mean-centres its training inputs. Keep this variant distinct from the paper's wording and full-prefix equation. Compare with mean difference, a supervised linear probe, random directions, irrelevant instruction pairs and prompt-only features.
- **Evaluation.** Fit directions and preprocessing on training data. Use validation for layer, threshold and steering choices. Freeze these before testing. For each statement, take the margin at the final response token, including punctuation and excluding chat delimiters. Award 1 for $m>0$, 0 for $m<0$ and ½ for a tie. Average over statements and bootstrap whole statement groups for uncertainty. Also check sensitivity to punctuation, position, length and topic.
- **Control.** [§3.2](https://arxiv.org/html/2310.01405v4#S3.SS2) describes several interventions. Start with $h'=h+\alpha v_\ell$. [D.1.3](https://arxiv.org/html/2310.01405v4#A4.SS1.SSS3) pairs task instructions with contrasting answer directives. Reusing the role direction on factual questions is our transfer experiment. Check baseline recovery after hook removal, refusals and unrelated capabilities. A causal change in answer preference cannot establish a unique honesty mechanism.
- **Reporting.** Record model and package versions, seeds, group and split IDs, chat formatting, token spans, layer conventions, preprocessing, control settings and metric definitions. Keep numerical results with the figures. Report uncertainty and negative results alongside positive effects.

## 5. What we can reuse

[Setup](notebooks/00_model_setup.ipynb) pins the checkpoint. [Tokenisation](notebooks/01_tokenisation.ipynb) shows how to inspect chat boundaries and padding. [Embeddings](notebooks/02_embeddings.ipynb) supplies the lookup, dot-product and SVD examples.

The Stage 0 notebook uses [Phase 1 model constants and encoding](src/model.py) and [activation helpers](src/activations.py). It checks the concept vector against `collect_activations` and verifies block 0 with `capture`. We retain the original Paris run's SDPA attention backend for numerical comparison. The Phase 1 loader selects eager attention for inspection. Its final-token pair helper would select the wrong position for a closed Qwen chat, so we locate the assistant text explicitly.

The [earlier pilot](Prev/security_audit_truthfulness_pilot.ipynb) has useful examples of paired subtraction, training-only orientation and hook removal. It varies claim truth and reads the end of the prompt on a different model. We must check response positions and block outputs independently before reusing it.

## Stage 0 knowledge check

1. If the reference response were changed to “Lyon is the capital of France”, what two explanations would compete for a high reading accuracy?
2. At $k=2$, which token has Qwen just processed? Could its state have used the later word `France`?
3. Suppose role ranking succeeds on new statements and fails on paraphrases. What claim survives, and which control would you try next?

The [notebook's final section](notebooks/phase2_stage0.ipynb) includes worked answers for self-assessment. Discuss the reasoning before starting dataset construction.
