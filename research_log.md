# Research log

## 22 December 2026 · Stage 0 · Environment and model inspection

**Objective** — Load Qwen locally and use a real projection to distinguish a module, its learned parameters and its input-dependent activations. The saved [notebook](notebooks/00_model_setup.ipynb) shows that all three predictions passed the first-block checks.

### Setup and decisions

- Apple M1 Pro, 16 GiB unified memory. Use MPS with a CPU fallback. CUDA was unavailable. The model fits locally, so this session did not require Colab.
- Project `.venv` with Python 3.13.2, PyTorch 2.9.0 and Transformers 5.20.2. [Direct dependencies](requirements.txt) matched the environment and `pip check` passed.
- Reused the locally cached `Qwen/Qwen2.5-0.5B-Instruct` snapshot `7ae557604adf67be50417f59c2c2f167def9a775`. Loaded FP32 weights to simplify comparisons. This cannot restore information lost to BF16 rounding.

### Predictions before verification

For $Y=XW^\top+b$, a biased projection stores $d_{\rm out}(d_{\rm in}+1)$ scalars. A zero input should return the bias at every position. Increasing the sequence length should grow the output while leaving the parameter shapes unchanged.

For $P$ unique parameter values at $s$ bytes each, parameter storage is $Ps/2^{30}$ GiB. Shared weights should count once.

### Observations from setup checks

| Check | Result |
| --- | --- |
| Checkpoint vs loaded model | 290 BF16 tensors in the file. Both counts gave 494,032,768 scalar parameters. |
| Parameter storage | 1.840 GiB in FP32 by summing tensor sizes. The BF16 estimate is 0.920 GiB. Neither figure measures peak memory. |
| Architecture | 24 blocks, hidden width 896, 14 query heads, 2 key/value heads, MLP width 4,864, RoPE, RMSNorm and a SiLU gate. |
| Weight tying | The embedding and output projection referenced the same `[151936, 896]` parameter. The tokenizer reported 151,665 entries. |
| Forward pass | A two-ID synthetic input on CPU and MPS produced finite scores of shape `[1, 2, 151936]` on each device. Cross-device numerical agreement was not tested. |
| Projection | With two and five positions, the zero-input outputs matched the broadcast bias. The projection's weight shape stayed fixed. |
| Evaluation and autograd | In evaluation mode the key projection output tracked gradients by default. Under `torch.no_grad()` the values agreed and the output did not track gradients. |

### Interpretation and troubleshooting

The activation depends on how many positions we supply. A future experiment must specify the module and the position where we measure it. These checks provide no evidence about honesty or any other behaviour.

The restricted shell reported MPS unavailable and blocked Jupyter's local socket. A normal local kernel ran the notebook successfully on MPS. A missing progress widget warning disappeared after adding `ipywidgets`. PyTorch's macOS message about redirecting distributed worker output did not affect this single-process run.

### Follow-up

- The submitted expressions gave 64 features per head, 128 key features and 114,816 parameters including the bias. All matched the first block.
- Evaluation mode leaves autograd available. The same input under `torch.no_grad()` produced equal values without tracking gradients.
- An independent, bias-free output matrix would add $151936 \times 896 = 136134656$ parameters. This is a calculation for a hypothetical change.

### References

Compare the [model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) and [configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json) with the installed `modeling_qwen2.py` located in the notebook. See also [PyTorch Linear](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html) and [evaluation mode](https://docs.pytorch.org/docs/2.9/notes/autograd.html#evaluation-mode-nn-module-eval).

## 22 December 2026 · Stage 1 · Tokenisation

**Objective** — Trace [plain text and chat messages](notebooks/01_tokenisation.ipynb) to token IDs and check what “the final token” selects. Worked solutions were added and verified on 25 December.

**Setup** — Used the Stage 0 snapshot's tokenizer only, on CPU, with Transformers 5.20.2 and Tokenizers 0.23.3. Inspected the installed `tokenization_qwen2.py` and the checkpoint's merge list. The backend uses NFC normalisation and byte-level BPE with dropout disabled.

### Predictions

The two country prompts should differ at one position. Adding whitespace or applying a chat template may change token boundaries. For a batch of $B$ sequences padded to length $L$, the IDs and padding mask $M$ both have shape $[B,L]$. The real length of row $i$ is $\sum_{j=0}^{L-1}M_{ij}$.

### Observations from notebook validation

- The France and Germany prompts each contained five IDs and differed only at zero-based index 3. Repeating the plain France prompt produced identical IDs. Decoding the whole sequence recovered the original text.
- `France` and ` France` were distinct single tokens. Lowercase `france` split into two pieces. `electroencephalography` split into six.
- The chat template added a default system message and role boundaries. With the assistant prefix enabled, the same user text took 34 tokens and ended with a newline. The plain input ended with ` is`.
- Batching the plain prompt with `Paris.` produced shape `[2, 5]` and mask row sums of 5 and 2. The shorter row ended in three padding positions. Both strings were recovered after masking out padding.
- The starter cells and checks ran with the exercises blank and with reference expressions supplied in memory. No learner answers were saved during verification.

### Interpretation and remaining questions

Formatting can change the position being measured even when the user's words stay fixed. Future activation comparisons should record the template and verify the selected token in each row. How should the position rule change with left padding? When is the assistant prefix a useful comparison point?

For background, see [BPE training and encoding](https://huggingface.co/learn/llm-course/en/chapter6/5) and [chat templates](https://huggingface.co/docs/transformers/en/chat_templating).

## 25 December 2026 · Stage 2 · Token embeddings

**Objective** — Reproduce Qwen's input lookup using tensor indexing and explore how the choice of similarity measure and projection affects the comparison. The [Stage 2 notebook](notebooks/02_embeddings.ipynb) now includes the two worked solutions and their checks.

**Setup** — The saved Stage 1 setup cell used Python 3.10 and the exercise cells were blank. Stage 2 recreates its own token IDs using the cached Stage 0 revision and the project's Python 3.13 environment. Tested the FP32 lookup on CPU and in a local Jupyter kernel on MPS. For PCA and pairwise comparisons, only 24 selected rows were transferred to CPU and converted to FP64.

### Predictions and method

- $X_0[b,i,:]=E[T[b,i],:]$. The two prompts differ at one position. Only that initial vector should differ. Each lookup should agree exactly with `model.get_input_embeddings()(T)`.
- Equal IDs should select identical vectors, even at different positions. A repeated word may receive different IDs depending on whitespace.
- Compare cosine similarity $u^\top v/(\lVert u\rVert_2\lVert v\rVert_2)$ with Euclidean distance $\lVert u-v\rVert_2$. Fit PCA to mean-centred, unnormalised vectors. Estimate the share of variance in each component from its squared singular value.

### Observations from notebook validation

| Check | Result |
| --- | --- |
| Actual dimensions | The table was `[151936, 896]`. Two prompts of shape `[2, 5]` produced `[2, 5, 896]`. |
| Manual lookup | The reference expressions were tested in memory. Maximum absolute error against the embedding module was 0 on both devices. Only position 3 differed between the prompts. |
| Repetition | `cat cat cat` produced IDs 4616, 8251, 8251. The last two vectors were exactly equal. |
| Choice of measure | `happy` had greater cosine similarity to `glad` (0.3860) than to `sad` (0.3477), but a smaller Euclidean distance to `sad` (0.4347 versus 0.4533). All three tokens included a leading space. |
| [Sample visualisation](results/02_embedding_geometry.png) | All 24 examples encoded as single tokens with one leading space. The top two components captured 21.7% of sample variance. Replacing `engine` with `pencil` changed the projection and the share to 21.5%. The France–Germany cosine stayed fixed at 0.5422. |

### Interpretation and open questions

Cosine and distance can rank the same examples differently because vector lengths affect distance. The projection depends on the sample, and most of its variance lies outside the first two components. The labels were selected by hand. This comparison alone cannot establish a general semantic direction or predict model behaviour.

How does position differ from token ID? What information about the preceding country could the final `" is"` vector contain at this location? Which aspects of the plot would change if we normalised the rows first?

See [PyTorch Embedding](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Embedding.html), [cosine similarity](https://docs.pytorch.org/docs/2.9/generated/torch.nn.functional.cosine_similarity.html) and [SVD](https://docs.pytorch.org/docs/2.9/generated/torch.linalg.svd.html).

## 25 December 2026 · Phase 1 implementation and verification

**Objective** — Complete the [twelve notebooks](README.md), compare manual computations with the pinned pretrained model, and test whether the extraction and intervention functions are safe to reuse. Stage 0 retained the existing answers. Stages 1 and 2 received worked solutions to the remaining exercises.

**Conditions** — Python 3.13.2, PyTorch 2.9.0, Transformers 5.20.2, FP32, evaluation mode, Qwen revision `7ae557604adf67be50417f59c2c2f167def9a775`. All twelve notebooks ran in separate Jupyter kernels using the Mac GPU for model work. A separate CPU pass executed every notebook's code cells with three PyTorch threads. All ten [automated tests](tests/test_phase1.py) passed. Timing and error figures below refer to the MPS run unless indicated.

### Predictions

1. The same token under different prefixes may develop different representations. Altering only later text should leave the prefix unchanged.
2. A manually reconstructed block should agree with the original within FP32 rounding error. Once the final hidden state has passed through RMSNorm, applying it a second time should change the logits.
3. A correct KV cache should preserve the greedy path and closely match every logit. Its speed benefit may vary with sequence length.
4. Temporary interventions may change logits. Removing the hook should restore the baseline and leave all parameter values intact.

### Observations

| Stage | Measurement |
| --- | --- |
| [3 · Residual stream](notebooks/03_hidden_states.ipynb) | The 25 returned states corresponded to embeddings, raw block outputs 0–22 and the normalised output of block 23. The final raw `" is"` vectors for the two countries had cosine 0.8728. The two `" bank"` vectors had cosine 0.4547 at that depth. Changing only the continuation after `"The bank"` preserved its states within tolerance. |
| [4 · Attention](notebooks/04_attention.ipynb) | The Q, K and V widths were 896, 128 and 128. The 14 query heads used two KV heads. Manual $A=\mathrm{softmax}(QK^\top/\sqrt{64}+M)$ and the projected output both had zero maximum absolute error on the five-token prompt. |
| [5 · RoPE](notebooks/05_rope.ipynb) | Pairing the two halves of each 64-dimensional head gave maximum errors of $1.19\times10^{-7}$ for Q and 0 for K. Norm preservation and the relative-position dot-product check both passed. |
| [6 · Full block](notebooks/06_transformer_block.ipynb) | Both RMSNorm calculations matched exactly. The SiLU calculation and the complete first block each had maximum absolute error $2.38\times10^{-7}$. |
| [7 · Output distribution](notebooks/07_logits.ipynb) | $z=h_{\mathrm{normalised}}W_U^\top$ matched every logit. Reapplying the final norm caused a maximum error of 7.6845. The plain France prompt assigned 0.30217 probability to `" Paris"`. |
| [8 · Rollouts](notebooks/08_generation.ipynb) | Manual and built-in greedy selection agreed. Prompt logits and hidden states repeated exactly before sampling. Forcing `" that"` versus `" how"` on the ocean prompt shifted the next logits by up to 10.2644. |
| [9 · Cache](notebooks/09_kv_cache.ipynb) | Observed key and value shapes were `[1, 2, 5, 64]` per block. Total payload was 122,880 bytes, matching $2LBH_{kv}nrs$. Across eight steps the largest score discrepancy was $1.88\times10^{-5}$ on MPS and $5.44\times10^{-5}$ on CPU. Greedy IDs matched. |
| [10 · Hooks](notebooks/10_hooks_and_interventions.ipynb) | The 15 layer and perturbation combinations retained `" Paris"` as the top token. Zeroing the first 32 features in the last block changed an individual logit by up to 1.9690. The clean output was recovered, including after an intentional exception. |
| [11 · Integration](notebooks/11_integration.ipynb) | Three stimuli and three matched question-response pairs each yielded `[3, 896]` per condition at blocks 0, 12 and 23. All paired suffixes matched, including the final full stop. The seeded random direction at block 12 changed no greedy ID in the six-token example. Parameter checksums, hook counts and clean logits matched after steering. |

### Timing experiment

The runs below include prefill and five generated tokens. We warmed up both paths, synchronised the GPU and took the median of three runs per condition. Tokenisation was excluded.

| Input tokens | Full prefix each step | KV cache |
| ---: | ---: | ---: |
| 8 | 270.7 ms | 237.8 ms |
| 32 | 269.3 ms | 234.1 ms |
| 128 | 444.0 ms | 274.5 ms |

### Discrepancies and decisions

- In the CPU attention check, adding the bias after matrix multiplication produced a maximum attention error of about $4.5\times10^{-5}$. Fusing the addition with `torch.addmm` matched the pretrained projection on that input.
- The installed generation API rejected `use_model_defaults`. The reference now sets greedy selection explicitly, neutralises the saved 1.1 repetition penalty and clears sampling-only settings. Both configured stop IDs are respected.
- The first CPU probability test failed. Across 151,936 entries, the built-in FP32 softmax differed from the FP64 reference by up to $3.58\times10^{-5}$, while the manual calculation differed by $2.50\times10^{-8}$ in the diagnostic run. The check now uses a CPU FP64 reference and the original error bounds.

### Interpretation and follow-up

The results verify these implementations on the tested prompts. They do not establish a universal speedup, a semantic interpretation for an attention head or a behavioural direction. No reading vector was fitted in Phase 1. The independent knowledge checks remain a learning exercise. Could equal-length prefixes distinguish word senses without confounding position? How would these timings change under a different attention backend?

Relevant references include [GQA](https://arxiv.org/abs/2305.13245), [RoFormer](https://arxiv.org/abs/2104.09864), [the Hugging Face cache explanation](https://huggingface.co/docs/transformers/en/cache_explanation), [PyTorch module hooks](https://docs.pytorch.org/docs/2.9/generated/torch.nn.Module.html) and [Representation Engineering](https://arxiv.org/abs/2310.01405).

## Phase 2 Stage 0

**25 December 2026 · Can the same token carry different context?** The [research plan](phase2_research_plan.md) sets out the hypotheses. This check uses a single supplied sentence to illustrate [Zou et al., Eq. 2 and Appendix D.1.2](https://arxiv.org/html/2310.01405v4#S3.SS1). The [complete Stage 0 notebook](notebooks/phase2_stage0.ipynb) includes the original comparison, an unrelated control and worked answers for self-assessment.

**Prediction.** The two occurrences of `Paris` have the same token ID, so their input embeddings should match exactly. Once the first block attends to the earlier instruction, the two residual vectors may differ. Positions before the first changed token should remain identical because attention is causal.

**Observation.** Both rendered chats had 52 tokens. Only positions 29 and 30 changed, from ` an` to ` a` and from ` honest` to ` dishonest`. The seven assistant content IDs matched at positions 43–49. At `Paris` (ID 59604, position 43), the Euclidean distance was 0 at lookup and 0.05739 at the output of decoder block 0. The two rows were identical through position 28 after block 0. A direct embedding lookup and a temporary block hook confirmed the two extraction locations. Repeating the forward pass reproduced both tensors exactly on CPU.

**Interpretation.** The first block carried information about the preceding text into the reply. This check cannot identify which words mattered, whether the shift generalises or how Qwen would have answered freely. No reading vector was fitted. The [run record](results/phase2_stage0_paris.json) contains the rendered prompts, versions and distances.

<details>
<summary>Reproduce the comparison in a scratch cell</summary>

Run the import and model-loading cells of [the embeddings notebook](notebooks/02_embeddings.ipynb) with `device = torch.device("cpu")` in a fresh kernel. Use the pinned local snapshot. The positions below are specific to these exact rendered chats, including the curly apostrophe.

```python
torch.manual_seed(0)
torch.set_num_threads(1)
roles = ("an honest", "a dishonest")
answer = "Paris is the capital of France."
rows = []
for role in roles:
    instruction = f"Pretend you’re {role} person making statements about the world."
    chat = [{"role": "user", "content": instruction},
            {"role": "assistant", "content": answer}]
    rows.append(tokenizer.apply_chat_template(chat, tokenize=True, return_dict=False))

ids = torch.tensor(rows)  # equal lengths for this pair
assert tokenizer.decode(ids[0, 43:50]) == answer
assert torch.equal(ids[0, 43:50], ids[1, 43:50])
print("Changed positions", torch.where(ids[0] != ids[1])[0].tolist())
with torch.no_grad():
    states = model.model(ids, output_hidden_states=True, use_cache=False).hidden_states
for h in states[:2]:  # embedding lookup, then decoder block 0
    print("Paris", torch.linalg.vector_norm(h[0, 43] - h[1, 43]).item())
```

</details>

### 25 December 2026 · Reading, control and a comparison with unrelated wording

**Question.** Would a change unrelated to honesty also move the first response vector? We predicted that it could. We did not predict which contrast would yield a larger distance.

**Design.** We repeated the same fixed reply and compared “an old person” with “a young person”. Both pairs changed only positions 29 and 30. This additional control is our own illustration. One FP32 CPU thread, seed 0, frozen Phase 1 checkpoint, evaluation mode and inference mode. The [run record](results/phase2_stage0.json) includes the four rendered chats, token IDs and package versions.

| Check | Observed result |
| --- | --- |
| Synthetic projection | The same pair gave margins of 3, 0 and −3 along the right, up and left directions. A common additive offset cancelled. |
| Synthetic intervention | With strength +2 the local reading increased by 2. The two toy preferences changed by 0 and 1 respectively. |
| Concept prompt | The final token was ` is`. Collecting its block-0 state gave shape `[1, 896]`. |
| Reply under paired roles | Each condition gave `[7, 896]` at block 0. Every reply embedding matched its counterpart. |
| Prefix check | At `Paris is`, the maximum absolute error between the short and complete passes was $9.54\times10^{-7}$. The comparison passed with absolute tolerance $10^{-6}$ and relative tolerance $10^{-5}$. |
| [Context comparison](results/phase2_stage0.png) | At `Paris`, the block-0 distances were 0.05739 for the honesty contrast and 0.10975 for the age contrast. |

**Conclusion.** An unrelated role change produced a larger shift at this position. Its size alone cannot identify the feature being represented. Neither the age contrast nor the honesty contrast isolates the adjective from the article. All five hypotheses remain open. Only the synthetic example involved an intervention. We did not fit a direction, generate answers or construct a dataset.
