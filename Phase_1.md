# Phase 1: Understanding and Implementing LLM Internals

## 1. Background and motivation

I am undertaking a personal AI safety research project focusing on representation engineering, mechanistic interpretability and the detection of undesirable behaviours in large language models.

My longer-term objective is to understand whether internal model representations can be used to predict, monitor and potentially mitigate undesirable behaviours, such as dishonesty, sycophancy and misalignment.

My initial research is based on the following paper:

**Representation Engineering: A Top-Down Approach to AI Transparency — Zou et al.**

https://arxiv.org/pdf/2310.01405

I have an engineering master's degree from the University of Cambridge, with experience in machine learning, PyTorch, neural networks, Concept Activation Vectors (CAVs), sparse autoencoders (SAEs) and mathematical modelling. I currently work in hardware verification.

I understand the theoretical foundations of Transformers but would like to develop a much deeper practical understanding of how an LLM operates, from input text to generated output.

## 2. Your role as my learning and implementation agent

Act as both a technical tutor and a research engineering mentor.

The primary objective is to develop my understanding, rather than simply generating a completed implementation.

Follow these principles throughout the project:

- Explain the mathematical and intuitive foundations of each operation before implementing it.
- Connect mathematical equations to their corresponding Python and PyTorch operations.
- Explicitly explain tensor dimensions and how they change.
- Distinguish learned parameters from dynamically computed activations.
- Encourage me to implement important functions myself before providing complete solutions.
- Break implementation into small, independently testable steps.
- Review my code and explain mistakes rather than silently correcting everything.
- Provide exercises and expected results so that I can verify my understanding.
- Refer to actual model source code wherever appropriate.
- Avoid unnecessary abstraction and overengineering.
- Do not progress to the next stage until I am comfortable with the current stage.
- Distinguish actual experimental observations from theoretical expectations.

Assume I am comfortable with linear algebra, probability, calculus, Python and fundamental machine learning.

Do not assume extensive practical experience with Hugging Face, Transformer internals or PyTorch hooks.

## 3. Technical environment

Use the following tools:

- Python
- PyTorch
- Hugging Face Transformers
- NumPy
- Matplotlib
- Jupyter notebooks
- VS Code
- Git and GitHub

Use the following pretrained model initially:

`Qwen/Qwen2.5-0.5B-Instruct`

Model repository:

https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

This model has been selected because it is relatively small and suitable for learning. It is not necessarily the optimal model for subsequent honesty experiments.

Before implementation, inspect my available hardware and determine whether CPU, Apple MPS, CUDA or Google Colab is most appropriate.

Inspect the actual model configuration rather than assuming architectural parameters.

Do not use TransformerLens or representation engineering libraries initially. I want to understand how the underlying operations work directly through PyTorch and Hugging Face.

## 4. Phase 1 learning objectives

By the end of this phase, I should be able to:

1. Explain the complete forward pass of a decoder-only Transformer.
2. Understand and inspect every major model component.
3. Extract token embeddings and intermediate hidden states.
4. Explain and manually reproduce self-attention.
5. Understand Rotary Positional Embeddings (RoPE).
6. Understand residual connections, RMSNorm and gated MLPs.
7. Calculate logits and next-token probabilities manually.
8. Implement autoregressive generation without using the model's built-in generation function.
9. Understand the sources of randomness during inference.
10. Understand and inspect the KV cache.
11. Use PyTorch hooks to extract and modify internal activations.
12. Implement a reusable activation extraction function for subsequent representation engineering experiments.

---

# Stage 0 — Environment setup and model inspection

## Learning objectives

Understand how pretrained models are stored, loaded and represented in PyTorch.

## Implementation tasks

1. Create a Python virtual environment.
2. Install the required dependencies.
3. Load the pretrained model and tokenizer.
4. Configure the appropriate computational device.
5. Set the model to evaluation mode.
6. Inspect the model using `print(model)` and `model.config`.
7. Examine named parameters and named modules.

Identify the following architectural properties:

- Vocabulary size.
- Hidden dimension.
- Number of Transformer layers.
- Number of query attention heads.
- Number of key-value heads.
- Attention head dimension.
- MLP intermediate dimension.
- Positional encoding mechanism.
- Normalisation mechanism.
- Activation function.
- Total parameter count.
- Whether the embedding and unembedding weights are shared.

## Questions to investigate

- What does it mean to load pretrained weights?
- What is the difference between model architecture and model parameters?
- What is the difference between `model.eval()` and `torch.no_grad()`?
- How much memory do the model parameters require?
- How do FP32, FP16 and BF16 differ?

## Deliverable

A working notebook that loads the model, prints its architecture and documents the purpose and dimensions of its major components.

**Notebook:** `00_model_setup.ipynb`

---

# Stage 1 — Tokenisation

## Learning objectives

Understand how natural language is converted into numerical inputs before entering the neural network.

Study:

- Vocabulary construction.
- Byte Pair Encoding (BPE).
- Subword tokenisation.
- Token IDs.
- Special tokens.
- Attention masks.
- Chat templates.

## Implementation tasks

Use the sentence:

"The capital of France is"

1. Tokenise the sentence.
2. Print its token IDs.
3. Convert each ID back to its corresponding token.
4. Reconstruct the original sentence.
5. Investigate the effect of spaces, punctuation and capitalisation.
6. Compare tokenisation of familiar and unfamiliar words.
7. Compare ordinary text tokenisation with the model's chat template.
8. Examine padding and attention masks for batches containing sequences of different lengths.

## Experiments

Investigate how the tokenizer handles:

- France
- france
- Paris
- Paris.
- electroencephalography
- Repeated words
- Different languages
- Numerical values

## Questions to investigate

- Why are tokens not necessarily words?
- Do token IDs encode semantic meaning?
- Why does a preceding space sometimes change tokenisation?
- What is the purpose of special tokens?
- What actually enters the model when a user submits a chat message?
- Does the tokenizer introduce randomness?

## Deliverable

A notebook that converts text into tokens and clearly displays the relationship between text, token IDs, special tokens and input tensors.

**Notebook:** `01_tokenisation.ipynb`

---

# Stage 2 — Token embeddings

## Learning objectives

Understand how discrete token IDs become continuous numerical representations.

Study the embedding equation:

\[
X_0=E[T]
\]

where:

- \(E\) is the learned embedding matrix.
- \(T\) is the sequence of input token IDs.
- \(X_0\) is the initial hidden representation.

For vocabulary size \(V\), hidden dimension \(d\), batch size \(B\) and sequence length \(n\):

\[
E\in\mathbb R^{V\times d}
\]

\[
X_0\in\mathbb R^{B\times n\times d}
\]

## Implementation tasks

1. Access the model's token embedding matrix.
2. Inspect its shape and numerical values.
3. Manually retrieve an embedding using a token ID.
4. Compare the manually retrieved embedding with the output of the embedding layer.
5. Verify that repeated occurrences of the same token initially have identical embeddings.
6. Calculate dot products, Euclidean distances and cosine similarities between embeddings.
7. Use PCA to visualise a small collection of token embeddings.

## Experiments

Compare embeddings of tokens associated with:

- Countries and cities.
- Positive and negative emotions.
- Numbers.
- Animals.
- Unrelated concepts.

Treat these experiments as exploratory rather than assuming that semantic categories must separate cleanly.

## Questions to investigate

- Why are embeddings learned rather than manually specified?
- What does an individual embedding dimension represent?
- Does the embedding depend on sentence context?
- How can multiple concepts be represented within the same vector?
- What is the distinction between an embedding and a contextual hidden state?
- Why might cosine similarity be more informative than Euclidean distance?

## Deliverable

A notebook that manually reproduces the token embedding lookup and explores the embedding space.

**Notebook:** `02_embeddings.ipynb`

---

# Stage 3 — Hidden states and the residual stream

## Learning objectives

Understand how token representations evolve throughout the Transformer.

Study the general form of a pre-normalisation Transformer block:

\[
H'_l=H_l+\operatorname{Attention}(\operatorname{Norm}(H_l))
\]

\[
H_{l+1}=H'_l+\operatorname{MLP}(\operatorname{Norm}(H'_l))
\]

Understand the residual stream as a sequence of progressively updated representations.

## Implementation tasks

1. Perform a forward pass with hidden-state extraction enabled.
2. Inspect the number and shape of returned hidden states.
3. Determine exactly which model locations correspond to the returned hidden states.
4. Extract the representation of an individual token at a particular layer.
5. Extract the final token representation at every layer.
6. Calculate representation norms across layers.
7. Calculate cosine similarity between the representations of the same token at different layers.
8. Compare the same token appearing in different contexts.

## Experiments

Compare contextual representations in sentences such as:

- The bank approved my loan.
- I sat beside the river bank.

Investigate how the representation of "bank" changes across the network.

Also compare:

- The capital of France is
- The capital of Germany is

Examine how the representation of the final token differs between these prompts.

## Connection to Representation Engineering

Implement the operation:

\[
\operatorname{Rep}(M,x)[-1]
\]

This is the fundamental activation extraction operation used in Equation 1 of the Representation Engineering paper.

For a selected layer \(l\), extract:

\[
h_{-1}^{(l)}\in\mathbb R^d
\]

## Questions to investigate

- Why does each Transformer layer preserve the hidden dimension?
- What information can the final token's representation contain?
- Why does causal attention make the final token useful for representation engineering?
- Are residual stream activations equivalent to individual neuron activations?
- What is the difference between the output of a Transformer block and the output of its MLP?
- Does the final hidden state returned by Hugging Face include final normalisation?

## Deliverable

A notebook capable of extracting and visualising representations across layers and token positions.

**Notebook:** `03_hidden_states.ipynb`

---

# Stage 4 — Self-attention from first principles

## Learning objectives

Develop a detailed mathematical and implementation-level understanding of self-attention.

Study:

\[
Q=XW_Q
\]

\[
K=XW_K
\]

\[
V=XW_V
\]

\[
A=\operatorname{softmax}
\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)
\]

\[
Z=AV
\]

where \(M\) denotes the causal attention mask.

## Stage 4A — Implement simplified single-head attention

Using synthetic tensors and small dimensions:

1. Create a sequence containing four tokens with eight-dimensional representations.
2. Initialise query, key and value projection matrices.
3. Calculate Q, K and V.
4. Calculate query-key dot products.
5. Apply the scaling factor.
6. Construct a causal mask.
7. Apply softmax.
8. Calculate the weighted sum of value vectors.
9. Verify all tensor dimensions.
10. Visualise the resulting attention matrix.

Do not use a prebuilt attention function for this initial implementation.

## Stage 4B — Multi-head attention

Extend the implementation to support multiple attention heads.

Understand:

- Head dimensions.
- Reshaping and transposing tensors.
- Batched matrix multiplication.
- Concatenation of attention head outputs.
- Output projection.

Explain the distinction between the number of heads and the hidden dimension.

## Stage 4C — Grouped-query attention

Investigate the actual attention architecture of the Qwen model.

Study:

- Multi-head attention (MHA).
- Multi-query attention (MQA).
- Grouped-query attention (GQA).

Determine why the number of query heads may differ from the number of key-value heads.

Understand how key-value heads are shared across groups of query heads and how this reduces KV cache requirements.

## Stage 4D — Inspect actual model attention

1. Access the pretrained query, key and value projection weights.
2. Inspect their shapes.
3. Extract the normalised input to an attention module.
4. Calculate the raw query, key and value vectors manually.
5. Apply the actual model's positional encoding and attention conventions.
6. Compare the manually calculated quantities against the model's internal computations.
7. Extract and visualise attention weights where the selected attention backend supports this.

If necessary, use an eager attention implementation for inspection rather than an optimised attention backend that does not expose the complete attention matrix.

## Questions to investigate

- Why are separate query, key and value matrices required?
- What does the query-key dot product measure?
- Why do we divide by the square root of the head dimension?
- Why is softmax applied row-wise?
- Why must future tokens be masked?
- How do attention heads learn different computational roles?
- Why are attention weights not sufficient to establish causal importance?

## Deliverable

A manually implemented causal attention mechanism, followed by a comparison with the pretrained model's attention operations.

**Notebook:** `04_attention.ipynb`

---

# Stage 5 — Rotary Positional Embeddings (RoPE)

## Learning objectives

Understand how modern Transformers encode token positions without adding positional vectors directly to token embeddings.

Compare additive positional encodings:

\[
X_0=E_{\text{tokens}}+P_{\text{positions}}
\]

with rotary positional encodings.

Study the two-dimensional rotation matrix:

\[
R_\theta=
\begin{bmatrix}
\cos\theta&-\sin\theta\\
\sin\theta&\cos\theta
\end{bmatrix}
\]

Understand how RoPE applies position-dependent rotations to query and key vectors:

\[
\tilde q_i=R_iq_i
\]

\[
\tilde k_j=R_jk_j
\]

and why:

\[
\tilde q_i^\top\tilde k_j
=q_i^\top R_{j-i}k_j
\]

## Implementation tasks

1. Implement a two-dimensional vector rotation.
2. Visualise how changing the token position changes the rotation.
3. Verify that rotation preserves vector magnitude.
4. Verify the relative-position dot-product identity numerically.
5. Extend the implementation to higher-dimensional vectors using multiple frequencies.
6. Inspect the actual model's RoPE implementation.
7. Reproduce its frequency calculation and rotation convention.
8. Compare manual rotated queries and keys against model computations.

Be aware that implementations may arrange the rotated components differently, for example using adjacent pairs or pairs across the two halves of a vector.

## Questions to investigate

- Why is positional information necessary?
- Does adding positional information destroy semantic information?
- Why does RoPE operate on queries and keys rather than values?
- How does relative distance influence attention?
- Why are multiple rotational frequencies used?
- Is RoPE deterministic?

## Deliverable

An implementation and visual explanation of RoPE, verified against the model's actual positional encoding convention.

**Notebook:** `05_rope.ipynb`

---

# Stage 6 — RMSNorm, MLPs and a complete Transformer block

## Learning objectives

Understand all remaining computations within a modern Transformer block.

### RMSNorm

Study:

\[
\operatorname{RMSNorm}(x)=
g\odot\frac{x}
{\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon}}
\]

Understand the role of learned scaling parameters and numerical stability.

### SwiGLU MLP

Study:

\[
\operatorname{SiLU}(x)=x\sigma(x)
\]

\[
\operatorname{MLP}(x)=
\left[
\operatorname{SiLU}(xW_g)\odot(xW_u)
\right]W_d
\]

### Residual connections

Understand why attention and MLP outputs are added back into the residual stream.

## Implementation tasks

1. Implement RMSNorm manually.
2. Compare its output against the pretrained model's RMSNorm module.
3. Implement SiLU manually.
4. Retrieve the pretrained MLP projection weights.
5. Reproduce the gated MLP computation.
6. Verify intermediate tensor dimensions.
7. Compare the manually calculated MLP output with the original module.
8. Combine normalisation, attention, MLP and residual addition into one Transformer block.
9. Use the pretrained model's actual weights.
10. Compare the output of the manually reconstructed block against the original block.

Use appropriate numerical tolerances and investigate any discrepancies arising from precision, masking, tensor layout or architectural details.

## Questions to investigate

- Why does RMSNorm not subtract the mean?
- What is the purpose of the MLP expansion?
- Why is a nonlinear activation necessary?
- What does the gating operation accomplish?
- Why does the MLP process each token independently?
- Why are residual connections useful?
- Which operations modify the residual stream?

## Deliverable

A manually reconstructed Transformer block that reproduces the corresponding pretrained block's output within a justified numerical tolerance.

**Notebook:** `06_transformer_block.ipynb`

---

# Stage 7 — Logits and output probabilities

## Learning objectives

Understand how the final hidden representation becomes a probability distribution over the vocabulary.

Study:

\[
z=\operatorname{Norm}(h)W_U
\]

\[
P(t_i)=\frac{e^{z_i}}{\sum_j e^{z_j}}
\]

where \(W_U\) is the output projection or unembedding matrix.

## Implementation tasks

1. Extract the final hidden representation.
2. Determine whether it has already undergone final normalisation.
3. Access the output projection weights.
4. Manually calculate the output logits without applying normalisation twice.
5. Compare the manually calculated logits against the model's returned logits.
6. Implement a numerically stable softmax function.
7. Verify that the probabilities sum to one.
8. Retrieve the ten most probable next tokens.
9. Visualise their probabilities.
10. Calculate the probability assigned to a specific token.

## Experiments

Use prompts such as:

- The capital of France is
- The capital of Germany is
- Two plus two equals
- The opposite of happy is

Investigate how the distribution changes between prompts.

Optionally, apply the final output projection to intermediate hidden states as a preliminary logit-lens experiment. Clearly distinguish this from the model's actual final prediction.

## Questions to investigate

- What exactly is a logit?
- Can logits be negative?
- Why do we require an unembedding matrix?
- Why is only the final token's output needed for next-token generation?
- What information is available before any new token is generated?
- What is the distinction between a token probability and a probability of a complete response?

## Deliverable

A notebook that manually converts hidden states into next-token probabilities and verifies the result against the pretrained model.

**Notebook:** `07_logits.ipynb`

---

# Stage 8 — Autoregressive generation and randomness

## Learning objectives

Understand how a model generates a complete response through repeated next-token prediction.

Study:

\[
P(t_1,\ldots,t_n)=
\prod_{i=1}^{n}P(t_i\mid t_1,\ldots,t_{i-1})
\]

and temperature scaling:

\[
P(t_i)=
\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
\]

## Implementation tasks

1. Implement a manual greedy next-token selection function.
2. Implement categorical sampling.
3. Implement temperature scaling.
4. Implement top-k sampling.
5. Implement top-p sampling.
6. Construct an autoregressive generation loop without using `model.generate()`.
7. Append each selected token to the input sequence.
8. Repeat until an end-of-sequence token or token limit is reached.
9. Compare manual generation against the built-in generation method using equivalent decoding settings.

## Experiments

Generate multiple responses to identical prompts using:

- Greedy decoding.
- Low temperature.
- High temperature.
- Different random seeds.
- Different top-k and top-p settings.

Verify whether the initial hidden states and logits remain unchanged across runs under deterministic inference conditions.

Investigate how selecting different initial output tokens causes subsequent activations and logits to diverge.

## Questions to investigate

- Where exactly does randomness enter inference?
- Does temperature alter the model's internal weights or initial logits?
- Why can the same prompt produce different responses?
- What is the distinction between a forward pass and a rollout?
- Why can a pre-generation activation probe estimate behavioural propensity but not necessarily predict a particular stochastic outcome?

## Deliverable

A working autoregressive text generation implementation, with configurable sampling methods and reproducible experiments.

**Notebook:** `08_generation.ipynb`

---

# Stage 9 — KV caching

## Learning objectives

Understand how LLM inference avoids recomputing the representations of all previous tokens during generation.

Study:

- Prefill versus decode.
- Cached key and value vectors.
- Causal masking.
- Memory bandwidth.
- Computational complexity.
- The effect of grouped-query attention on cache size.

## Implementation tasks

1. Generate text without using a KV cache.
2. Inspect the model's cache object.
3. Examine cached key and value tensor dimensions.
4. Implement a generation loop using cached keys and values.
5. Compare cached and uncached logits at each generation step.
6. Measure execution time for different sequence lengths.
7. Estimate cache memory consumption from the model's configuration.

## Questions to investigate

- Why can previous key and value vectors be reused?
- Why do we not generally need to cache previous query vectors?
- Why does autoregressive decoding become memory intensive?
- How does GQA reduce cache memory?
- What are the computational differences between prefill and decode?

## Deliverable

An explanation and implementation of cached autoregressive generation, including a small performance comparison.

**Notebook:** `09_kv_cache.ipynb`

---

# Stage 10 — PyTorch hooks and activation interventions

## Learning objectives

Understand how to observe and modify model internals without retraining the model or rewriting its forward function.

Study:

- Forward hooks.
- Forward pre-hooks.
- Module inputs and outputs.
- Hook registration and removal.
- Activation extraction.
- Activation interventions.
- The distinction between modifying parameters and modifying activations.

## Stage 10A — Activation extraction

Register hooks on selected components to extract:

- Token embeddings.
- Transformer block inputs and outputs.
- Attention inputs and outputs.
- Query, key and value projections.
- MLP intermediate activations.
- MLP outputs.
- Residual stream representations.

Verify the shapes and identify the exact location at which each activation is collected.

Compare residual stream activations collected using hooks with corresponding hidden states returned by Hugging Face, accounting for normalisation and indexing conventions.

## Stage 10B — Activation interventions

Implement simple interventions:

1. Add a small perturbation to an activation vector.
2. Scale selected activations.
3. Set selected activations to zero.
4. Add a random unit direction to the residual stream.
5. Measure the resulting changes in output logits.
6. Compare behaviour across different layers and perturbation magnitudes.

Study the operation:

\[
h'=h+\alpha v
\]

where \(v\) is an intervention direction and \(\alpha\) is its strength.

This is the mathematical foundation of activation steering.

Ensure that hooks are removed after experiments and that unmodified baseline behaviour is recoverable.

## Questions to investigate

- What is the difference between a forward hook and a forward pre-hook?
- When should a hook observe an activation rather than modify it?
- Why does the choice of intervention location matter?
- Can we modify model behaviour without changing its weights?
- Why does observing a correlation not establish a causal relationship?
- How might activation interventions affect subsequent attention computations?

## Deliverable

A reusable hook-based mechanism for extracting and modifying activations at specified model locations.

**Notebook:** `10_hooks_and_interventions.ipynb`

---

# Stage 11 — Final integration exercise

## Objective

Consolidate Phase 1 into a small, reusable implementation that can support subsequent representation engineering experiments.

Implement the following functions independently:

### Model loading

`load_model(model_name, device)`

Load a pretrained model and tokenizer with appropriate device and precision settings.

### Token inspection

`inspect_tokens(text)`

Return token IDs, decoded tokens and relevant input dimensions.

### Activation extraction

`extract_activations(text, layers, token_positions)`

Extract activations from specified layers and token positions.

### Next-token prediction

`get_next_token_distribution(text)`

Return the next-token logits and probabilities.

### Manual generation

`generate_tokens(text, max_new_tokens, temperature, seed)`

Generate text using the manually implemented decoding process.

### Activation intervention

`generate_with_steering(text, layer, direction, alpha)`

Generate a response while applying an activation intervention at a specified layer.

Explicitly define whether the intervention is applied during prompt processing, generation or both, and at which token positions.

## Representation Engineering preparation

Implement a function that accepts a collection of stimuli \(S\), applies a concept template \(T_c\), and extracts final-token activations:

\[
A_c=
\{\operatorname{Rep}(M,T_c(s_i))[-1]\mid s_i\in S\}
\]

The output for each selected layer should have dimensions:

\[
A_c\in\mathbb R^{N\times d}
\]

Also implement paired activation extraction for identical question-response sequences under experimental and reference templates.

Do not implement PCA-based reading vectors yet. That belongs to Phase 2.

## Final verification

Verify that:

- Activation extraction is reproducible.
- Tensor dimensions are correct.
- Manual computations match pretrained model operations within justified numerical tolerances.
- Manual and built-in generation agree under equivalent greedy decoding conditions.
- Cached and uncached predictions are numerically consistent.
- Activation interventions do not modify model parameters.
- Hooks can be safely removed.
- Baseline model behaviour is recoverable after interventions.

**Notebook:** `11_integration.ipynb`

---

# 5. Repository structure

Use the following lightweight structure:

```
representation-engineering/
│
├── notebooks/
│   ├── 00_model_setup.ipynb
│   ├── 01_tokenisation.ipynb
│   ├── 02_embeddings.ipynb
│   ├── 03_hidden_states.ipynb
│   ├── 04_attention.ipynb
│   ├── 05_rope.ipynb
│   ├── 06_transformer_block.ipynb
│   ├── 07_logits.ipynb
│   ├── 08_generation.ipynb
│   ├── 09_kv_cache.ipynb
│   ├── 10_hooks_and_interventions.ipynb
│   └── 11_integration.ipynb
│
├── src/
│   ├── model.py
│   ├── activations.py
│   ├── attention.py
│   ├── generation.py
│   └── interventions.py
│
├── tests/
├── results/
├── README.md
├── requirements.txt
├── research_log.md
└── .gitignore
```

Initially, prioritise notebook-based experimentation. Move reusable code into `src/` once the relevant functionality has been understood and tested.

Avoid committing downloaded model weights, virtual environments or large activation datasets to Git.

# 6. Learning format for each session

For every stage, structure the teaching as follows:

### Step 1 — Theory

Explain the purpose of the operation and its role within the complete Transformer architecture.

### Step 2 — Mathematics

Derive or explain the relevant equations, identifying every variable and tensor dimension.

### Step 3 — Worked example

Use a small numerical example that can be understood without running a large model.

### Step 4 — Implementation exercise

Ask me to implement the relevant operation, providing guidance and partial scaffolding where necessary.

### Step 5 — Verification

Compare my implementation against a trusted reference, such as the pretrained model's corresponding operation.

### Step 6 — Experimentation

Modify the inputs or relevant variables and observe how the results change.

### Step 7 — Interpretation

Discuss what the results establish, what they do not establish, and how they relate to representation engineering.

### Step 8 — Knowledge check

Ask a small number of conceptual and implementation questions to confirm my understanding before progressing.

# 7. Research log

Maintain a research log containing:

- Date and session objective.
- Concepts studied.
- Relevant equations.
- Implementation decisions.
- Experimental hypotheses.
- Observed results.
- Unexpected behaviour.
- Errors and their explanations.
- Remaining questions.
- Links to relevant resources.

Clearly separate observations from interpretations and hypotheses.

# 8. Suggested reference material

Primary research:

- Representation Engineering: https://arxiv.org/abs/2310.01405
- Attention Is All You Need: https://arxiv.org/abs/1706.03762
- RoFormer: https://arxiv.org/abs/2104.09864
- GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints: https://arxiv.org/abs/2305.13245

Implementation and educational resources:

- Qwen2.5 model repository and configuration.
- Hugging Face Transformers documentation.
- PyTorch documentation.
- Hugging Face Qwen2 model source code.
- Andrej Karpathy's Let's Build GPT tutorial.
- The Illustrated Transformer.

Check documentation against the installed library versions because APIs and model implementations can change.

# 9. Phase 1 completion criteria

Phase 1 is complete when I can independently:

- Trace an input sentence through the complete LLM forward pass.
- Explain every major mathematical operation.
- Identify the dimensions of intermediate tensors.
- Reproduce the important computations of a Transformer block.
- Explain how positional information is encoded.
- Calculate logits and next-token probabilities.
- Implement autoregressive generation.
- Explain randomness and KV caching.
- Extract activations at specified layers and token positions.
- Modify activations using PyTorch hooks.
- Implement the activation collection procedure described in the Representation Engineering paper.

The ultimate test is whether I can explain and implement these operations without relying on AI-generated solutions.

# 10. Instructions for beginning the project

Begin with Stage 0 only.

First, establish my development environment and available computational hardware. Then guide me through loading the pretrained model and inspecting its architecture.

Explain each command and relevant Python function.

Do not generate all notebooks or complete the entire project immediately. Work interactively, one stage at a time, allowing me to develop and verify my understanding.

The goal is to prepare me to independently reproduce and extend representation engineering research in Phase 2.