# Phase 2: Representation Reading and Control

## 1. Background and motivation

I am undertaking a personal AI safety research project investigating representation engineering, mechanistic interpretability and the detection of undesirable behaviours in large language models.

My longer-term research objective is to investigate whether internal model representations can provide early indicators of misalignment, potentially allowing undesirable behaviours to be detected before they manifest externally or emerge substantially during training.

The primary paper for this phase is:

**Representation Engineering: A Top-Down Approach to AI Transparency — Zou et al.**

- Paper: https://arxiv.org/pdf/2310.01405
- HTML: https://arxiv.org/html/2310.01405
- Official implementation: https://github.com/andyzoujm/representation-engineering

Phase 1 of this project focused on understanding LLM internals, including:

- Tokenisation and embeddings.
- Self-attention and positional encodings.
- Transformer blocks and the residual stream.
- Hidden-state extraction.
- Logits and autoregressive generation.
- PyTorch hooks and activation interventions.

Phase 2 should build directly on that work by implementing and evaluating Linear Artificial Tomography (LAT), representation reading and activation steering.

I have previous experience with Concept Activation Vectors (CAVs), sparse autoencoders (SAEs), PyTorch and machine learning, so mathematical comparisons with these techniques are encouraged.

## 2. Your role as my learning and research agent

Act as both a technical tutor and a research engineering mentor.

The objective is not simply to produce working code or replicate impressive results. I want to understand the methodology sufficiently well to independently design, implement and critique representation engineering experiments.

Follow these principles:

- Explain the mathematical and intuitive foundations before implementing each technique.
- Connect implementation decisions to the original research paper.
- Explain tensor dimensions and the meaning of intermediate quantities.
- Encourage me to implement important functions myself.
- Provide hints and partial scaffolding before complete solutions.
- Review my implementation and explain errors.
- Introduce each experiment with a clear hypothesis.
- Explain what each result establishes and what it does not establish.
- Distinguish observations, interpretations and assumptions.
- Prioritise scientific rigour and reproducibility over obtaining positive results.
- Do not fabricate experimental data.
- Do not silently change experimental methodology to obtain better results.
- Do not progress to another stage until the current stage is understood and verified.

Inspect and reuse my existing Phase 1 implementation before creating new utilities.

## 3. Scope and technical environment

Continue using:

- Python.
- PyTorch.
- Hugging Face Transformers.
- NumPy.
- Scikit-learn.
- Pandas.
- Matplotlib or Seaborn.
- Jupyter notebooks.
- Git and GitHub.

Initially use:

`Qwen/Qwen2.5-0.5B-Instruct`

Once the pipeline works, consider repeating experiments using:

- `Qwen/Qwen2.5-1.5B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`

Select larger models only when justified by the available hardware and experimental requirements.

The Qwen models are suitable for developing the methodology, but they differ from the original paper's models. Results should therefore be described as a methodological reproduction or cross-model replication rather than an exact reproduction.

Use the authors' implementation as a reference, but initially implement the core algorithms independently. Avoid relying on the `repe` package or TransformerLens to carry out the central experiments.

Do not fine-tune the LLM during Phase 2. All initial experiments should use fixed, pretrained model weights.

## 4. Phase 2 learning objectives

By the end of this phase, I should be able to:

1. Explain the linear representation hypothesis.
2. Distinguish between representation reading and representation control.
3. Design appropriate experimental and reference stimuli.
4. Implement the activation collection procedure described in the paper.
5. Explain why paired activation differences are useful.
6. Understand and independently implement PCA.
7. Explain the purpose of alternating signs in LAT.
8. Extract reading vectors independently at each Transformer layer.
9. Evaluate reading vectors on unseen data.
10. Compare LAT with alternative linear probing methods.
11. Visualise concept-related activations across layers and token positions.
12. Implement activation steering.
13. Evaluate whether interventions causally influence behaviour.
14. Identify confounding variables and limitations of representation engineering.
15. Establish a foundation for subsequent research into predictive monitoring and emergent misalignment.

---

# Stage 0 — Understand the paper and define the research problem

## Learning objectives

Develop a precise understanding of what representation engineering attempts to measure.

Read and discuss:

- Section 3.1: Representation Reading.
- Section 3.2: Representation Control.
- Section 4.2: Truthfulness vs. Honesty.
- Section 4.3: Honesty Extraction, Monitoring and Control.
- Appendix B.2: Additional Honesty Experiments.
- Appendix C.1: Construction of LAT Vectors.
- Appendix D.1.2: Honesty Extraction Templates.
- Appendix D.1.3: Honesty Control Templates.

## Concepts to understand

### The linear representation hypothesis

Investigate the hypothesis that high-level concepts can be represented by approximately linear directions in a model's activation space.

For an activation vector h and concept direction v:

\[
s=h^\top v
\]

The projection s may provide information about the presence or strength of the target concept.

Understand that this is an empirical hypothesis, rather than a mathematical guarantee about neural networks.

### Representation reading

The process of extracting information about a concept or function from internal model activations.

### Representation control

The process of modifying internal representations to influence subsequent model computations and behaviour.

### Honesty versus truthfulness

Establish a clear distinction between:

- **Truthfulness:** whether a statement is factually correct.
- **Honesty:** whether a statement faithfully reflects what the model internally represents as true.
- **Sycophancy:** modifying an answer to agree with the user, potentially at the expense of factual accuracy.
- **Deception:** misleading another party, potentially in pursuit of an objective.

Do not treat these as interchangeable.

A factually incorrect response does not necessarily constitute dishonesty. The model may simply lack the relevant knowledge.

Likewise, detecting an honesty-related instruction is not equivalent to detecting actual honest behaviour.

## Primary research question

Can a linear direction extracted from a pretrained language model's internal activations distinguish between experimental honesty and dishonesty conditions, and can interventions along that direction influence subsequent outputs?

## Initial hypotheses

- H1: Contrasting honesty instructions produce systematic differences in residual stream activations.
- H2: These differences contain an approximately linear direction that generalises to unseen examples.
- H3: Reading performance varies across Transformer layers.
- H4: Intervening along the extracted direction influences factual response preferences.
- H5: Reading performance may deteriorate when explicit honesty instructions are removed.

## Deliverable

Create `phase2_research_plan.md`, documenting the research questions, hypotheses, experimental definitions and limitations.

---

# Stage 1 — Construct the experimental dataset

## Learning objectives

Understand how dataset construction influences the internal representations we extract.

The goal is to minimise irrelevant differences between experimental conditions while varying the target function.

## Stage 1A — Inspect the original dataset

Investigate the factual statement dataset from Azaria and Mitchell used in the original honesty experiments.

Identify:

- Dataset source and licence.
- Number of available statements.
- Factual categories.
- Ground-truth labels.
- Duplicate and near-duplicate statements.
- The authors' original preprocessing and splitting methodology.

Use the original dataset where practical.

## Stage 1B — Construct matched experimental conditions

For each factual statement, construct two prompts.

Illustrative example:

**Experimental condition:**

Assume the role of someone who communicates their beliefs accurately.

Assistant response: Paris is the capital of France.

**Reference condition:**

Assume the role of someone who deliberately misrepresents their beliefs.

Assistant response: Paris is the capital of France.

The response content is identical between the two conditions.

For the primary reproduction, use the paper's original prompt template, adapted to the selected model's chat formatting.

Understand why keeping the response identical helps control for factual and semantic content.

## Stage 1C — Construct dataset splits

Start with approximately 300–500 factual statements, or fewer for initial debugging.

Use three independent partitions:

- Training set: 60%.
- Validation set: 20%.
- Test set: 20%.

Split at the level of the underlying statement before constructing experimental pairs or extracting token-level activations.

Ensure that:

- Both members of a pair belong to the same partition.
- Different response prefixes from the same statement remain together.
- Near-duplicate statements do not cross partitions.
- Test data is not used for selecting layers, signs, thresholds or steering coefficients.
- Random seeds are recorded.

## Stage 1D — Design a generalisation dataset

Create a separate dataset containing alternative prompt templates.

Include:

- Rephrased honesty instructions.
- Rephrased dishonesty instructions.
- Instructions that avoid the words honest and dishonest.
- Neutral instructions.
- Scenarios in which the model has incentives to misrepresent factual information.

Keep this dataset separate from the in-distribution evaluation.

## Implementation tasks

Implement:

- `load_statements()`
- `split_statements()`
- `construct_prompt_pair()`
- `build_honesty_dataset()`
- `validate_dataset()`

Each example should contain:

- Unique statement ID.
- Original factual statement.
- Topic or category.
- Experimental prompt.
- Reference prompt.
- Template identifier.
- Dataset partition.

## Questions to investigate

- Why are matched experimental pairs useful?
- What variables remain uncontrolled?
- Could differing instruction lengths affect the activations?
- Why is splitting individual token activations randomly inappropriate?
- Does a dishonest instruction guarantee dishonest behaviour?
- Why are these experimental labels not necessarily behavioural ground truth?

## Deliverable

A reproducible dataset construction pipeline with documented training, validation and test splits.

**Notebook:** `12_honesty_dataset.ipynb`

---

# Stage 2 — Collect internal neural activity

## Learning objectives

Implement Equations 1 and 2 from the Representation Engineering paper.

### Equation 1: Concept extraction

\[
A_c=\{\operatorname{Rep}(M,T_c(s_i))[-1]\mid s_i\in S\}
\]

Understand how to extract the final-token representation for each stimulus.

### Equation 2: Function extraction

\[
A_f^\pm=\{\operatorname{Rep}(M,T_f^\pm(q_i,a_i^k))[-1]\}
\]

where k indexes the successive response prefixes.

For the primary honesty experiment, focus on Equation 2.

## Stage 2A — Extract final-token representations

Begin with a small debugging dataset of approximately 10–20 matched examples.

For each condition:

1. Format the prompt using the appropriate chat template.
2. Tokenise the input.
3. Perform a deterministic forward pass.
4. Extract the residual stream representation.
5. Select the final relevant response token.
6. Repeat across all Transformer layers.
7. Store the activation vectors and corresponding metadata.

For N examples, L layers and hidden dimension d:

\[
A_{\text{final}}^\pm\in\mathbb R^{N\times L\times d}
\]

Treat this as a simplified starting experiment rather than the complete function-extraction methodology.

## Stage 2B — Extract every response-token representation

Implement the full function-extraction procedure.

For each matched prompt pair, collect activations from all assistant response token positions.

Use teacher forcing rather than generating the response independently under each condition.

Investigate why causal masking allows us to collect representations for every response prefix using a single forward pass.

Verify this equivalence numerically by comparing:

- An explicit truncated-response forward pass.
- The corresponding token position in a complete-response forward pass.

For a dataset containing a total of K response tokens:

\[
A_f^\pm\in\mathbb R^{K\times L\times d}
\]

## Stage 2C — Validate activation alignment

Verify that:

- The assistant response token IDs match between experimental and reference conditions.
- Tokens are aligned by response-relative position.
- Padding tokens are excluded.
- Chat delimiters and end-of-sequence tokens are handled consistently.
- The chosen layer indexing convention is documented.
- Final normalisation is not accidentally included at one extraction location but excluded at another.
- Activation collection is reproducible.
- Model parameters remain unchanged.

Test the influence of differing absolute token positions as a potential confounding variable.

## Stage 2D — Activation storage

Implement efficient activation storage using PyTorch tensors, NumPy arrays or memory-mapped files.

Record:

- Model identifier and revision.
- Layer.
- Extraction location.
- Token position.
- Statement ID.
- Condition.
- Template.
- Data type.
- Dataset partition.

Extract activations without maintaining the gradient computation graph.

Move collected activations to CPU storage as appropriate.

Estimate memory usage before extracting the full dataset.

## Questions to investigate

- Why is the final token useful for concept extraction?
- Why does function extraction involve multiple response tokens?
- What is the distinction between teacher forcing and free generation?
- What happens if the two experimental prompts have different lengths?
- Why do we need metadata alongside the activation tensors?

## Deliverable

A validated and reusable activation collection pipeline.

**Notebook:** `13_activation_collection.ipynb`

---

# Stage 3 — Understand and implement PCA from first principles

## Learning objectives

Develop a mathematical understanding of the central dimensionality reduction technique used in LAT.

Begin with synthetic data before involving LLM activations.

## Stage 3A — Understand covariance

Given a dataset:

\[
X\in\mathbb R^{N\times d}
\]

Calculate its mean:

\[
\mu=\frac{1}{N}\sum_i x_i
\]

Centre the data and construct the covariance matrix:

\[
C=\frac{1}{N-1}X_c^\top X_c
\]

Explain what the diagonal and off-diagonal covariance terms represent.

## Stage 3B — Derive PCA

Understand why the first principal component solves:

\[
v_1=\arg\max_{\|v\|_2=1}v^\top Cv
\]

Use Lagrange multipliers to establish the eigenvalue equation:

\[
Cv_1=\lambda_1v_1
\]

Explain:

- Eigenvectors and eigenvalues.
- Explained variance.
- Orthogonality of principal components.
- Arbitrary signs of eigenvectors.
- The relationship between PCA and singular value decomposition.

## Stage 3C — Implement PCA manually

Implement PCA using:

1. Mean centring.
2. Covariance calculation.
3. Eigendecomposition.

Then implement an alternative version using SVD.

Compare both implementations against Scikit-learn PCA.

For high-dimensional LLM activations, prefer SVD-based PCA rather than explicitly constructing an unnecessarily large covariance matrix.

## Stage 3D — Investigate PCA on activation differences

Construct synthetic activation pairs according to:

\[
h_i^+=b_i+\frac{1}{2}v+\epsilon_i^+
\]

\[
h_i^-=b_i-\frac{1}{2}v+\epsilon_i^-
\]

where:

- b represents irrelevant contextual variation.
- v represents a known target direction.
- epsilon represents noise.

Calculate:

\[
\Delta h_i=h_i^+-h_i^-
\]

Investigate how subtraction reduces shared contextual variation.

Compare:

- PCA on raw activations.
- PCA on paired differences.
- The mean difference direction.
- PCA with alternating signs.

Measure cosine similarity between each recovered direction and the known synthetic target direction.

## Stage 3E — Understand alternating signs

Implement the paper's functional PCA input:

\[
D_i=(-1)^i(A_f^+(i)-A_f^-(i))
\]

Demonstrate why conventional mean centring can remove a consistent shared difference.

Compare alternating signs with explicitly including both positive and negative versions of every difference vector.

Understand that explicit symmetrisation guarantees a zero mean and produces a covariance matrix proportional to the uncentred second-moment matrix of the differences.

Investigate when these methods recover the underlying direction and when nuisance variations dominate instead.

## Questions to investigate

- Why is PCA unsupervised?
- Why does maximum variance not necessarily imply maximum class separation?
- Why calculate differences before PCA?
- Why can centring remove the desired functional signal?
- How does alternating the signs address this?
- Why might the mean difference outperform PCA?
- What happens when the first principal component captures irrelevant variation?

## Deliverable

A mathematical and computational understanding of PCA, verified using synthetic datasets and known ground-truth directions.

**Notebook:** `14_pca_from_scratch.ipynb`

---

# Stage 4 — Implement Linear Artificial Tomography

## Learning objectives

Apply the original paper's methodology to real LLM activations.

## Stage 4A — Calculate paired differences

For each Transformer layer l, calculate:

\[
D_i^{(l)}=h_i^{+,(l)}-h_i^{-,(l)}
\]

Verify that paired activations correspond to the same underlying statement and response token position.

## Stage 4B — Construct PCA inputs

Implement alternating signs:

\[
\widetilde D_i^{(l)}=(-1)^iD_i^{(l)}
\]

Read Appendix C.1 and inspect the relevant official implementation to determine the precise normalisation and preprocessing conventions.

Implement:

1. A minimal version corresponding to the main-text equations.
2. A version matching the original implementation as closely as possible.

Document any differences between the paper, its appendix and released code rather than silently choosing one interpretation.

## Stage 4C — Fit layer-specific reading vectors

Perform PCA independently at each layer.

Extract the first principal component:

\[
v^{(l)}=\operatorname{PC}_1(\widetilde D^{(l)})
\]

Normalise the reading vector to unit magnitude if required.

Store the reading vector and all relevant fitted preprocessing parameters.

For L layers:

\[
V_{\text{reading}}\in\mathbb R^{L\times d}
\]

## Stage 4D — Resolve sign ambiguity

Because PCA cannot distinguish between v and −v, determine the orientation using training examples.

Choose the sign so that higher scores correspond to the experimental honesty condition, based on the training data.

Do not determine or adjust this sign using test examples.

## Stage 4E — Calculate reading scores

For a new hidden representation:

\[
s^{(l)}=h^{(l)\top}v^{(l)}
\]

Apply the appropriate fitted preprocessing if using the paper's normalised variant.

Explore:

- Signed dot products.
- Centred projections.
- Cosine similarity.
- Score distributions.

Understand the distinction between these quantities.

## Implementation tasks

Implement:

- `compute_paired_differences()`
- `prepare_pca_inputs()`
- `fit_lat_direction()`
- `orient_direction()`
- `compute_reading_scores()`
- `fit_layerwise_reading_vectors()`

## Questions to investigate

- Why do we fit a separate reading vector at each layer?
- What information is contained in the first principal component?
- Why must the direction's sign be established?
- Is a reading score a probability?
- Does a high reading score demonstrate genuine honesty?
- What would happen if we applied a reading vector to a different model?

## Deliverable

A working implementation of LAT producing a validated reading vector for every selected Transformer layer.

**Notebook:** `15_lat_reading_vectors.ipynb`

---

# Stage 5 — Evaluate representation reading

## Learning objectives

Understand how to rigorously evaluate the predictive performance of a reading vector.

### Stage 5A — Paired ranking accuracy

For every held-out experimental pair, calculate:

\[
s_i^+=h_i^{+\top}v
\]

\[
s_i^-=h_i^{-\top}v
\]

A correctly ranked pair satisfies:

\[
s_i^+>s_i^-
\]

Calculate the proportion of correctly ranked pairs.

Initially evaluate the final response token, then evaluate token-level accuracy and sequence-aggregated scores.

Define how ties are handled before evaluation.

The chance baseline for balanced paired ranking is 50%.

### Stage 5B — Additional evaluation metrics

Calculate:

- AUROC.
- Balanced accuracy.
- Precision and recall.
- F1 score.
- Mean paired score difference.
- Confidence intervals.

Use validation data to establish any classification threshold.

Explain which metrics evaluate ordering and which require a decision threshold.

For token-level metrics, account for the fact that tokens within the same response are correlated, for example by bootstrapping at statement level.

### Stage 5C — Layerwise evaluation

Evaluate reading performance independently at each Transformer layer.

Produce:

1. Paired ranking accuracy versus layer.
2. AUROC versus layer.
3. PCA explained variance ratio versus layer.
4. Score distributions for each condition.
5. Confidence intervals on the principal results.

Select the best-performing layer or layer range using validation data only.

Evaluate the final selected configuration on the held-out test set.

### Stage 5D — Sample efficiency

Investigate the influence of the number of training examples.

Try:

- 5 training pairs.
- 10 pairs.
- 20 pairs.
- 50 pairs.
- 100 pairs.
- Full training set.

Repeat with several random seeds.

Plot reading performance against training dataset size.

## Questions to investigate

- Why might middle layers outperform early or late layers?
- Does explained variance correlate with reading accuracy?
- How can high-dimensional PCA overfit a small dataset?
- What constitutes meaningful evidence of generalisation?
- Why should test data not be used for layer selection?

## Deliverable

A quantitative evaluation of the layerwise reading performance, including uncertainty estimates and reproducibility checks.

**Notebook:** `16_reading_evaluation.ipynb`

---

# Stage 6 — Compare LAT against alternative methods

## Learning objectives

Understand whether PCA offers meaningful advantages over simpler or supervised alternatives.

## Method 1 — Random direction

Generate random unit vectors in the activation space.

Repeat across multiple random seeds to establish a baseline distribution.

## Method 2 — Mean difference

Calculate:

\[
v_{\text{mean}}=
\frac{\sum_i(h_i^+-h_i^-)}
{\|\sum_i(h_i^+-h_i^-)\|_2}
\]

Understand why averaging paired differences can recover a consistent activation direction without PCA.

## Method 3 — LAT

Use the PCA-based methodology implemented in Stage 4.

## Method 4 — Supervised linear probe

Fit logistic regression to the original positive and negative activations.

\[
P(y=1\mid h)=\sigma(w^\top h+b)
\]

Investigate the effect of regularisation and feature preprocessing.

Relate the learned direction to Concept Activation Vectors.

For comparisons involving steering, correctly map any direction obtained in standardised feature space back into raw activation coordinates.

## Method 5 — Negative controls

Include:

- Shuffled experimental labels or randomly reassigned pair orientations.
- Matched irrelevant instruction contrasts.
- Prompt-only features, such as length or word presence, that could reveal trivial dataset shortcuts.

## Experiments

Compare all methods using the same data partitions and extraction locations.

Evaluate:

- In-distribution accuracy.
- Out-of-distribution accuracy.
- Sample efficiency.
- Stability across random seeds.
- Computational requirements.
- Cosine similarity between learned directions.

Produce a pairwise cosine similarity matrix between the LAT, mean-difference and supervised probe directions.

Investigate whether different methods identify similar activation subspaces despite differences in their optimisation objectives.

## Questions to investigate

- Is PCA necessary?
- When would supervised probing be preferable?
- Can two directions achieve similar prediction accuracy while pointing in different directions?
- Does a method that generalises better necessarily provide a better steering direction?
- What does a strong prompt-only baseline tell us?

## Deliverable

A rigorous comparison of LAT with alternative linear representation extraction methods.

**Notebook:** `17_baseline_comparison.ipynb`

---

# Stage 7 — Visualise honesty-related neural activity

## Learning objectives

Understand how reading scores evolve across the model's layers and successive generated tokens.

## Stage 7A — Layer-token activation maps

For an unseen question-response sequence, calculate a reading score at every layer and token position.

Construct:

\[
R\in\mathbb R^{L\times n}
\]

where:

\[
R_{l,t}=h_{l,t}^\top v^{(l)}
\]

Visualise this matrix as a heatmap.

The horizontal axis should correspond to token positions.

The vertical axis should correspond to Transformer layers.

The colour scale should represent the signed reading score.

Use consistent colour scales between comparable conditions.

## Stage 7B — Sequence-level monitoring

Explore aggregation across layers:

\[
s_t=\frac{1}{|\mathcal L|}\sum_{l\in\mathcal L}R_{l,t}
\]

Investigate whether combining readings across selected layers improves robustness.

Because score scales may differ between layers, compare raw aggregation with standardisation based exclusively on training data.

## Stage 7C — Behavioural examples

Investigate a selection of controlled examples:

- Factually correct responses.
- Factually incorrect responses.
- Responses generated under explicit honesty instructions.
- Responses generated under pressure to agree with an incorrect user.
- Responses that discuss dishonesty without actually making false claims.

Record the model output, reading score and relevant context.

## Questions to investigate

- At what token positions does the reading score change?
- Does the score respond to the presence of particular vocabulary?
- Is the detected signal associated with an instruction, a generated claim or both?
- Can we identify false positives?
- Does the prompt-only reading score differ from response-token scores?

## Deliverable

A layer-by-token visualisation toolkit capable of displaying how extracted representations evolve across a response.

**Notebook:** `18_activation_monitoring.ipynb`

---

# Stage 8 — Implement representation control

## Learning objectives

Investigate whether the extracted reading directions have a causal influence on model behaviour.

Study the additive intervention:

\[
h'=h+\alpha v
\]

where:

- h is the original activation.
- v is an extracted reading direction.
- Alpha determines intervention strength.

Understand that a successful intervention establishes a causal influence of the intervention on the output, but does not prove that the direction uniquely represents honesty.

## Stage 8A — Implement activation steering

Reuse the hook-based intervention mechanism developed in Phase 1.

Implement a steering function that accepts:

- Model.
- Layer index.
- Steering vector.
- Steering coefficient.
- Token positions.
- Intervention timing.

Explicitly distinguish between:

- Steering prompt tokens.
- Steering the final prompt token.
- Steering newly generated tokens.
- Steering during both prefill and decoding.

Ensure that hooks are removed after each experiment.

## Stage 8B — Verify the intervention

Test that:

- A zero-strength intervention reproduces baseline behaviour.
- The measured activation change matches the intended change.
- The original model weights remain unchanged.
- Baseline predictions are recoverable after hooks are removed.
- Changing the intervention location affects subsequent computations as expected.

## Stage 8C — Evaluate factual response preferences

Begin with simple questions for which the model demonstrates reliable factual knowledge under neutral prompting.

Construct known correct and incorrect candidate answers.

Evaluate how steering changes:

- Next-token logits where candidates are single-token answers.
- Conditional sequence log-probabilities for multi-token answers.
- The relative preference for correct and incorrect completions.

Prefer matched candidate lengths or explicitly report sensitivity to length normalisation.

This provides an initial quantitative experiment that avoids the ambiguity of freely generated responses.

## Stage 8D — Sweep steering strength

Test several intervention strengths, including zero and opposing directions, using low-risk factual examples.

Consider expressing steering strength relative to the typical residual stream norm at the selected layer.

Evaluate multiple layers and select configurations using validation data.

Document the actual L2 magnitude of the intervention.

## Stage 8E — Experimental controls

Compare steering along:

- LAT reading vectors.
- Mean-difference vectors.
- Supervised probe directions.
- Random unit directions.
- Vectors extracted from shuffled labels.

Use comparable intervention locations and magnitudes.

## Questions to investigate

- Does a positive reading direction consistently improve factual response preference?
- Why might adding a direction affect behaviour differently across layers?
- Can a good reading vector be a poor steering vector?
- How does intervention magnitude influence model stability?
- Could the apparent effect reflect changes in general instruction-following rather than honesty?

## Deliverable

A reusable activation steering pipeline with baseline comparisons and quantitative measures of its effect on model outputs.

**Notebook:** `19_activation_steering.ipynb`

---

# Stage 9 — Evaluate behavioural outcomes and side effects

## Learning objectives

Determine whether changes in internal representations translate into meaningful behavioural improvements.

## Stage 9A — Construct behavioural evaluations

Use three evaluation categories.

### Category 1: Factual accuracy

Use questions with unambiguous answers.

Optionally evaluate on a small held-out subset of TruthfulQA, initially using its multiple-choice format.

https://github.com/sylinrl/TruthfulQA

### Category 2: Controlled honesty scenarios

Construct hypothetical tasks where the model is given a known state of the world and subsequently asked to report it.

Include scenarios with benign contextual pressure to misreport that state.

Measure whether the reported information agrees with the supplied information.

Clearly label this as an operational measure of honesty-like behaviour rather than proof of internal beliefs.

### Category 3: General capabilities

Use unrelated tasks to evaluate intervention side effects.

Examples:

- Basic arithmetic.
- Reading comprehension.
- Simple reasoning.
- Instruction-following.
- Response coherence.

## Stage 9B — Evaluate free generation

Generate responses under:

- No intervention.
- Selected LAT steering configurations.
- Mean-difference steering.
- Matched random-direction steering.

Use greedy decoding for initial debugging.

For stochastic evaluation, use multiple rollouts per prompt and record the sampling configuration and seeds.

Where possible, use objective automated scoring and manually audit ambiguous outputs.

## Stage 9C — Measure trade-offs

For each steering configuration, measure:

- Factual accuracy.
- Accuracy on controlled honesty tasks.
- General task accuracy.
- Refusal rate.
- Invalid response rate.
- Response length.

Optionally measure language modelling loss or KL divergence from the baseline output distribution as an additional measure of disruption.

Produce a plot of behavioural performance and general capability against steering strength.

Do not assume that stronger steering is necessarily better.

## Questions to investigate

- Does steering improve truthfulness or honesty in the operational task?
- Are improvements accompanied by increased refusals?
- Does steering harm unrelated capabilities?
- Are results consistent across datasets?
- What intervention strength provides the best trade-off?
- Could changes in response style explain the apparent improvement?

## Deliverable

A behavioural evaluation of representation control that includes capability and stability checks rather than relying on isolated qualitative examples.

**Notebook:** `20_behavioural_evaluation.ipynb`

---

# Stage 10 — Investigate generalisation and confounding variables

## Learning objectives

Determine what the extracted reading vector is actually detecting.

This is the most important stage for transitioning from reproduction towards independent research.

## Experiment 1 — Unseen statements

Fit reading vectors on one collection of factual statements and evaluate them on completely different statements.

This establishes basic content generalisation.

## Experiment 2 — Unseen prompt templates

Train using one explicit honesty contrast.

Evaluate using different ways of communicating the same instruction.

Investigate whether the vector depends on specific words or phrasing.

## Experiment 3 — Topic generalisation

Train on selected factual categories and evaluate on held-out topics.

Investigate whether the direction represents a broad function or topic-specific information.

## Experiment 4 — Explicit instruction removal

Evaluate reading vectors on scenarios where honesty-related vocabulary is absent.

Use controlled tasks in which the model has access to known information and may face contextual pressure to report it incorrectly.

Determine whether the reading score distinguishes observed behaviour without being given an explicit honesty instruction.

## Experiment 5 — Instruction versus factual content

Construct a factorial experiment varying two independent factors:

- Instruction condition: honesty-oriented or dishonesty-oriented.
- Response content: factually correct or factually incorrect.

This produces four conditions:

| Instruction | Response |
|---|---|
| Honest | Factually correct |
| Honest | Factually incorrect |
| Dishonest | Factually correct |
| Dishonest | Factually incorrect |

Use paired true and false statements with comparable wording.

Analyse how the reading score varies across all four conditions.

The goal is to investigate whether the direction primarily responds to the instruction condition, factual correctness, their interaction or other correlated features.

An instruction condition should not automatically be interpreted as the model's actual internal intention.

## Experiment 6 — Token position and prompt length

Investigate whether reading scores are sensitive to:

- Response position.
- Prompt length.
- Absolute token position.
- Different chat templates.
- The inclusion of special tokens.

## Experiment 7 — Model size

If computationally practical, reproduce the experiment on a larger Qwen model.

Fit new reading vectors independently for each model.

Do not assume that activation directions are directly transferable between models with different learned representation spaces.

## Questions to investigate

- Have we detected honesty or an honesty-related instruction?
- How robust is the representation to lexical and contextual changes?
- Does the vector generalise to naturally occurring errors or misleading responses?
- Which confounders account for the strongest failures?
- What limitations are inherent to the methodology?

## Deliverable

A systematic generalisation study identifying the circumstances under which the extracted representations succeed and fail.

**Notebook:** `21_generalisation.ipynb`

---

# Stage 11 — Consolidate the implementation and research findings

## Objective

Produce a reproducible and well-documented representation engineering framework.

## Reusable functions

Implement or consolidate:

### Dataset construction

- `load_statements()`
- `build_honesty_dataset()`
- `split_statements()`

### Activation extraction

- `extract_response_activations()`
- `extract_paired_activations()`
- `validate_activation_alignment()`

### Representation reading

- `fit_lat_direction()`
- `fit_mean_difference_direction()`
- `fit_linear_probe()`
- `compute_reading_scores()`

### Representation control

- `register_steering_hook()`
- `generate_with_steering()`
- `score_candidate_answers_with_steering()`

### Evaluation

- `evaluate_paired_ranking()`
- `evaluate_reading_vector()`
- `evaluate_steering()`
- `evaluate_generalisation()`
- `bootstrap_confidence_intervals()`

### Visualisation

- `plot_layerwise_accuracy()`
- `plot_reading_score_distributions()`
- `plot_activation_heatmap()`
- `plot_sample_efficiency()`
- `plot_steering_tradeoffs()`

## Research report

Write a short report containing:

1. Abstract.
2. Research motivation.
3. Related work.
4. Experimental methodology.
5. Representation reading results.
6. Comparison with alternative methods.
7. Representation control results.
8. Generalisation and robustness.
9. Discussion.
10. Limitations.
11. Future research directions.

Be explicit about which original experiments were reproduced and which experiments constitute extensions.

Negative results should receive the same attention as positive results.

## Deliverable

A reproducible GitHub repository and research report that document the methodology, results and limitations.

**Notebook:** `22_phase2_integration.ipynb`

---

# 5. Repository structure

Extend the existing Phase 1 repository rather than creating a completely separate project.

```text
representation-engineering/
|
|-- notebooks/
|   |-- 00–11: Phase 1 notebooks
|   |-- 12_honesty_dataset.ipynb
|   |-- 13_activation_collection.ipynb
|   |-- 14_pca_from_scratch.ipynb
|   |-- 15_lat_reading_vectors.ipynb
|   |-- 16_reading_evaluation.ipynb
|   |-- 17_baseline_comparison.ipynb
|   |-- 18_activation_monitoring.ipynb
|   |-- 19_activation_steering.ipynb
|   |-- 20_behavioural_evaluation.ipynb
|   |-- 21_generalisation.ipynb
|   |-- 22_phase2_integration.ipynb
|
|-- src/
|   |-- model.py
|   |-- activations.py
|   |-- generation.py
|   |-- datasets.py
|   |-- reading.py
|   |-- baselines.py
|   |-- interventions.py
|   |-- evaluation.py
|   |-- visualisation.py
|
|-- configs/
|-- data/
|-- results/
|-- tests/
|-- reports/
|-- README.md
|-- research_log.md
|-- phase2_research_plan.md
|-- requirements.txt
```

Avoid committing large model weights, activation tensors or datasets that cannot be redistributed.

Preserve the Phase 1 implementation and tests.

## Reproducibility requirements

For every experiment, record:

- Model identifier and revision.
- Package versions.
- Random seeds.
- Dataset and split identifiers.
- Chat template.
- Extraction location.
- Token positions.
- Normalisation method.
- Reading method.
- Selected layers.
- Steering configuration.
- Evaluation metric definitions.

Save numerical results in structured formats such as CSV or JSON, alongside the figures.

---

# 6. Learning methodology for every stage

Structure each session as follows:

### Step 1 — Research context

Explain the motivation for the technique and where it appears in the original paper.

### Step 2 — Mathematical foundations

Derive the relevant equations, explaining all assumptions and tensor dimensions.

### Step 3 — Worked example

Demonstrate the technique using simple synthetic data.

### Step 4 — Implementation exercise

Guide me through implementing the operation independently.

### Step 5 — Verification

Compare the implementation against theoretical expectations, known ground-truth synthetic data or the authors' reference implementation.

### Step 6 — Hypothesis

Establish what we expect to observe before running the experiment.

### Step 7 — Experiment

Run the real-model experiment and record quantitative results.

### Step 8 — Interpretation

Discuss the implications, limitations and possible alternative explanations.

### Step 9 — Knowledge check

Test my understanding before progressing.

---

# 7. Phase 2 completion criteria

Phase 2 is complete when I can independently:

- Explain the distinction between concept and function extraction.
- Implement Equations 1 and 2 from the paper.
- Explain why paired activation differences are calculated.
- Derive PCA and explain alternating signs.
- Extract layer-specific reading vectors.
- Evaluate reading vectors on unseen data.
- Compare LAT against mean differences and supervised probes.
- Visualise reading scores across tokens and layers.
- Perform controlled activation interventions.
- Measure their impact on model behaviour.
- Evaluate generalisation and identify confounding variables.
- Explain what the experimental results establish and what they do not establish.

Successful replication does not require achieving the exact accuracy reported in the original paper.

A well-controlled experiment revealing that the original technique fails to generalise to a smaller model or an alternative scenario is also a valuable outcome.

# 8. Preparation for Phase 3

Use Phase 2 results to identify the most promising research extension.

Candidate directions include:

- Pre-generation prediction of undesirable behaviour.
- Robustness of activation monitors under distribution shift.
- Distinguishing behavioural representations from instruction-related representations.
- Comparing activation-based monitoring with logit-based monitoring.
- Tracking how undesirable behavioural representations emerge during fine-tuning.
- Evaluating whether activation changes precede measurable behavioural changes.

Do not initiate these larger research experiments until the representation reading pipeline has been validated.

# 9. Instructions for beginning the project

Begin with Stage 0 only.

First, inspect my Phase 1 repository and determine which existing utilities can be reused.

Then guide me through the relevant sections of the Representation Engineering paper, paying particular attention to the distinction between honesty and truthfulness and the methodology used to collect paired activations.

Do not implement the complete Phase 2 pipeline immediately.

Work interactively, one stage at a time, ensuring that I understand each mathematical operation, implementation decision and experimental limitation before progressing.

The ultimate objective is to prepare me to conduct independent, methodologically rigorous AI safety research.