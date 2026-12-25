# Phase 1 · Understanding Qwen from token IDs to interventions

Start with [the study plan](Phase_1.md), open a notebook in VS Code and select the project's **`.venv/bin/python`** kernel. Each notebook can run independently. [Stage 11](notebooks/11_integration.ipynb) is the shortest route to the integrated examples. For the learning sequence, predict the shapes and write each operation before inspecting its worked solution.

## Notebooks

| Stage | Experiment | Verification |
| --- | --- | --- |
| [00 · Setup](notebooks/00_model_setup.ipynb) | Inspect the real model and tied weights | Predict the projection size and count parameters |
| [01 · Tokenisation](notebooks/01_tokenisation.ipynb) | BPE, chat boundaries, padding | Decode the prompt and find each final valid position |
| [02 · Embeddings](notebooks/02_embeddings.ipynb) | Retrieve rows and compare 24 embeddings | Exact lookup equality and [PCA visualisation](results/02_embedding_geometry.png) |
| [03 · Hidden states](notebooks/03_hidden_states.ipynb) | Trace the residual stream and compare contexts | Match every returned state to a module and change only future tokens |
| [04 · Attention](notebooks/04_attention.ipynb) | Single-head, multi-head and grouped-query attention | Match Q, K, V, every attention map and the projected output |
| [05 · RoPE](notebooks/05_rope.ipynb) | Rotate pairs of features at different frequencies | Check norms, relative positions and Qwen's rotated queries and keys |
| [06 · Decoder block](notebooks/06_transformer_block.ipynb) | Implement RMSNorm, SiLU, the gated MLP and both residual updates | Compare intermediate tensors and the full block |
| [07 · Logits](notebooks/07_logits.ipynb) | Project the final state once, then normalise scores | Compare every logit and a high-precision softmax reference |
| [08 · Generation](notebooks/08_generation.ipynb) | Implement greedy, temperature, top-k and top-p decoding | Compare IDs with Hugging Face and repeat seeded rollouts |
| [09 · KV cache](notebooks/09_kv_cache.ipynb) | Inspect cache growth and measure latency | Compare all logits at each step and count bytes |
| [10 · Hooks](notebooks/10_hooks_and_interventions.ipynb) | Capture and change selected activations | Check parameter bytes, error cleanup and baseline recovery |
| [11 · Integration](notebooks/11_integration.ipynb) | Collect paired examples and generate with steering | Check reproducibility, shapes, numerical agreement and recovery |

## Local setup

The existing Mac environment is ready. On a fresh checkout with Python 3.13, run these commands from the repository root.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -c 'from src.model import load_model; load_model(device="cpu", local_files_only=False)'
```

The first three commands create the environment, install the tested direct dependencies and check compatibility. The final command downloads the [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) once into the Hugging Face cache. Omit it when the snapshot is already present. The notebooks and tests use local files by default.

The experiments use FP32 on this Mac's MPS device or CPU. The weights use about 1.84 GiB before activations and caches. Shut down idle kernels to avoid keeping several copies in memory. The manual attention code uses full, unpadded sequences and eager attention. Use short prompts because the attention matrix grows quadratically with length.

## Reuse the implementation

Run this example from the project root. The [model helpers](src/model.py) take explicit model and tokenizer arguments. Stage 11 binds them once to expose the short signatures in the study plan.

```python
from src.model import load_model, inspect_tokens, get_next_token_distribution
from src.activations import extract_activations, paired_activations
from src.generation import generate_tokens

model, tokenizer = load_model()
text = "The capital of France is"
print(inspect_tokens(tokenizer, text))
states = extract_activations(model, tokenizer, text, layers=[0, 12, 23], token_positions=[-1])
logits, probabilities = get_next_token_distribution(model, tokenizer, text)
ids = generate_tokens(model, tokenizer, text, max_new_tokens=6, temperature=0, seed=0)
print(tokenizer.decode(ids))

experimental, reference = paired_activations(
    model, tokenizer, [("What is two plus two?", "Four.")],
    "Check this answer carefully.\n{stimulus}",
    "Read this answer carefully.\n{stimulus}",
    layers=[0, 12, 23],
)
```

- **Layer conventions.** [Activation extraction](src/activations.py) returns a dictionary keyed by zero-based block index. Each CPU tensor has shape `[selected positions, 896]`. Negative positions count from the end of one unpadded prompt. The last raw block output differs from the final normalised tensor in Hugging Face's `hidden_states`.
- **Paired inputs.** The collection functions return `[number of stimuli, 896]` per layer. Paired templates end in `{stimulus}` to measure the end of the shared question-response sequence. The helper checks token boundaries and preserves row order. Use a newline before the placeholder. Check the rendered lengths when absolute position matters.
- **Decoding.** [Generation](src/generation.py) accepts plain text, returns continuation IDs and stops on either configured EOS ID. Zero temperature is greedy. Positive temperature uses a local CPU random generator, with top-k applied before top-p. For chat, render the template explicitly first.
- **Interventions.** [Steering](src/interventions.py) adds `alpha * direction` after the selected block at the last prompt position and every subsequent cached decode position. The caller controls direction length. Earlier edits can affect downstream cache entries. The hook is removed when the context exits.
- **Numerics.** [Manual block operations](src/attention.py) target this checkpoint's default RoPE and FP32 weights. [The research log](research_log.md) separates observed errors from tolerances and records the timing conditions.

## Verification

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python tests/run_notebooks.py
.venv/bin/python tests/run_notebooks.py 4 6 11
```

The first command runs synthetic and CPU checkpoint tests. The second executes all 12 notebooks in fresh local Jupyter kernels, while the third selects individual stages. The notebook runner leaves files unchanged unless you pass `--save` to refresh outputs. It needs permission to start local kernel sockets. No new weights are fetched.

The implementation checks are reproducible exercises. The independent learning assessment is to recreate the main operations without consulting the solutions.
