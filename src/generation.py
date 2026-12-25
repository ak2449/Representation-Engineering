"""Single unpadded prompt, manual autoregressive decoding and KV checks."""
import math
import torch
from .model import encode, stable_softmax


def sampling_probs(logits, temperature=1.0, top_k=None, top_p=1.0):
    """Filter one vector. Apply top-k before nucleus selection and renormalise."""
    if logits.ndim != 1 or not logits.numel():
        raise ValueError("Expected a nonempty vector of vocabulary logits")
    if not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("Sampling requires positive temperature and 0 < top_p <= 1")
    if top_k is not None and (not isinstance(top_k, int) or not 1 <= top_k <= logits.numel()):
        raise ValueError("top_k must be an integer from 1 to vocabulary size")
    scores = (logits - logits.max()) / temperature
    if top_k is not None:
        values, indices = scores.topk(top_k)
        scores = torch.full_like(scores, -torch.inf).scatter(0, indices, values)
    if top_p < 1:
        ranked, order = scores.sort(descending=True)
        cumulative = stable_softmax(ranked).cumsum(0)
        # Keep the first token that reaches the requested mass.
        remove = torch.zeros_like(ranked, dtype=torch.bool)
        remove[1:] = cumulative[:-1] >= top_p
        scores = scores.scatter(0, order, ranked.masked_fill(remove, -torch.inf))
    return stable_softmax(scores)


def greedy(logits):
    return int(logits.argmax(dim=-1).item())


def sample_token(logits, generator, temperature=1.0, top_k=None, top_p=1.0):
    # A local CPU generator makes repeated draws independent of the global RNG and MPS.
    p = sampling_probs(logits.float().cpu(), temperature, top_k, top_p)
    return int(torch.multinomial(p, num_samples=1, generator=generator).item())


def stop_ids(model):
    eos = model.generation_config.eos_token_id
    if eos is None:
        return set()
    return {eos} if isinstance(eos, int) else set(eos)


@torch.no_grad()
def decode(model, input_ids, max_new_tokens, temperature=0.0, seed=0, *,
           top_k=None, top_p=1.0, use_cache=False, trace=None):
    """Return only new IDs, including EOS. An optional list receives each raw logit vector."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]:
        raise ValueError("Expected a single nonempty unpadded sequence")
    if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Use zero for greedy decoding or a positive temperature")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    prefix = input_ids.to(model.device)
    cache = None
    generated = []
    eos = stop_ids(model)
    for _ in range(max_new_tokens):
        current = prefix if cache is None else prefix[:, -1:]
        output = model(current, use_cache=use_cache, past_key_values=cache, logits_to_keep=1)
        logits = output.logits[0, -1]
        if trace is not None:
            trace.append(logits.detach().cpu().clone())
        token = greedy(logits) if temperature == 0 else sample_token(
            logits, generator, temperature, top_k, top_p
        )
        generated.append(token)
        if token in eos:
            break
        prefix = torch.cat([prefix, prefix.new_tensor([[token]])], dim=1)
        if use_cache:
            cache = output.past_key_values
    return generated


def generate_tokens(model, tokenizer, text, max_new_tokens=12, temperature=0.0, seed=0,
                    *, top_k=None, top_p=1.0, use_cache=False):
    return decode(model, encode(model, tokenizer, text), max_new_tokens, temperature, seed,
                  top_k=top_k, top_p=top_p, use_cache=use_cache)


@torch.no_grad()
def reference_greedy(model, ids, max_new_tokens, *, use_cache=False):
    """Hugging Face baseline with the checkpoint's sampling and repetition penalty disabled."""
    full = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids),
        do_sample=False, num_beams=1, use_cache=use_cache, max_new_tokens=max_new_tokens,
        repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
    )
    return full[0, ids.shape[1]:].tolist()


def cache_bytes(config, length, dtype, batch_size=1):
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    elements = 2 * config.num_hidden_layers * batch_size * config.num_key_value_heads * length * head_dim
    return elements * torch.empty((), dtype=dtype).element_size()


def compare_cache(model, ids, steps=5):
    """Compare every vocabulary logit at matching prefixes and check selected IDs."""
    uncached, cached = [], []
    a = decode(model, ids, steps, use_cache=False, trace=uncached)
    b = decode(model, ids, steps, use_cache=True, trace=cached)
    if a != b:
        raise AssertionError(f"Greedy paths diverged: {a} vs {b}")
    errors = []
    for full, incremental in zip(uncached, cached, strict=True):
        torch.testing.assert_close(full, incremental, atol=5e-4, rtol=5e-5)
        errors.append((full - incremental).abs().max().item())
    return a, errors
