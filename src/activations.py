"""Capture exact locations in the pinned Qwen2 implementation."""
from contextlib import contextmanager
import torch

from .model import encode


def decoder_block(model, index):
    if not isinstance(index, int) or not 0 <= index < len(model.model.layers):
        raise ValueError(f"Invalid zero-based block index {index!r}")
    return model.model.layers[index]


@contextmanager
def capture(*, inputs=None, outputs=None):
    """Record the first tensor from each named module call, retaining its last call."""
    values, handles = {}, []

    def before(name):
        def hook(module, args, kwargs):
            # Qwen passes attention's hidden_states as a keyword, linear inputs positionally.
            value = args[0] if args else kwargs["hidden_states"]
            values[name] = value.detach().clone()
        return hook

    def after(name):
        def hook(module, args, output):
            value = output[0] if isinstance(output, tuple) else output
            values[name] = value.detach().clone()
        return hook

    try:
        for name, module in (inputs or {}).items():
            handles.append(module.register_forward_pre_hook(before(name), with_kwargs=True))
        for name, module in (outputs or {}).items():
            handles.append(module.register_forward_hook(after(name)))
        yield values
    finally:
        for handle in handles:
            handle.remove()


@torch.no_grad()
def extract_activations(model, tokenizer, text, layers, token_positions):
    """Return {block: [positions,d]} on CPU, before the final RMSNorm. Order is preserved."""
    ids = encode(model, tokenizer, text)
    layers = list(layers)
    positions = list(token_positions)
    if not layers or not positions:
        raise ValueError("Specify at least one layer and one position")
    n = ids.shape[1]
    if any(not isinstance(p, int) or not -n <= p < n for p in positions):
        raise IndexError(f"Position outside the {n}-token prompt")
    modules = {i: decoder_block(model, i) for i in layers}
    with capture(outputs=modules) as out:
        model.model(ids, use_cache=False)
    return {i: out[i][0, positions].cpu() for i in modules}


def collect_activations(model, tokenizer, stimuli, template, layers):
    """For template containing {stimulus}, return one [N,d] CPU tensor per block."""
    if "{stimulus}" not in template:
        raise ValueError("Include {stimulus} in the template")
    layers = list(layers)
    rows = [extract_activations(model, tokenizer, template.format(stimulus=s), layers, [-1])
            for s in stimuli]
    if not rows:
        raise ValueError("Supply at least one stimulus")
    return {i: torch.cat([row[i] for row in rows]) for i in layers}


def paired_activations(model, tokenizer, pairs, experimental, reference, layers):
    """Match the tokenised question-response suffix under two instruction prefixes.

    Each template ends in {stimulus}. Each pair is (question, response).
    Return two dictionaries of raw final-token activations in identical row order.
    """
    layers = list(layers)
    sequences = [f"Question: {q}\nAnswer: {a}" for q, a in pairs]
    for template in (experimental, reference):
        if template.count("{stimulus}") != 1 or not template.endswith("{stimulus}"):
            raise ValueError("End both templates with one {stimulus} to align the response")
        for s in sequences:
            suffix = tokenizer.encode(s, add_special_tokens=False)
            full = tokenizer.encode(template.format(stimulus=s), add_special_tokens=False)
            if full[-len(suffix):] != suffix:
                raise ValueError("The template changes the tokenised suffix. Try a newline separator.")
    return tuple(collect_activations(model, tokenizer, sequences, t, layers)
                 for t in (experimental, reference))
