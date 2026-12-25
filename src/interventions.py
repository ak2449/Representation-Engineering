"""Temporary post-block edits. All hooks are removed even when a forward pass fails."""
from contextlib import contextmanager
import hashlib
import torch
from .activations import decoder_block
from .generation import generate_tokens


@contextmanager
def intervene(module, transform, positions=(-1,)):
    """Apply transform to [batch, selected positions, width] in a tensor or tuple output."""
    positions = list(positions)
    if not positions or len(set(positions)) != len(positions):
        raise ValueError("Select distinct positions")

    def hook(mod, args, output):
        tensor = output[0] if isinstance(output, tuple) else output
        if tensor.ndim != 3:
            raise ValueError("Expected a [batch, position, feature] output")
        edited = tensor.clone()
        selected = edited[:, positions, :]
        replacement = transform(selected)
        if replacement.shape != selected.shape:
            raise ValueError("The intervention must preserve shape")
        edited[:, positions, :] = replacement
        return (edited, *output[1:]) if isinstance(output, tuple) else edited

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def generate_with_steering(model, tokenizer, text, layer, direction, alpha, *,
                           max_new_tokens=12, temperature=0.0, seed=0):
    """Steer the final prompt position and each new decode position, using the cache.

    The direction is used as supplied. Pass a unit vector for a perturbation of norm |alpha|.
    Earlier edited positions persist through downstream cached keys and values.
    """
    target = decoder_block(model, layer)
    if direction.shape != (model.config.hidden_size,):
        raise ValueError("Expected a direction of shape [hidden_size]")
    delta = alpha * direction.detach().to(device=model.device, dtype=model.dtype)
    with intervene(target, lambda x: x + delta):
        return generate_tokens(model, tokenizer, text, max_new_tokens, temperature, seed,
                               use_cache=True)


def parameter_digest(model):
    """Stream parameter bytes through a checksum without holding a second model copy."""
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        data = parameter.detach().cpu().contiguous().view(torch.uint8).numpy()
        digest.update(memoryview(data))
    return digest.hexdigest()
