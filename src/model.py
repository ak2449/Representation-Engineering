"""Loading and inspecting the pinned Qwen checkpoint."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def default_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_model(model_name=MODEL_NAME, device=None, *, local_files_only=True):
    """FP32 for numerical comparisons. Eager attention exposes per-head weights."""
    options = {"local_files_only": local_files_only}
    if model_name == MODEL_NAME:
        options["revision"] = REVISION
    tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32, attn_implementation="eager", **options
    )
    model.to(default_device() if device is None else device)
    model.eval()
    return model, tokenizer


def inspect_tokens(tokenizer, text):
    batch = tokenizer(text, add_special_tokens=False, return_tensors="pt")
    ids = batch.input_ids[0].tolist()
    return {
        "ids": ids,
        "symbols": tokenizer.convert_ids_to_tokens(ids),
        "decoded": [tokenizer.decode([i]) for i in ids],
        "text": tokenizer.decode(ids),
        "shape": tuple(batch.input_ids.shape),
        "attention_mask": batch.attention_mask,
    }


def encode(model, tokenizer, text):
    """One unpadded prompt, with no automatic chat template or added tokens."""
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
    if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
        raise ValueError("Expected one nonempty prompt")
    return ids.to(model.device)


def stable_softmax(logits):
    """Normalise the final axis. Each row must have at least one finite logit."""
    exp = (logits - logits.amax(dim=-1, keepdim=True)).exp()
    return exp / exp.sum(dim=-1, keepdim=True)


@torch.no_grad()
def get_next_token_distribution(model, tokenizer, text):
    ids = encode(model, tokenizer, text)
    z = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1]
    return z, stable_softmax(z)
