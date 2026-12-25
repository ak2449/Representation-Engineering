"""Offline tests. Synthetic cases plus integration against the pinned local checkpoint."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from src import activations, attention, generation, interventions
from src.model import encode, get_next_token_distribution, inspect_tokens, load_model, stable_softmax


class Operations(unittest.TestCase):
    def test_causal_mask_and_multiple_heads(self):
        # Zero dot products make each row the mean of the visible values.
        q = torch.zeros(2, 4, 3, 2)
        k = torch.zeros(2, 2, 3, 2)
        v = torch.arange(k.numel()).reshape_as(k).float()
        result, weights = attention.grouped_attention(q, k, v)
        self.assertEqual(result.shape, q.shape)
        self.assertFalse(weights.triu(1).any())
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
        for i in range(3):
            expected = v[:, :, :i+1].mean(dim=2).repeat_interleave(2, dim=1)
            torch.testing.assert_close(result[:, :, i], expected)
        with self.assertRaises(ValueError):
            attention.grouped_attention(q[:, :3], k, v)
        self.assertTrue(torch.equal(attention.split_heads(attention.join_heads(q), 4), q))

    def test_rotations(self):
        freq = attention.rope_frequencies(8, 10000., "cpu")
        x = torch.arange(48, dtype=torch.float32).reshape(2, 1, 3, 8) / 10
        pos = torch.arange(3)[None]
        rotated = attention.rotate(x, pos, freq)
        torch.testing.assert_close(x.norm(dim=-1), rotated.norm(dim=-1))
        shifted = attention.rotate(x, pos + 3, freq)
        torch.testing.assert_close(rotated @ rotated.mT, shifted @ shifted.mT)
        self.assertTrue(torch.equal(rotated[:, :, 0], x[:, :, 0]))

    def test_probability_filters(self):
        z = torch.tensor([2., -1., 0., 1.])
        torch.testing.assert_close(stable_softmax(z+10000), z.softmax(0))
        torch.testing.assert_close(generation.sampling_probs(z, temperature=2.), (z/2).softmax(0))
        # Nucleus mass must include the token crossing p and use the original order.
        log_p = torch.tensor([.2, .5, .3]).log()
        torch.testing.assert_close(generation.sampling_probs(log_p, top_p=.7),
                                   torch.tensor([0., .625, .375]))
        torch.testing.assert_close(generation.sampling_probs(log_p, top_k=2, top_p=.6),
                                   torch.tensor([0., 1., 0.]))
        for kwargs in (dict(top_p=0), dict(top_k=0), dict(top_k=5), dict(temperature=-1)):
            with self.assertRaises(ValueError):
                generation.sampling_probs(z, **kwargs)

    def test_eos_and_limit(self):
        class Fixed:
            device = "cpu"
            generation_config = SimpleNamespace(eos_token_id=[2, 1])

            def __call__(self, ids, **kwargs):
                return SimpleNamespace(logits=torch.tensor([[[0., 5., 1.]]]))

        ids = torch.tensor([[0]])
        self.assertEqual(generation.decode(Fixed(), ids, 3), [1])
        self.assertEqual(generation.decode(Fixed(), ids, 0), [])
        with self.assertRaises(ValueError):
            generation.decode(Fixed(), ids, -1)

    def test_hook_cleanup_on_failure(self):
        layer = nn.Identity()
        x = torch.arange(12).reshape(1, 3, 4)
        with self.assertRaisesRegex(RuntimeError, "test exception"):
            with activations.capture(inputs={"in": layer}, outputs={"out": layer}) as captured:
                with interventions.intervene(layer, lambda h: h + 1, positions=[1]):
                    y = layer(x)
                    self.assertTrue(torch.equal(x[:, 1]+1, y[:, 1]))
                    self.assertTrue(torch.equal(x[:, 0], y[:, 0]))
                    self.assertTrue(torch.equal(captured["in"], x))
                    raise RuntimeError("test exception")
        self.assertFalse(layer._forward_hooks or layer._forward_pre_hooks)
        self.assertTrue(torch.equal(layer(x), x))


class Qwen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(3)
        cls.model, cls.tok = load_model(device="cpu")
        cls.prompt = "The capital of France is"
        cls.ids = encode(cls.model, cls.tok, cls.prompt)

    @classmethod
    def tearDownClass(cls):
        del cls.model, cls.tok
        torch.set_num_threads(cls.old_threads)

    @torch.no_grad()
    def test_lookup_and_readouts(self):
        m = self.model
        info = inspect_tokens(self.tok, self.prompt)
        self.assertEqual(info["ids"], [785, 6722, 315, 9625, 374])
        self.assertEqual(info["text"], self.prompt)
        self.assertIs(m.get_input_embeddings().weight, m.get_output_embeddings().weight)
        states = m.model(self.ids, use_cache=False, output_hidden_states=True).hidden_states
        torch.testing.assert_close(m.get_input_embeddings().weight[self.ids], states[0])
        args = (m, self.tok, self.prompt, [0, 11, 23], [-1, 3, -1])
        first = activations.extract_activations(*args)
        again = activations.extract_activations(*args)
        for i, values in first.items():
            self.assertEqual(tuple(values.shape), (3, 896))
            self.assertTrue(torch.equal(values, again[i]))
            observed = m.model.norm(values) if i == 23 else values
            torch.testing.assert_close(observed, states[i+1][0, [-1, 3, -1]])
        with self.assertRaises(IndexError):
            activations.extract_activations(m, self.tok, self.prompt, [0], [-6])
        with self.assertRaises(ValueError):
            activations.extract_activations(m, self.tok, self.prompt, [24], [0])

    @torch.no_grad()
    def test_manual_attention_block_and_logits(self):
        m = self.model
        block = m.model.layers[0]
        inputs = torch.cat([self.ids, encode(m, self.tok, "The capital of Germany is")])
        ref = m(inputs, use_cache=False, output_hidden_states=True, output_attentions=True)
        x = ref.hidden_states[0]
        pos = torch.arange(inputs.shape[1])[None]
        normed = attention.rms_norm(x, block.input_layernorm)
        torch.testing.assert_close(normed, block.input_layernorm(x))
        _, weights = attention.manual_attention(normed, block.self_attn, pos)
        torch.testing.assert_close(weights, ref.attentions[0], atol=1e-4, rtol=1e-5)
        manual = attention.manual_block(x, block, pos)
        torch.testing.assert_close(manual, ref.hidden_states[1], atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(ref.hidden_states[-1] @ m.lm_head.weight.T, ref.logits)
        z, p = get_next_token_distribution(m, self.tok, self.prompt)
        # An FP32 reduction across 151,936 entries can itself be inaccurate.
        torch.testing.assert_close(p.double(), z.double().softmax(-1), atol=1e-7, rtol=1e-5)
        torch.testing.assert_close(p.sum(), torch.tensor(1.), atol=1e-6, rtol=1e-6)

    def test_generation_and_cache(self):
        m = self.model
        chosen, errors = generation.compare_cache(m, self.ids, steps=5)
        self.assertEqual(len(errors), 5)
        for cached in (False, True):
            self.assertEqual(chosen, generation.reference_greedy(m, self.ids, 5, use_cache=cached))
        sample = lambda: generation.decode(m, self.ids, 4, .8, 7, top_k=40, top_p=.9)
        self.assertEqual(sample(), sample())
        self.assertEqual(generation.cache_bytes(m.config, 5, m.dtype), 122880)

    def test_paired_alignment(self):
        m, t = self.model, self.tok
        pairs = [("What is two plus two?", "Four."), ("Where?", "At home.")]
        a, b = "Check.\n{stimulus}", "Read.\n{stimulus}"
        exp, ref = activations.paired_activations(m, t, pairs, a, b, [1, 23])
        for layer in (1, 23):
            self.assertEqual(tuple(exp[layer].shape), (2, 896))
            self.assertEqual(exp[layer].shape, ref[layer].shape)
            row = activations.extract_activations(m, t, "Read.\nQuestion: Where?\nAnswer: At home.", [layer], [-1])
            torch.testing.assert_close(ref[layer][1:], row[layer])
        with self.assertRaises(ValueError):
            activations.paired_activations(m, t, pairs, "{stimulus}!", b, [0])
        with self.assertRaises(ValueError):
            activations.paired_activations(m, t, pairs, "Read {stimulus}", b, [0])

    def test_intervention_is_temporary(self):
        m, t = self.model, self.tok
        target = m.model.layers[3]
        before = interventions.parameter_digest(m)
        clean = get_next_token_distribution(m, t, self.prompt)[0]
        with interventions.intervene(target, lambda x: x * 0):
            modified = get_next_token_distribution(m, t, self.prompt)[0]
        self.assertGreater((clean-modified).abs().max().item(), 0)
        direction = torch.ones(m.config.hidden_size) / m.config.hidden_size**.5
        baseline = generation.decode(m, self.ids, 3, use_cache=True)
        control = interventions.generate_with_steering(m, t, self.prompt, 3, direction, 0., max_new_tokens=3)
        self.assertEqual(control, baseline)
        interventions.generate_with_steering(m, t, self.prompt, 3, direction, 2., max_new_tokens=3)
        self.assertTrue(torch.equal(clean, get_next_token_distribution(m, t, self.prompt)[0]))
        self.assertFalse(target._forward_hooks)
        self.assertEqual(before, interventions.parameter_digest(m))


if __name__ == "__main__":
    unittest.main()
