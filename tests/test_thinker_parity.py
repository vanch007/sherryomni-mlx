"""Full Qwen4 Thinker block parity & RAM-vs-mmap N-gram equivalence tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from sherryomni_mlx.config import ThinkerConfig
from sherryomni_mlx.ngram import QuantizedNgramStore
from sherryomni_mlx.pipeline import _replace_quantized_modules, _verify_and_load
from sherryomni_mlx.thinker import Qwen4ThinkerForCausalLM, ThinkerCache


class TestThinkerParity(unittest.TestCase):
    def _tiny_cfg(self) -> ThinkerConfig:
        return ThinkerConfig(
            vocab_size=512,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
            linear_conv_kernel_dim=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            output_gate_type="sigmoid",
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=8,
            num_experts_per_tok=2,
            hc_count=4,
            hc_lowrank=32,
            ple_layer_ids=[2],
            ple_embed_dim=256,
            ple_conv_kernel_size=4,
            ngram_size=3,
            heads_per_ngram=4,
            ngram_vocab_size_base=100,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=2,
            seed=1234,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=32,
            indexer_budget=8,
            indexer_compress_ratio=4,
            partial_rotary_factor=0.25,
            rope_theta=10000.0,
            mrope_section=[3, 3, 2],
            bos_token_id=1,
            eos_token_id=2,
        )

    def _make_ngram_store(self, tmpdir: Path, rows: int, dim: int, bits: int = 4, gs: int = 32):
        rng = np.random.default_rng(0)
        raw = mx.array(rng.standard_normal((rows, dim)).astype(np.float32)).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(raw, group_size=gs, bits=bits, mode="affine")
        mx.eval(wq, sc, bi)
        np.array(wq, dtype=np.uint32).tofile(tmpdir / "ngram_weight.bin")
        np.array(sc.view(mx.uint16), dtype=np.uint16).tofile(tmpdir / "ngram_scales.bin")
        np.array(bi.view(mx.uint16), dtype=np.uint16).tofile(tmpdir / "ngram_biases.bin")
        (tmpdir / "ngram_meta.json").write_text(
            json.dumps({"total_rows": rows, "dim": dim, "bits": bits, "group_size": gs})
        )

    def test_ngram_ram_vs_mmap_exact(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            self._make_ngram_store(d, rows=2048, dim=32, bits=4, gs=32)
            ram = QuantizedNgramStore.load(d, mmap=False)
            mm = QuantizedNgramStore.load(d, mmap=True)
            ids = np.array([[[0, 5, 100, 2047], [17, 42, 999, 1024]]], dtype=np.int64)
            a = np.array(ram.lookup(ids, dtype=mx.float32))
            b = np.array(mm.lookup(ids, dtype=mx.float32))
            self.assertTrue(np.array_equal(a, b))

    def test_thinker_prefill_vs_incremental_decode_and_qsa_indexer(self):
        cfg = self._tiny_cfg()
        mx.random.seed(42)
        model = Qwen4ThinkerForCausalLM(cfg)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ple = model.model.layers[1].ple.ple_embedding
            rows = ple.hash_table.padded_vocab_size
            dim = ple.hash_table.head_dim
            self._make_ngram_store(d, rows=rows, dim=dim, bits=4, gs=32)
            store_ram = QuantizedNgramStore.load(d, mmap=False)
            store_mm = QuantizedNgramStore.load(d, mmap=True)
            ple.attach_store(store_ram)

            # Sequence len 15 > indexer_budget (8) + compress_ratio - 1 (3) = 11 -> exercises QSA indexer!
            ids = np.array([[10, 20, 30, 2, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140]], dtype=np.int32)

            c_full = ThinkerCache.create(cfg)
            logits_full = model(ids, c_full, logits_to_keep=0, dtype=mx.float32)
            mx.eval(logits_full)

            # Prefill first 12 tokens, then decode 1 token at a time (exercises conv/PLE/GDN/KV/QSA state!)
            c_inc = ThinkerCache.create(cfg)
            _ = model(ids[:, :12], c_inc, logits_to_keep=1, dtype=mx.float32)
            step_logits = []
            for t in range(12, ids.shape[1]):
                lt = model(ids[:, t : t + 1], c_inc, logits_to_keep=1, dtype=mx.float32)
                mx.eval(lt)
                step_logits.append(lt)
            inc_tail = mx.concatenate(step_logits, axis=1)
            diff = float(mx.max(mx.abs(logits_full[:, 12:, :] - inc_tail)).item())
            self.assertLess(diff, 1e-4, f"prefill vs incremental decode max_diff={diff}")

            # Verify mmap gives identical output
            ple.attach_store(store_mm)
            c_mm = ThinkerCache.create(cfg)
            logits_mm = model(ids, c_mm, logits_to_keep=0, dtype=mx.float32)
            mx.eval(logits_mm)
            diff_mm = float(mx.max(mx.abs(logits_full - logits_mm)).item())
            self.assertLess(diff_mm, 1e-5, f"RAM vs mmap max_diff={diff_mm}")


if __name__ == "__main__":
    unittest.main()
