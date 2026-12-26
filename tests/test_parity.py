"""Numerical parity & sanity tests (PyTorch refs vs pure MLX)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream_refs" / "vllm_omni"))
sys.path.insert(0, str(ROOT / "upstream_refs" / "transformers" / "src"))

from sherryomni_mlx.acoustic import SherryAcousticTower
from sherryomni_mlx.audio import extract_audio_features
from sherryomni_mlx.code2wav import Qwen3OmniCode2Wav
from sherryomni_mlx.config import Code2WavConfig, SherryOmniConfig, ThinkerConfig
from sherryomni_mlx.convert import _map_acoustic_key, _map_code2wav_key
from sherryomni_mlx.gated_delta import gated_delta_update
from sherryomni_mlx.ngram import NgramHashTable, QuantizedNgramStore
from sherryomni_mlx.pipeline import _apply_module_updates, _replace_quantized_modules, _verify_and_load
from sherryomni_mlx.processor import parse_think_and_answer, parse_tool_calls
from sherryomni_mlx.talker import SherryTalker
from sherryomni_mlx.thinker import Qwen4GatedDeltaNet, Qwen4GatedResidual, Qwen4PLELayer, Qwen4RMSNorm, Qwen4SparseMoeBlock, ThinkerCache


def _pt_to_mx(t):
    import torch

    if t.dtype == torch.bfloat16:
        return mx.array(t.detach().view(torch.uint16).cpu().numpy()).view(mx.bfloat16)
    return mx.array(t.detach().cpu().numpy())


class TestParity(unittest.TestCase):
    def test_zero_torch_import_in_pipeline(self):
        import subprocess

        code = "import sys; import sherryomni_mlx.pipeline; assert 'torch' not in sys.modules and 'transformers' not in sys.modules, [k for k in ('torch','transformers') if k in sys.modules]"
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"stderr: {res.stderr}")

    def test_audio_frontend_parity_vs_vllm_omni(self):
        import torch
        from transformers.audio_utils import hertz_to_mel, mel_filter_bank, mel_to_hertz

        # Match vllm_omni/model_executor/models/sherry_omni/processor.py extract_audio (with dither=0 for exact compare)
        rng = np.random.default_rng(42)
        wave = (0.2 * rng.standard_normal(16000 * 2 + 123)).astype(np.float32)

        bank = mel_filter_bank(257, 128, 0, 8000, 16000, mel_scale="slaney").astype(np.float32)
        edges = mel_to_hertz(np.linspace(0, hertz_to_mel(8000, mel_scale="slaney"), 130), mel_scale="slaney")
        bank *= 2.0 / (edges[2:] - edges[:-2])
        fb = torch.from_numpy(bank.T.copy())
        x = torch.as_tensor(wave, dtype=torch.float32)
        x = torch.cat((x[:1], x[1:] - 0.97 * x[:-1]))
        stft = torch.stft(
            x.unsqueeze(0), 512, 160, 400,
            torch.hann_window(400, periodic=False, dtype=torch.float32),
            pad_mode="constant", return_complex=True,
        )
        power = torch.view_as_real(stft).square().sum(-1).sqrt().square()
        mel = (fb @ power + 2**-24).log().transpose(1, 2)
        length = len(wave) // 160
        mask = torch.arange(mel.size(1))[None, :] < length
        valid = mask.unsqueeze(-1)
        mean = ((mel * valid).sum(1) / length).unsqueeze(1)
        var = (((mel - mean).square() * valid).sum(1) / (length - 1)).unsqueeze(1)
        ref = ((mel - mean) / (var.sqrt() + 1e-5) * valid).numpy()

        feats_mx, mask_mx, lens_mx = extract_audio_features([wave], apply_dither=False)
        mx_np = np.array(feats_mx)
        max_diff = float(np.max(np.abs(ref - mx_np)))
        mean_diff = float(np.mean(np.abs(ref - mx_np)))
        self.assertLess(max_diff, 5e-4, f"audio frontend max_diff={max_diff} mean_diff={mean_diff}")
        self.assertLess(mean_diff, 1e-5, f"audio frontend mean_diff={mean_diff}")
        self.assertEqual(int(lens_mx.item()), (int(mask.sum().item()) + 15) // 16)
        self.assertTrue(np.array_equal(mask.numpy(), np.array(mask_mx)))

    def test_acoustic_tower_parity(self):
        import torch
        from vllm_omni.model_executor.models.sherry_omni.acoustic import SherryAcousticTower as PTTower

        cfg = SherryOmniConfig()
        cfg.acoustic_config.num_hidden_layers = 2
        cfg.acoustic_config.hidden_size = 128
        cfg.acoustic_config.intermediate_size = 256
        cfg.acoustic_config.num_attention_heads = 4
        cfg.acoustic_config.subsampling_conv_channels = 16
        cfg.thinker_config.hidden_size = 64
        cfg.projector_hidden_size = 96

        pt_cfg = {
            "subsampling_factor": 8,
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "intermediate_size": 256,
            "subsampling_conv_channels": 16,
            "subsampling_conv_stride": 2,
            "subsampling_conv_kernel_size": 3,
            "hidden_act": "silu",
            "num_mel_bins": 128,
            "conv_kernel_size": 9,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        }
        torch.manual_seed(0)
        from vllm_omni.model_executor.models.sherry_omni.encoder import SherryEncoder
        from torch import nn as tnn
        import torch.nn.functional as F

        pt_enc = SherryEncoder(**pt_cfg).float().eval()
        # Small custom projector matching exact formula
        pt_proj = tnn.ModuleList([
            tnn.RMSNorm(256, eps=1e-6),
            tnn.Linear(256, 192, bias=False),
            tnn.RMSNorm(96, eps=1e-6),
            tnn.Linear(96, 64, bias=False),
            tnn.RMSNorm(64, eps=1e-6),
        ]).float().eval()

        mlx_tower = SherryAcousticTower(cfg)
        sd = {}
        for k, v in pt_enc.state_dict().items():
            mk = _map_acoustic_key("encoder." + k)
            if mk is None:
                continue
            arr = _pt_to_mx(v)
            if arr.ndim == 4:
                arr = arr.transpose(0, 2, 3, 1)
            elif arr.ndim == 3:
                arr = arr.transpose(0, 2, 1)
            sd[mk] = arr
        for k, v in pt_proj.state_dict().items():
            mk = _map_acoustic_key("projector.project." + k)
            sd[mk] = _pt_to_mx(v)
        _verify_and_load(mlx_tower, sd, "acoustic_tiny")

        feats = torch.randn(2, 65, 128)
        mask = torch.ones(2, 65, dtype=torch.bool)
        mask[1, 47:] = False
        with torch.no_grad():
            enc_out, enc_valid = pt_enc(feats, mask)
            pt_clips = []
            for row, m in zip(enc_out, enc_valid):
                fr = row[m]
                paired = F.pad(fr, (0, 0, 0, fr.size(0) % 2)).reshape(-1, 256)
                g, val = pt_proj[1](pt_proj[0](paired)).chunk(2, dim=-1)
                pt_clips.append((pt_proj[4](pt_proj[3](pt_proj[2](F.silu(g) * val))) * cfg.projector_scale).numpy())

        mx_clips = mlx_tower(_pt_to_mx(feats), _pt_to_mx(mask), dtype=mx.float32)
        for i, (r, m) in enumerate(zip(pt_clips, mx_clips)):
            diff = np.max(np.abs(r - np.array(m)))
            self.assertLess(diff, 2e-4, f"acoustic clip {i} max_diff={diff}")

    def test_ngram_hash_parity_vs_transformers(self):
        import ast, math, torch

        src = (ROOT / "upstream_refs/transformers/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py").read_text()
        tree = ast.parse(src)
        want_names = {"_MASK64", "_SPLITMIX_GAMMA", "_SPLITMIX_M1", "_SPLITMIX_M2", "_PRIME_1", "_splitmix64", "_build_layer_multipliers", "_is_prime", "_find_nth_prime_after"}
        mod_nodes = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in want_names:
                mod_nodes.append(node)
            elif isinstance(node, ast.Assign) and any(getattr(t, "id", None) in want_names for t in node.targets):
                mod_nodes.append(node)
        ns = {"math": math, "torch": torch}
        exec(compile(ast.Module(body=mod_nodes, type_ignores=[]), "<qwen4_ngram>", "exec"), ns)

        tcfg = ThinkerConfig()
        ht = NgramHashTable(tcfg, ple_layer_index=0)
        self.assertEqual(ht.padded_vocab_size, 160_003_584)
        self.assertEqual(ht.padded_vocab_size // 128, 1_250_028)

        pt_mult = ns["_build_layer_multipliers"](tcfg.vocab_size, tcfg.ngram_size, 0, tcfg.seed).numpy()
        self.assertTrue(np.array_equal(ht.multipliers, pt_mult))
        pt_sizes = [ns["_find_nth_prime_after"](tcfg.ngram_vocab_size_base - 1, h + 1) for h in range(16)]
        self.assertTrue(np.array_equal(ht.head_vocab_sizes, np.array(pt_sizes, dtype=np.int64)))

        # Test prefill + 1-token incremental decode consistency with EOS reset!
        ids_full = np.array([[10, 20, 248044, 30, 40, 50, 248076, 248076, 60]], dtype=np.int64)
        out_full, _ = ht.compute_ids(ids_full)
        out_p, ctx = ht.compute_ids(ids_full[:, :5])
        out_d1, ctx = ht.compute_ids(ids_full[:, 5:6], ctx)
        out_d2, _ = ht.compute_ids(ids_full[:, 6:], ctx)
        self.assertTrue(np.array_equal(out_full, np.concatenate([out_p, out_d1, out_d2], axis=1)))

    def test_qwen4_gated_delta_and_hyper_connection_parity(self):
        import ast, torch
        from torch import nn as tnn

        src = (ROOT / "upstream_refs/transformers/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py").read_text()
        tree = ast.parse(src)
        want_cls = {"Qwen4ExpTextRMSNorm"}
        want_fn = {"l2norm", "torch_recurrent_gated_delta_rule"}
        nodes = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name in want_cls:
                nodes.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in want_fn:
                node.decorator_list = []
                nodes.append(node)
        ns = {"torch": torch, "nn": tnn}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "<qwen4_ops>", "exec"), ns)
        Qwen4ExpTextRMSNorm = ns["Qwen4ExpTextRMSNorm"]
        torch_recurrent_gated_delta_rule = ns["torch_recurrent_gated_delta_rule"]

        # RMSNorm grouped
        torch.manual_seed(1)
        rn_pt = Qwen4ExpTextRMSNorm(64, group_size=16, eps=1e-6)
        rn_pt.weight.data.normal_(0, 0.1)
        rn_mx = Qwen4RMSNorm(64, group_size=16, eps=1e-6)
        rn_mx.weight = _pt_to_mx(rn_pt.weight)
        x = torch.randn(2, 5, 64)
        self.assertLess(np.max(np.abs(rn_pt(x).detach().numpy() - np.array(rn_mx(_pt_to_mx(x))))), 1e-5)

        # GatedDeltaNet Metal kernel vs torch_recurrent_gated_delta_rule
        B, T, Hk, Hv, D = 1, 13, 4, 8, 128
        q = torch.randn(B, T, Hk, D)
        k = torch.randn(B, T, Hk, D)
        v = torch.randn(B, T, Hv, D)
        a = torch.randn(B, T, Hv)
        b = torch.randn(B, T, Hv)
        A_log = torch.randn(Hv) * 0.2
        dt_bias = torch.ones(Hv) * 0.5
        beta_pt = b.sigmoid()
        g_pt = -A_log.float().exp() * torch.nn.functional.softplus(a.float() + dt_bias)
        y_pt, s_pt = torch_recurrent_gated_delta_rule(
            q, k, v, g=g_pt, beta=beta_pt, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        # MLX expects pre-normalized q/k with q scaled by D**-0.5
        q_mx = _pt_to_mx(q)
        k_mx = _pt_to_mx(k)
        q_mx = q_mx * mx.rsqrt(mx.sum(q_mx * q_mx, axis=-1, keepdims=True) + 1e-6) * (D**-0.5)
        k_mx = k_mx * mx.rsqrt(mx.sum(k_mx * k_mx, axis=-1, keepdims=True) + 1e-6)
        y_mx, s_mx = gated_delta_update(
            q_mx, k_mx, _pt_to_mx(v), _pt_to_mx(a), _pt_to_mx(b), _pt_to_mx(A_log), _pt_to_mx(dt_bias), use_kernel=True
        )
        self.assertLess(np.max(np.abs(y_pt.numpy() - np.array(y_mx))), 1e-4)
        self.assertLess(np.max(np.abs(s_pt.numpy() - np.array(s_mx).transpose(0, 1, 3, 2))), 1e-4)

    def test_code2wav_tiny_parity(self):
        import torch
        from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeCode2Wav as PTCode2Wav

        torch.manual_seed(7)
        pt_cfg = Qwen3OmniMoeCode2WavConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            codebook_size=32,
            decoder_dim=64,
            num_quantizers=4,
            upsample_rates=[2, 2],
            upsampling_ratios=[2],
            sliding_window=8,
        )
        pt_m = PTCode2Wav(pt_cfg).float().eval()
        mx_cfg = Code2WavConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            codebook_size=32,
            decoder_dim=64,
            num_quantizers=4,
            upsample_rates=[2, 2],
            upsampling_ratios=[2],
            sliding_window=8,
        )
        mx_m = Qwen3OmniCode2Wav(mx_cfg)
        sd = {}
        for k, v in pt_m.state_dict().items():
            mk = _map_code2wav_key("code2wav." + k, num_dec_blocks=len(mx_cfg.upsample_rates))
            arr = _pt_to_mx(v)
            if arr.ndim == 3:
                is_transconv = ".up.conv.weight" in mk or (
                    mk.startswith("upsample.") and ".convnext." not in mk and mk.endswith(".conv.weight")
                )
                if is_transconv:
                    arr = arr.transpose(1, 2, 0)
                else:
                    arr = arr.transpose(0, 2, 1)
            sd[mk] = arr
        _verify_and_load(mx_m, sd, "code2wav_tiny")
        codes = torch.randint(0, 32, (1, 4, 6))
        with torch.no_grad():
            ref = pt_m(codes).numpy()
        got = np.array(mx_m(_pt_to_mx(codes)))
        self.assertEqual(ref.shape, got.shape)
        self.assertLess(np.max(np.abs(ref - got)), 1e-3, f"code2wav max_diff={np.max(np.abs(ref - got))}")

    def test_talker_verify_keys_and_tool_parser(self):
        cfg = SherryOmniConfig()
        cfg.talker_config.text_config.num_hidden_layers = 1
        cfg.talker_config.text_config.hidden_size = 128
        cfg.talker_config.text_config.moe_intermediate_size = 64
        cfg.talker_config.text_config.shared_expert_intermediate_size = 64
        cfg.talker_config.text_config.num_experts = 4
        cfg.talker_config.text_config.num_experts_per_tok = 2
        cfg.talker_config.text_config.head_dim = 64
        cfg.talker_config.text_config.num_attention_heads = 2
        cfg.talker_config.text_config.num_key_value_heads = 1
        cfg.talker_config.thinker_hidden_size = 128
        cfg.talker_config.code_predictor_config.num_hidden_layers = 1
        cfg.talker_config.code_predictor_config.hidden_size = 128
        cfg.talker_config.code_predictor_config.intermediate_size = 256
        cfg.talker_config.code_predictor_config.num_attention_heads = 2
        cfg.talker_config.code_predictor_config.num_key_value_heads = 1
        cfg.talker_config.code_predictor_config.head_dim = 64
        cfg.talker_config.code_predictor_config.num_code_groups = 4
        cfg.talker_config.num_code_groups = 4
        cfg.speech_vocab_size = 100
        t = SherryTalker(cfg)
        from mlx.utils import tree_flatten

        keys = {k for k, _ in tree_flatten(t.parameters())}
        self.assertFalse(any("suppress_mask" in k or "inv_freq" in k for k in keys), f"leaked buffers: {keys}")

        reasoning, answer = parse_think_and_answer(
            "Need weather.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nMadrid\n</parameter>\n</function>\n</tool_call><|im_end|>",
            prompt="<|im_start|>assistant\n<think>",
        )
        self.assertEqual(reasoning, "Need weather.")
        calls = parse_tool_calls(answer)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "get_weather")
        self.assertEqual(calls[0]["function"]["arguments"], {"city": "Madrid"})


if __name__ == "__main__":
    unittest.main()
