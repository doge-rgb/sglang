import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import flash_mla_sm120 as sm120_attn
from sglang.kernels.ops.attention.flash_mla_sm120 import (
    flashinfer_dsv4_decode_supports_num_heads,
    flashinfer_sparse_mla_forward,
)
from sglang.srt.runtime_context import get_resources, reset_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu")


class TestFlashInferSparseMLAAdapter(unittest.TestCase):
    def _mock_flashinfer(self, op):
        flashinfer = ModuleType("flashinfer")
        flashinfer.__path__ = []
        mla = ModuleType("flashinfer.mla")
        mla.trtllm_batch_decode_with_kv_cache_mla = op
        flashinfer.mla = mla
        return patch.dict(
            sys.modules,
            {"flashinfer": flashinfer, "flashinfer.mla": mla},
        )

    def test_maps_sglang_layout_to_public_flashinfer_api(self):
        captured = {}

        def fake_op(**kwargs):
            captured.update(kwargs)
            query = kwargs["query"]
            return query.new_full((*query.shape[:-1], kwargs["kv_lora_rank"]), 2)

        with self._mock_flashinfer(fake_op):
            output = flashinfer_sparse_mla_forward(
                q=torch.zeros((2, 8, 576), dtype=torch.bfloat16),
                kv_cache=torch.zeros((128, 1, 656), dtype=torch.uint8),
                indices=torch.tensor(
                    [[7, 9, -1, -1], [4, 6, 8, -1]], dtype=torch.int32
                ),
                seq_lens=torch.tensor([2, 3], dtype=torch.int32),
                workspace_buffer=torch.zeros(1024, dtype=torch.uint8),
                page_size=64,
                kv_cache_dim=656,
                qk_nope_head_dim=192,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sm_scale=0.125,
                skip_softmax_threshold_scale_factor=0.25,
            )

        self.assertEqual(tuple(captured["query"].shape), (2, 1, 8, 576))
        self.assertEqual(tuple(captured["kv_cache"].shape), (2, 1, 64, 656))
        self.assertEqual(tuple(captured["block_tables"].shape), (2, 1, 4))
        self.assertEqual(
            captured["block_tables"].tolist(),
            [[[7, 9, -1, -1]], [[4, 6, 8, -1]]],
        )
        self.assertEqual(captured["seq_lens"].tolist(), [2, 3])
        self.assertEqual(captured["max_seq_len"], 4)
        self.assertEqual(captured["sparse_mla_top_k"], 4)
        self.assertEqual(captured["qk_nope_head_dim"], 192)
        self.assertEqual(captured["bmm1_scale"], 0.125)
        self.assertEqual(captured["bmm2_scale"], 1.0)
        self.assertEqual(captured["kv_scale_format"], "arbitrary_fp32")
        self.assertEqual(captured["skip_softmax_threshold_scale_factor"], 0.25)
        self.assertNotIn("backend", captured)
        self.assertEqual(tuple(output.shape), (2, 8, 512))
        self.assertTrue(torch.all(output == 2))

    def test_public_capability_probe_and_tp16_head4_contracts(self):
        class FakeDecodeConfig:
            def __init__(self, *, runtime_pbs: bool):
                self.min_topk = 1
                self.max_num_tokens = 64
                self.max_num_heads = 128
                self.page_block_size = 64
                self.page_block_sizes = frozenset()
                self.page_block_size_is_runtime = runtime_pbs

            def supports_decode(
                self, num_heads: int, topk: int, *, num_tokens: int = 1, **kwargs
            ) -> bool:
                return (
                    1 <= num_tokens <= self.max_num_tokens
                    and 1 <= num_heads <= self.max_num_heads
                    and topk >= self.min_topk
                )

        calls = []

        def fake_paged_attention(
            q,
            kv_cache,
            indices,
            output,
            out_lse,
            sm_scale,
            **kwargs,
        ):
            calls.append(
                {
                    "q_shape": tuple(q.shape),
                    "kv_shape": tuple(kv_cache.shape),
                    "sink": kwargs.get("attn_sink"),
                    "mid_out_shape": (
                        None
                        if kwargs.get("mid_out") is None
                        else tuple(kwargs["mid_out"].shape)
                    ),
                    "mid_lse_shape": (
                        None
                        if kwargs.get("mid_lse") is None
                        else tuple(kwargs["mid_lse"].shape)
                    ),
                }
            )
            output.copy_(q[..., : output.shape[-1]])
            out_lse.zero_()

        runtime_pbs_flag = [True]
        flashinfer = ModuleType("flashinfer")
        flashinfer.__path__ = []
        mla = ModuleType("flashinfer.mla")
        mla.__path__ = []
        mla.supported_sparse_mla_sm120_configs = lambda **kw: {
            "dsv4": FakeDecodeConfig(runtime_pbs=runtime_pbs_flag[0])
        }
        sm120 = ModuleType("flashinfer.mla._sparse_mla_sm120")
        sm120._DECODE_MAX_TOKENS = 64
        sm120._decode_scratch_heads = (
            lambda h: 8 if h == 8 else ((int(h) + 15) // 16) * 16
        )
        sm120._sparse_mla_sm120_paged_attention = fake_paged_attention
        mla._sparse_mla_sm120 = sm120
        flashinfer.mla = mla

        sm120_attn._flashinfer_dsv4_decode_config.cache_clear()
        try:
            with patch.dict(
                sys.modules,
                {
                    "flashinfer": flashinfer,
                    "flashinfer.mla": mla,
                    "flashinfer.mla._sparse_mla_sm120": sm120,
                },
            ):
                self.assertTrue(flashinfer_dsv4_decode_supports_num_heads(4, 1))
                self.assertTrue(flashinfer_dsv4_decode_supports_num_heads(4, 64))
                self.assertFalse(flashinfer_dsv4_decode_supports_num_heads(4, 65))
                self.assertFalse(flashinfer_dsv4_decode_supports_num_heads(0, 1))
                self.assertTrue(
                    sm120_attn._flashinfer_dsv4_supports_page_block_size(256)
                )

                raw_kv = torch.zeros((2, 149760), dtype=torch.uint8)
                k_cache = raw_kv.as_strided((2, 256, 1, 584), (149760, 584, 584, 1))
                idx = torch.zeros((6, 1, 128), dtype=torch.int32)
                q_dec = (
                    torch.arange(6 * 4 * 512, dtype=torch.float32)
                    .to(torch.bfloat16)
                    .view(6, 1, 4, 512)
                )
                sink = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)

                with patch.object(sm120_attn, "_split_kv_pages_to_64") as mock_split:
                    out_dec, _ = sm120_attn._flash_mla_flashinfer(
                        q_dec,
                        k_cache,
                        idx,
                        None,
                        sink,
                        512,
                        512**-0.5,
                        None,
                        None,
                        None,
                    )
                    mock_split.assert_not_called()

                self.assertEqual(tuple(out_dec.shape), (6, 1, 4, 512))
                torch.testing.assert_close(out_dec, q_dec)
                self.assertEqual(calls[-1]["q_shape"], (6, 4, 512))
                self.assertEqual(calls[-1]["kv_shape"], (2, 256, 1, 584))
                self.assertEqual(calls[-1]["mid_out_shape"], (6, 16, 2, 512))
                self.assertEqual(calls[-1]["mid_lse_shape"], (6, 16, 2))

                # Older FlashInfer (page_block_size_is_runtime=False) must fall back to split!
                runtime_pbs_flag[0] = False
                sm120_attn._flashinfer_dsv4_decode_config.cache_clear()
                self.assertFalse(
                    sm120_attn._flashinfer_dsv4_supports_page_block_size(256)
                )
                with patch.object(
                    sm120_attn, "_split_kv_pages_to_64", return_value=raw_kv
                ) as mock_split:
                    sm120_attn._flash_mla_flashinfer(
                        q_dec,
                        k_cache,
                        idx,
                        None,
                        sink,
                        512,
                        512**-0.5,
                        None,
                        None,
                        None,
                    )
                    mock_split.assert_called_once()

                # Prefill at TP=16 (H=4 < 8) pads to 8 heads and slices back to 4
                runtime_pbs_flag[0] = True
                sm120_attn._flashinfer_dsv4_decode_config.cache_clear()
                q_pre = torch.ones((96, 1, 4, 512), dtype=torch.bfloat16) * 3.0
                idx_pre = torch.zeros((96, 1, 128), dtype=torch.int32)
                with patch.object(sm120_attn, "_split_kv_pages_to_64") as mock_split:
                    out_pre, _ = sm120_attn._flash_mla_sm120_prefill(
                        q_pre,
                        k_cache,
                        idx_pre,
                        None,
                        sink,
                        512,
                        512**-0.5,
                        None,
                        None,
                        None,
                    )
                    mock_split.assert_not_called()

                self.assertEqual(calls[-1]["q_shape"], (96, 8, 512))
                self.assertEqual(tuple(calls[-1]["sink"].shape), (8,))
                self.assertEqual(tuple(out_pre.shape), (96, 1, 4, 512))
                self.assertTrue(torch.all(out_pre == 3.0))
        finally:
            sm120_attn._flashinfer_dsv4_decode_config.cache_clear()
            reset_context()


if __name__ == "__main__":
    unittest.main()
