#!/usr/bin/env python3
"""
RTX 4060 KV-cache evaluation on Qwen2.5-0.5B-Instruct (BF16).

Runs an identical Triton online-softmax GQA decode kernel across four backends:
  1. Static 4K (pre-allocated contiguous buffer)
  2. PagedAttention (vLLM-style 16-token blocks, unscrubbed and scrubbed)
  3. Microsoft vAttention (2 MiB CUDA VMM, megacache=True)
  4. verified-kv-cache (Rust CacheManager<VmmContext>, 2 MiB pages, zero-copy pointer table)

Experiments:
  - decode_b1 / decode_b8 / decode_b16: 500-token decode throughput, latency, and VRAM
  - fragmentation: B=8 physical VRAM curve (seq=32..2048) and recycled-block leak check
  - churn: 48-request mixed-length (64..960 tok) continuous-batching trace at B=8
"""

import argparse
import ctypes
import json
import math
import os
import random
import subprocess
import sys
import time
from typing import Any

import torch
import triton
import triton.language as tl
import vmm_tensor_ext
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward

DEFAULT_BRIDGE_SO = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "rust-bridge",
    "target",
    "release",
    "libverified_kv_bridge.so",
)
BRIDGE_SO = os.environ.get("VERIFIED_KV_BRIDGE", DEFAULT_BRIDGE_SO)
PAGE_BYTES = 2 * 1024 * 1024  # 2 MiB
BLOCK_TOKENS = 16  # Standard vLLM PagedAttention block size
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


# Rust FFI bridge (verified-kv-cache crate)

def load_rust_bridge() -> ctypes.CDLL:
    lib = ctypes.CDLL(BRIDGE_SO)
    lib.kv_new.argtypes = [ctypes.c_int32]
    lib.kv_new.restype = ctypes.c_void_p
    lib.kv_page_bytes.argtypes = [ctypes.c_void_p]
    lib.kv_page_bytes.restype = ctypes.c_size_t
    lib.kv_create_request.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.kv_create_request.restype = ctypes.c_int32
    lib.kv_prepare.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_size_t]
    lib.kv_prepare.restype = ctypes.c_int32
    lib.kv_view_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.kv_view_ptr.restype = ctypes.c_uint64
    lib.kv_view_prepared.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.kv_view_prepared.restype = ctypes.c_size_t
    lib.kv_commit.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_size_t]
    lib.kv_commit.restype = ctypes.c_int32
    lib.kv_release_request.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.kv_release_request.restype = ctypes.c_int32
    lib.kv_stats_free_pages.argtypes = [ctypes.c_void_p]
    lib.kv_stats_free_pages.restype = ctypes.c_size_t
    lib.kv_stats_prepared_bytes.argtypes = [ctypes.c_void_p]
    lib.kv_stats_prepared_bytes.restype = ctypes.c_size_t
    lib.kv_destroy.argtypes = [ctypes.c_void_p]
    lib.kv_destroy.restype = None
    return lib


class RustKvManager:
    def __init__(self, lib: ctypes.CDLL, device: int = 0):
        self.lib = lib
        self.ptr = lib.kv_new(device)
        assert self.ptr, "kv_new failed"
        assert int(lib.kv_page_bytes(self.ptr)) == PAGE_BYTES

    def create_request(self, cap_bytes: int) -> int:
        h = int(self.lib.kv_create_request(self.ptr, cap_bytes))
        assert h >= 0
        return h

    def prepare(self, h: int, target_bytes: int) -> None:
        assert int(self.lib.kv_prepare(self.ptr, h, target_bytes)) == 0

    def view_ptr(self, h: int) -> int:
        p = int(self.lib.kv_view_ptr(self.ptr, h))
        assert p != 0
        return p

    def release_request(self, h: int) -> None:
        assert int(self.lib.kv_release_request(self.ptr, h)) == 0

    def free_pages(self) -> int:
        return int(self.lib.kv_stats_free_pages(self.ptr))

    def prepared_bytes(self) -> int:
        return int(self.lib.kv_stats_prepared_bytes(self.ptr))

    def close(self) -> None:
        if self.ptr:
            self.lib.kv_destroy(self.ptr)
            self.ptr = None


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


# Triton online-softmax GQA decode kernels shared across all backends
# Layout for verified-kv-cache per-tenant VaReservation (12,288 B/token):
#   [max_ctx, 2 (K/V), num_layers=24, num_kv_heads=2, head_dim=64] BF16
#   Token stride in elements = 2 * 24 * 2 * 64 = 6144 bf16 elems (= 12,288 B)
#   K/V stride = 24 * 2 * 64 = 3072 bf16 elems
#   Layer stride = 2 * 64 = 128 bf16 elems
#   Head stride = 64 bf16 elems

@triton.jit
def _write_kv_ptr_table_kernel(
    base_ptrs_ptr,   # int64[B] raw CUdeviceptr per tenant
    k_in_ptr,        # bf16[B, H_kv, D]
    v_in_ptr,        # bf16[B, H_kv, D]
    pos_ptr,         # int32[B] token write position per tenant
    layer_idx,
    stride_tok: tl.constexpr,
    stride_kv: tl.constexpr,
    stride_layer: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, HEAD_DIM)

    base_addr = tl.load(base_ptrs_ptr + b).to(tl.uint64)
    pos = tl.load(pos_ptr + b).to(tl.int64)
    in_off = (b * H_KV + h) * HEAD_DIM + d
    k_val = tl.load(k_in_ptr + in_off)
    v_val = tl.load(v_in_ptr + in_off)

    # Convert uint64 byte address to bf16 pointer
    k_dst = base_addr.to(tl.pointer_type(tl.bfloat16)) + pos * stride_tok + layer_idx * stride_layer + h * HEAD_DIM + d
    v_dst = base_addr.to(tl.pointer_type(tl.bfloat16)) + pos * stride_tok + stride_kv + layer_idx * stride_layer + h * HEAD_DIM + d
    tl.store(k_dst, k_val)
    tl.store(v_dst, v_val)


@triton.jit
def _gqa_decode_ptr_table_kernel(
    q_ptr,           # bf16[B, H_q, D]
    base_ptrs_ptr,   # int64[B] raw CUdeviceptr per tenant
    seq_lens_ptr,    # int32[B]
    out_ptr,         # bf16[B, H_q, D]
    layer_idx,
    scale,
    stride_tok: tl.constexpr,
    stride_kv: tl.constexpr,
    stride_layer: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    gqa_group = H_Q // H_KV
    hkv = hq // gqa_group

    d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + (b * H_Q + hq) * HEAD_DIM + d).to(tl.float32) * scale

    base_addr = tl.load(base_ptrs_ptr + b).to(tl.uint64)
    seq_len = tl.load(seq_lens_ptr + b)
    base_bf16 = base_addr.to(tl.pointer_type(tl.bfloat16))
    k_base = base_bf16 + layer_idx * stride_layer + hkv * HEAD_DIM
    v_base = k_base + stride_kv

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_len
        offs_2d = offs_n[:, None].to(tl.int64) * stride_tok + d[None, :]
        k = tl.load(k_base + offs_2d, mask=mask_n[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_base + offs_2d, mask=mask_n[:, None], other=0.0).to(tl.float32)

        qk = tl.sum(k * q[None, :], axis=1)
        qk = tl.where(mask_n, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.exp(qk - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_ij

    out = (acc / l_i).to(tl.bfloat16)
    tl.store(out_ptr + (b * H_Q + hq) * HEAD_DIM + d, out)


# Layout for PagedAttention (vLLM 16-token blocks):
#   k_pool, v_pool: [num_blocks, num_layers, BLOCK_TOKENS=16, H_kv=2, D=64] BF16
@triton.jit
def _write_kv_paged_kernel(
    k_pool_ptr,
    v_pool_ptr,
    block_tables_ptr,  # int32[B, max_blocks_per_req]
    k_in_ptr,          # bf16[B, H_kv, D]
    v_in_ptr,          # bf16[B, H_kv, D]
    pos_ptr,           # int32[B]
    layer_idx,
    max_blocks_per_req,
    stride_block: tl.constexpr,
    stride_layer: tl.constexpr,
    stride_slot: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, HEAD_DIM)

    pos = tl.load(pos_ptr + b)
    log_blk = pos // BLOCK_TOKENS
    slot = pos % BLOCK_TOKENS
    phys_blk = tl.load(block_tables_ptr + b * max_blocks_per_req + log_blk).to(tl.int64)

    in_off = (b * H_KV + h) * HEAD_DIM + d
    k_val = tl.load(k_in_ptr + in_off)
    v_val = tl.load(v_in_ptr + in_off)

    dst_off = phys_blk * stride_block + layer_idx * stride_layer + slot * stride_slot + h * HEAD_DIM + d
    tl.store(k_pool_ptr + dst_off, k_val)
    tl.store(v_pool_ptr + dst_off, v_val)


@triton.jit
def _gqa_decode_paged_kernel(
    q_ptr,             # bf16[B, H_q, D]
    k_pool_ptr,
    v_pool_ptr,
    block_tables_ptr,  # int32[B, max_blocks_per_req]
    seq_lens_ptr,      # int32[B]
    out_ptr,           # bf16[B, H_q, D]
    layer_idx,
    scale,
    max_blocks_per_req,
    stride_block: tl.constexpr,
    stride_layer: tl.constexpr,
    stride_slot: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    gqa_group = H_Q // H_KV
    hkv = hq // gqa_group

    d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + (b * H_Q + hq) * HEAD_DIM + d).to(tl.float32) * scale
    seq_len = tl.load(seq_lens_ptr + b)
    num_blks = (seq_len + BLOCK_TOKENS - 1) // BLOCK_TOKENS

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    slots = tl.arange(0, BLOCK_TOKENS)
    for lb in range(0, num_blks):
        phys_blk = tl.load(block_tables_ptr + b * max_blocks_per_req + lb).to(tl.int64)
        tok_ids = lb * BLOCK_TOKENS + slots
        mask_n = tok_ids < seq_len
        base_off = phys_blk * stride_block + layer_idx * stride_layer + hkv * HEAD_DIM
        offs_2d = base_off + slots[:, None].to(tl.int64) * stride_slot + d[None, :]
        k = tl.load(k_pool_ptr + offs_2d, mask=mask_n[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_pool_ptr + offs_2d, mask=mask_n[:, None], other=0.0).to(tl.float32)

        qk = tl.sum(k * q[None, :], axis=1)
        qk = tl.where(mask_n, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.exp(qk - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_ij

    out = (acc / l_i).to(tl.bfloat16)
    tl.store(out_ptr + (b * H_Q + hq) * HEAD_DIM + d, out)


# Layout for contiguous K/V tensors (both Microsoft vAttention megacache and Static 4K):
#   k_buf, v_buf: [B, max_ctx, num_layers, H_kv, D] BF16
@triton.jit
def _write_kv_contig_kernel(
    k_buf_ptr,
    v_buf_ptr,
    k_in_ptr,      # bf16[B, H_kv, D]
    v_in_ptr,      # bf16[B, H_kv, D]
    pos_ptr,       # int32[B]
    layer_idx,
    stride_b: tl.constexpr,
    stride_tok: tl.constexpr,
    stride_layer: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, HEAD_DIM)
    pos = tl.load(pos_ptr + b).to(tl.int64)
    in_off = (b * H_KV + h) * HEAD_DIM + d
    k_val = tl.load(k_in_ptr + in_off)
    v_val = tl.load(v_in_ptr + in_off)
    dst_off = b * stride_b + pos * stride_tok + layer_idx * stride_layer + h * HEAD_DIM + d
    tl.store(k_buf_ptr + dst_off, k_val)
    tl.store(v_buf_ptr + dst_off, v_val)


@triton.jit
def _gqa_decode_contig_kernel(
    q_ptr,         # bf16[B, H_q, D]
    k_buf_ptr,
    v_buf_ptr,
    seq_lens_ptr,  # int32[B]
    out_ptr,       # bf16[B, H_q, D]
    layer_idx,
    scale,
    stride_b: tl.constexpr,
    stride_tok: tl.constexpr,
    stride_layer: tl.constexpr,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    gqa_group = H_Q // H_KV
    hkv = hq // gqa_group

    d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + (b * H_Q + hq) * HEAD_DIM + d).to(tl.float32) * scale
    seq_len = tl.load(seq_lens_ptr + b)
    base_off = b * stride_b + layer_idx * stride_layer + hkv * HEAD_DIM

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, seq_len, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < seq_len
        offs_2d = base_off + offs_n[:, None].to(tl.int64) * stride_tok + d[None, :]
        k = tl.load(k_buf_ptr + offs_2d, mask=mask_n[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_buf_ptr + offs_2d, mask=mask_n[:, None], other=0.0).to(tl.float32)

        qk = tl.sum(k * q[None, :], axis=1)
        qk = tl.where(mask_n, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.exp(qk - m_ij)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_ij

    out = (acc / l_i).to(tl.bfloat16)
    tl.store(out_ptr + (b * H_Q + hq) * HEAD_DIM + d, out)


# Custom attention hook for Qwen2ForCausalLM (Triton GQA on decode, SDPA on prefill)
# Active backend context set during decode so ALL_ATTENTION_FUNCTIONS["triton_kv"]
# dispatches directly to the cache's zero-copy Triton GQA decode kernel when q_len==1,
# and falls back to SDPA during prefill (q_len > 1).

_ACTIVE_TRITON_CACHE = None


def triton_kv_attention_forward(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    # query: [B, H_q, q_len, D]
    if query.shape[2] == 1 and _ACTIVE_TRITON_CACHE is not None and _ACTIVE_TRITON_CACHE.fast_decode:
        out = _ACTIVE_TRITON_CACHE.decode_attention(query, module.layer_idx, scaling)
        # Transformers Qwen2Attention expects [B, q_len, H_q, D]
        return out.unsqueeze(1), None
    return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)


ALL_ATTENTION_FUNCTIONS["triton_kv"] = triton_kv_attention_forward


# KV-cache backends sharing the same Triton GQA decode kernels

class TritonStaticCache(Cache):
    def __init__(self, num_layers: int, batch_size: int, num_kv_heads: int, max_ctx: int, head_dim: int):
        super().__init__(layers=[])
        self._bsz = batch_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_ctx = max_ctx
        self.k_buf = torch.zeros((batch_size, max_ctx, num_layers, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
        self.v_buf = torch.zeros((batch_size, max_ctx, num_layers, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
        self.seq_len = 0
        self.pos_t = torch.zeros((batch_size,), dtype=torch.int32, device="cuda")
        self.seqlens_t = torch.zeros((batch_size,), dtype=torch.int32, device="cuda")
        self.fast_decode = False
        self.ctrl_ms = 0.0
        self.stride_layer = num_kv_heads * head_dim
        self.stride_tok = num_layers * self.stride_layer
        self.stride_b = max_ctx * self.stride_tok

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        n = key_states.shape[2]
        if layer_idx == 0:
            start = self.seq_len
            end = start + n
            self.seq_len = end
            if n == 1:
                self.pos_t.fill_(start)
                self.seqlens_t.fill_(end)
                self.fast_decode = True
            else:
                self.fast_decode = False
        else:
            end = self.seq_len
            start = end - n

        if n == 1:
            k_in = key_states.squeeze(2).contiguous()
            v_in = value_states.squeeze(2).contiguous()
            _write_kv_contig_kernel[(self._bsz, self.num_kv_heads)](
                self.k_buf, self.v_buf, k_in, v_in, self.pos_t, layer_idx,
                self.stride_b, self.stride_tok, self.stride_layer,
                self.num_kv_heads, self.head_dim,
            )
            return key_states, value_states
        else:
            self.k_buf[:, start:end, layer_idx] = key_states.transpose(1, 2)
            self.v_buf[:, start:end, layer_idx] = value_states.transpose(1, 2)
            return (
                self.k_buf[:, :end, layer_idx].transpose(1, 2),
                self.v_buf[:, :end, layer_idx].transpose(1, 2),
            )

    def decode_attention(self, query: torch.Tensor, layer_idx: int, scaling: float) -> torch.Tensor:
        q = query.squeeze(2).contiguous()  # [B, H_q, D]
        B, H_q, D = q.shape
        out = torch.empty_like(q)
        _gqa_decode_contig_kernel[(B, H_q)](
            q, self.k_buf, self.v_buf, self.seqlens_t, out, layer_idx, scaling,
            self.stride_b, self.stride_tok, self.stride_layer,
            H_q, self.num_kv_heads, D, BLOCK_N=16,
        )
        return out

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_len

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.seq_len + query_length, 0

    def peak_kv_mib(self) -> float:
        return (self.k_buf.numel() + self.v_buf.numel()) * 2 / (1024 * 1024)


class TritonPagedAttentionCache(Cache):
    """vLLM-style 16-token software BlockPool + Triton PagedAttention GQA kernel."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_ctx: int,
        head_dim: int,
        total_blocks: int,
        scrub_on_alloc: bool = False,
    ):
        super().__init__(layers=[])
        self._bsz = batch_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_ctx = max_ctx
        self.scrub_on_alloc = scrub_on_alloc
        self.max_blocks_per_req = (max_ctx + BLOCK_TOKENS - 1) // BLOCK_TOKENS

        self.k_pool = torch.empty((total_blocks, num_layers, BLOCK_TOKENS, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
        self.v_pool = torch.empty((total_blocks, num_layers, BLOCK_TOKENS, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda")
        self.free_blocks: list[int] = list(range(total_blocks - 1, -1, -1))  # LIFO stack like vLLM BlockPool
        self.req_blocks: list[list[int]] = [[] for _ in range(batch_size)]
        self.block_tables = torch.zeros((batch_size, self.max_blocks_per_req), dtype=torch.int32, device="cuda")
        self.block_tables_cpu = torch.zeros((batch_size, self.max_blocks_per_req), dtype=torch.int32)
        self.peak_allocated_blocks = 0
        self.cur_allocated_blocks = 0

        self.seq_len = 0
        self.pos_t = torch.zeros((batch_size,), dtype=torch.int32, device="cuda")
        self.seqlens_t = torch.zeros((batch_size,), dtype=torch.int32, device="cuda")
        self.fast_decode = False
        self.ctrl_ms = 0.0

        self.stride_slot = num_kv_heads * head_dim
        self.stride_layer = BLOCK_TOKENS * self.stride_slot
        self.stride_block = num_layers * self.stride_layer

    def ensure_blocks(self, target_seq: int) -> None:
        need = (target_seq + BLOCK_TOKENS - 1) // BLOCK_TOKENS
        if need <= len(self.req_blocks[0]):
            return
        t0 = time.perf_counter()
        new_phys = []
        for b in range(self._bsz):
            while len(self.req_blocks[b]) < need:
                lb = len(self.req_blocks[b])
                pb = self.free_blocks.pop()
                self.req_blocks[b].append(pb)
                self.block_tables_cpu[b, lb] = pb
                self.cur_allocated_blocks += 1
                new_phys.append(pb)
        self.peak_allocated_blocks = max(self.peak_allocated_blocks, self.cur_allocated_blocks)
        self.block_tables[:, :need].copy_(self.block_tables_cpu[:, :need], non_blocking=False)
        if self.scrub_on_alloc and new_phys:
            idx = torch.tensor(new_phys, dtype=torch.long, device="cuda")
            self.k_pool.index_fill_(0, idx, 0)
            self.v_pool.index_fill_(0, idx, 0)
            torch.cuda.synchronize()
        self.ctrl_ms += (time.perf_counter() - t0) * 1000.0

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        n = key_states.shape[2]
        if layer_idx == 0:
            start = self.seq_len
            end = start + n
            self.ensure_blocks(end)
            self.seq_len = end
            if n == 1:
                self.pos_t.fill_(start)
                self.seqlens_t.fill_(end)
                self.fast_decode = True
            else:
                self.fast_decode = False
        else:
            end = self.seq_len
            start = end - n

        if n == 1:
            k_in = key_states.squeeze(2).contiguous()
            v_in = value_states.squeeze(2).contiguous()
            _write_kv_paged_kernel[(self._bsz, self.num_kv_heads)](
                self.k_pool, self.v_pool, self.block_tables, k_in, v_in, self.pos_t, layer_idx,
                self.max_blocks_per_req, self.stride_block, self.stride_layer, self.stride_slot,
                BLOCK_TOKENS, self.num_kv_heads, self.head_dim,
            )
            return key_states, value_states
        else:
            # Prefill scatter into 16-token blocks
            kt = key_states.transpose(1, 2)  # [B, n, H_kv, D]
            vt = value_states.transpose(1, 2)
            for b in range(self._bsz):
                for t in range(n):
                    pos = start + t
                    pb = self.req_blocks[b][pos // BLOCK_TOKENS]
                    sl = pos % BLOCK_TOKENS
                    self.k_pool[pb, layer_idx, sl] = kt[b, t]
                    self.v_pool[pb, layer_idx, sl] = vt[b, t]
            return key_states, value_states

    def decode_attention(self, query: torch.Tensor, layer_idx: int, scaling: float) -> torch.Tensor:
        q = query.squeeze(2).contiguous()
        B, H_q, D = q.shape
        out = torch.empty_like(q)
        _gqa_decode_paged_kernel[(B, H_q)](
            q, self.k_pool, self.v_pool, self.block_tables, self.seqlens_t, out, layer_idx, scaling,
            self.max_blocks_per_req, self.stride_block, self.stride_layer, self.stride_slot,
            BLOCK_TOKENS, H_q, self.num_kv_heads, D,
        )
        return out

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_len

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.seq_len + query_length, 0

    def peak_kv_mib(self) -> float:
        bytes_per_block = 2 * self.num_layers * BLOCK_TOKENS * self.num_kv_heads * self.head_dim * 2
        return (self.peak_allocated_blocks * bytes_per_block) / (1024 * 1024)


class TritonVAttentionCache(Cache):
    """Microsoft vAttention (megacache=True, 2 MiB) + identical Triton GQA decode."""

    def __init__(self, vatt_mod, k_tensor, v_tensor, req_ids, max_batch, num_layers, num_kv_heads, max_ctx, head_dim):
        super().__init__(layers=[])
        self.vatt = vatt_mod
        self.k_buf = k_tensor
        self.v_buf = v_tensor
        self.req_ids = req_ids
        self._bsz = len(req_ids)
        self.max_batch = max_batch
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.seq_len = 0
        self.mapped_seq = 0
        self.pos_t = torch.zeros((self._bsz,), dtype=torch.int32, device="cuda")
        self.seqlens_t = torch.zeros((self._bsz,), dtype=torch.int32, device="cuda")
        self.fast_decode = False
        self.ctrl_ms = 0.0
        self.stride_layer = num_kv_heads * head_dim
        self.stride_tok = num_layers * self.stride_layer
        self.stride_b = max_ctx * self.stride_tok

    def ensure_mapped(self, target_seq: int) -> None:
        if target_seq > self.mapped_seq:
            t0 = time.perf_counter()
            seq_lens = [0] * self.max_batch
            for r in self.req_ids:
                seq_lens[r] = target_seq
            self.vatt.step(seq_lens, False)
            self.mapped_seq = target_seq
            self.ctrl_ms += (time.perf_counter() - t0) * 1000.0

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        n = key_states.shape[2]
        if layer_idx == 0:
            start = self.seq_len
            end = start + n
            self.ensure_mapped(end)
            self.seq_len = end
            if n == 1:
                self.pos_t.fill_(start)
                self.seqlens_t.fill_(end)
                self.fast_decode = True
            else:
                self.fast_decode = False
        else:
            end = self.seq_len
            start = end - n

        if n == 1:
            k_in = key_states.squeeze(2).contiguous()
            v_in = value_states.squeeze(2).contiguous()
            _write_kv_contig_kernel[(self._bsz, self.num_kv_heads)](
                self.k_buf, self.v_buf, k_in, v_in, self.pos_t, layer_idx,
                self.stride_b, self.stride_tok, self.stride_layer,
                self.num_kv_heads, self.head_dim,
            )
            return key_states, value_states
        else:
            self.k_buf[: self._bsz, start:end, layer_idx] = key_states.transpose(1, 2)
            self.v_buf[: self._bsz, start:end, layer_idx] = value_states.transpose(1, 2)
            return (
                self.k_buf[: self._bsz, :end, layer_idx].transpose(1, 2),
                self.v_buf[: self._bsz, :end, layer_idx].transpose(1, 2),
            )

    def decode_attention(self, query: torch.Tensor, layer_idx: int, scaling: float) -> torch.Tensor:
        q = query.squeeze(2).contiguous()
        B, H_q, D = q.shape
        out = torch.empty_like(q)
        _gqa_decode_contig_kernel[(B, H_q)](
            q, self.k_buf, self.v_buf, self.seqlens_t, out, layer_idx, scaling,
            self.stride_b, self.stride_tok, self.stride_layer,
            H_q, self.num_kv_heads, D, BLOCK_N=16,
        )
        return out

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_len

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.seq_len + query_length, 0


class TritonVerifiedRustCache(Cache):
    """Our Rust+Flux CacheManager<VmmContext> + zero-copy Triton pointer-table GQA kernel."""

    def __init__(self, mgr: RustKvManager, batch_size: int, num_layers: int, num_kv_heads: int, max_ctx: int, head_dim: int):
        super().__init__(layers=[])
        self.mgr = mgr
        self._bsz = batch_size
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_ctx = max_ctx
        self.bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * 2  # 12,288 B
        cap_raw = max_ctx * self.bytes_per_token
        self.cap_bytes = ((cap_raw + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES

        self.handles: list[int] = []
        self.bufs: list[torch.Tensor] = []
        raw_ptrs: list[int] = []
        for _ in range(batch_size):
            h = mgr.create_request(self.cap_bytes)
            ptr = mgr.view_ptr(h)
            t = vmm_tensor_ext.from_ptr_bf16(ptr, [max_ctx, 2, num_layers, num_kv_heads, head_dim], 0)
            assert t.data_ptr() == ptr
            self.handles.append(h)
            self.bufs.append(t)
            raw_ptrs.append(ptr)

        self.base_ptrs_t = torch.tensor(raw_ptrs, dtype=torch.int64, device="cuda")
        self.pos_t = torch.zeros((batch_size,), dtype=torch.int32, device="cuda")
        self.seqlens_t = torch.zeros((batch_size,), dtype=torch.int32, device="cuda")
        self.seq_len = 0
        self.prepared_bytes = 0
        self.fast_decode = False
        self.ctrl_ms = 0.0

        self.stride_layer = num_kv_heads * head_dim
        self.stride_kv = num_layers * self.stride_layer
        self.stride_tok = 2 * self.stride_kv

    def ensure_prepared(self, target_seq: int) -> None:
        need = target_seq * self.bytes_per_token
        aligned = ((need + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
        if aligned > self.prepared_bytes:
            t0 = time.perf_counter()
            for h in self.handles:
                self.mgr.prepare(h, aligned)
            self.prepared_bytes = aligned
            self.ctrl_ms += (time.perf_counter() - t0) * 1000.0

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        n = key_states.shape[2]
        if layer_idx == 0:
            start = self.seq_len
            end = start + n
            self.ensure_prepared(end)
            self.seq_len = end
            if n == 1:
                self.pos_t.fill_(start)
                self.seqlens_t.fill_(end)
                self.fast_decode = True
            else:
                self.fast_decode = False
        else:
            end = self.seq_len
            start = end - n

        if n == 1:
            k_in = key_states.squeeze(2).contiguous()
            v_in = value_states.squeeze(2).contiguous()
            _write_kv_ptr_table_kernel[(self._bsz, self.num_kv_heads)](
                self.base_ptrs_t, k_in, v_in, self.pos_t, layer_idx,
                self.stride_tok, self.stride_kv, self.stride_layer,
                self.num_kv_heads, self.head_dim,
            )
            return key_states, value_states
        else:
            kt = key_states.transpose(1, 2)
            vt = value_states.transpose(1, 2)
            for i in range(self._bsz):
                self.bufs[i][start:end, 0, layer_idx] = kt[i]
                self.bufs[i][start:end, 1, layer_idx] = vt[i]
            return key_states, value_states

    def decode_attention(self, query: torch.Tensor, layer_idx: int, scaling: float) -> torch.Tensor:
        q = query.squeeze(2).contiguous()
        B, H_q, D = q.shape
        out = torch.empty_like(q)
        _gqa_decode_ptr_table_kernel[(B, H_q)](
            q, self.base_ptrs_t, self.seqlens_t, out, layer_idx, scaling,
            self.stride_tok, self.stride_kv, self.stride_layer,
            H_q, self.num_kv_heads, D, BLOCK_N=16,
        )
        return out

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_len

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.seq_len + query_length, 0

    def release_all(self) -> None:
        torch.cuda.synchronize()
        for h in self.handles:
            self.mgr.release_request(h)
        self.handles.clear()
        self.bufs.clear()


# Benchmark runners

def run_decode(model, input_ids: torch.Tensor, cache: Cache, gen_steps: int):
    global _ACTIVE_TRITON_CACHE
    _ACTIVE_TRITON_CACHE = cache
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated = [next_tok]
        torch.cuda.synchronize()
        step_ms = []
        for _ in range(gen_steps - 1):
            ts0 = time.perf_counter()
            out = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()
            ts1 = time.perf_counter()
            step_ms.append((ts1 - ts0) * 1000.0)
            generated.append(next_tok)
    total_s = time.perf_counter() - t_start
    _ACTIVE_TRITON_CACHE = None
    return torch.cat(generated, dim=1).cpu(), step_ms, total_s


PROMPTS_16 = [
    "Explain how GPU virtual memory page tables work in modern systems.",
    "Write a concise summary of Rust ownership, borrowing, and lifetimes.",
    "Describe why multi-tenant LLM serving requires strict KV-cache isolation.",
    "Explain liquid refinement types and why linear arithmetic keeps SMT fast.",
    "Compare PagedAttention software blocks against hardware virtual memory.",
    "What causes GPU TLB shootdowns when unmapping virtual memory pages?",
    "Explain how asynchronous CUDA memset operations interact with stream sync.",
    "Summarize the trade-offs between hardware MIG slices and language isolation.",
    "How does continuous batching improve GPU utilization in LLM serving?",
    "Why do out-of-bounds GPU kernel writes break software-only isolation?",
    "Explain affine types and move semantics in systems programming.",
    "What is the difference between virtual address reservation and physical mapping?",
    "How do grouped-query attention heads reduce KV-cache memory bandwidth?",
    "Explain why integer overflow checks matter in memory allocator proofs.",
    "Describe how a quarantine queue handles failed hardware teardown calls.",
    "Why does 2 MiB page granularity cause internal fragmentation on short prompts?",
]


def run_exp1_batch(batch_size: int, gen_steps: int = 500) -> dict[str, Any]:
    """Run one fresh-process batch size (B=1, 8, or 16) across all 5 configs."""
    import vattention

    torch.backends.cuda.matmul.allow_tf32 = True
    lib = load_rust_bridge()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="triton_kv").to("cuda").eval()
    cfg = model.config
    num_layers, num_kv_heads = cfg.num_hidden_layers, cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    max_ctx = 4096

    enc = tokenizer(PROMPTS_16[:batch_size], return_tensors="pt", padding=True).to("cuda")
    input_ids = enc["input_ids"]
    prompt_len = int(input_ids.shape[1])
    total_seq = prompt_len + gen_steps

    # Ground-truth reference tokens using standard HF DynamicCache + SDPA
    model.config._attn_implementation = "sdpa"
    ref_cache = DynamicCache()
    ref_tokens, _, _ = run_decode(model, input_ids, ref_cache, gen_steps)
    del ref_cache
    torch.cuda.empty_cache()

    # Switch to unified Triton GQA decode attention for ALL 5 apples-to-apples backends
    model.config._attn_implementation = "triton_kv"
    out = {"batch_size": batch_size, "prompt_len": prompt_len, "gen_steps": gen_steps, "total_seq": total_seq, "backends": {}}

    # Warmup Triton JIT compilation once for each kernel family
    def summarize(name, toks, ms, tot_s, kv_mib, ctrl_ms):
        exact_tokens = int((toks == ref_tokens).sum().item())
        total_toks = int(toks.numel())
        exact_pct = round(100.0 * exact_tokens / total_toks, 2)
        d = {
            "total_s": round(tot_s, 3),
            "tok_per_s": round((batch_size * gen_steps) / tot_s, 1),
            "step_p50_ms": round(pct(ms, 50), 3),
            "step_p99_ms": round(pct(ms, 99), 3),
            "step_max_ms": round(max(ms), 3),
            "peak_kv_mib": round(kv_mib, 2),
            "ctrl_ms": round(ctrl_ms, 3),
            "exact_pct": exact_pct,
        }
        out["backends"][name] = d
        print(f"  [B={batch_size:2d}] {name:22s}: {d['tok_per_s']:6.1f} tok/s | p50={d['step_p50_ms']:.3f}ms p99={d['step_p99_ms']:.3f}ms | KV={d['peak_kv_mib']:6.2f}MiB | ctrl={d['ctrl_ms']:6.3f}ms | exact={exact_pct}%")

    # 1. Static 4K (warmup + timed)
    sc = TritonStaticCache(num_layers, batch_size, num_kv_heads, max_ctx, head_dim)
    run_decode(model, input_ids, sc, 10)
    del sc; torch.cuda.empty_cache()
    sc = TritonStaticCache(num_layers, batch_size, num_kv_heads, max_ctx, head_dim)
    toks, ms, tot = run_decode(model, input_ids, sc, gen_steps)
    summarize("static_4k", toks, ms, tot, sc.peak_kv_mib(), sc.ctrl_ms)
    del sc; torch.cuda.empty_cache()

    # 2. PagedAttention 16-tok (unscrubbed, warmup + timed)
    need_blks = batch_size * ((total_seq + BLOCK_TOKENS - 1) // BLOCK_TOKENS) + 16
    pc = TritonPagedAttentionCache(num_layers, batch_size, num_kv_heads, max_ctx, head_dim, need_blks, scrub_on_alloc=False)
    run_decode(model, input_ids, pc, 10)
    del pc; torch.cuda.empty_cache()
    pc = TritonPagedAttentionCache(num_layers, batch_size, num_kv_heads, max_ctx, head_dim, need_blks, scrub_on_alloc=False)
    toks, ms, tot = run_decode(model, input_ids, pc, gen_steps)
    summarize("paged16_unscrubbed", toks, ms, tot, pc.peak_kv_mib(), pc.ctrl_ms)
    del pc; torch.cuda.empty_cache()

    # 3. PagedAttention 16-tok (scrubbed on alloc)
    pc_s = TritonPagedAttentionCache(num_layers, batch_size, num_kv_heads, max_ctx, head_dim, need_blks, scrub_on_alloc=True)
    toks, ms, tot = run_decode(model, input_ids, pc_s, gen_steps)
    summarize("paged16_scrubbed", toks, ms, tot, pc_s.peak_kv_mib(), pc_s.ctrl_ms)
    del pc_s; torch.cuda.empty_cache()

    # 4. Microsoft vAttention (2 MiB, megacache=True, fresh process)
    vattention.set_verbose(False)
    tensors = vattention.init_kvcache(num_layers, num_kv_heads, head_dim, batch_size, max_ctx, 0, torch.bfloat16, PAGE_BYTES, True)
    need_vatt_blks = math.ceil(total_seq / 341)
    min_unit = 2 * num_layers * PAGE_BYTES
    pool_raw = batch_size * need_vatt_blks * 2 * PAGE_BYTES
    pool_bytes = ((pool_raw + min_unit - 1) // min_unit) * min_unit
    vattention.reserve_physical_pages(pool_bytes)
    req_ids = [vattention.alloc_new_batch_idx(1) for _ in range(batch_size)]
    vc = TritonVAttentionCache(vattention, tensors[0], tensors[1], req_ids, batch_size, num_layers, num_kv_heads, max_ctx, head_dim)
    toks, ms, tot = run_decode(model, input_ids, vc, gen_steps)
    va_kv_mib = (batch_size * need_vatt_blks * 2 * PAGE_BYTES) / (1024 * 1024)
    summarize("ms_vattention", toks, ms, tot, va_kv_mib, vc.ctrl_ms)
    for r in req_ids:
        vattention.free_batch_idx(r)
    vattention.step([0] * batch_size, True)
    vattention.cleanup()
    del vc, tensors; torch.cuda.empty_cache()

    # 5. verified-kv-cache (Rust+Flux, 2 MiB, zero-copy Triton pointer-table GQA, warm pool)
    mgr = RustKvManager(lib, 0)
    need_pages = math.ceil((total_seq * 12288) / PAGE_BYTES)
    wh = mgr.create_request(batch_size * need_pages * PAGE_BYTES)
    mgr.prepare(wh, batch_size * need_pages * PAGE_BYTES)
    mgr.release_request(wh)
    # Warmup Triton ptr-table JIT once
    rc_w = TritonVerifiedRustCache(mgr, batch_size, num_layers, num_kv_heads, max_ctx, head_dim)
    run_decode(model, input_ids, rc_w, 10)
    rc_w.release_all()
    del rc_w
    # Timed run
    rc = TritonVerifiedRustCache(mgr, batch_size, num_layers, num_kv_heads, max_ctx, head_dim)
    toks, ms, tot = run_decode(model, input_ids, rc, gen_steps)
    rs_kv_mib = mgr.prepared_bytes() / (1024 * 1024)
    summarize("verified_kv_cache", toks, ms, tot, rs_kv_mib, rc.ctrl_ms)
    rc.release_all()
    mgr.close()
    return out


def run_exp2_frag_and_paged_leak() -> dict[str, Any]:
    """Memory fragmentation sweep (seq=32..2048, B=8) + live PagedAttention recycled-block leak proof."""
    print("\n=== EXP 2: MEMORY FRAGMENTATION CURVE (B=8) & PAGEDATTENTION RECYCLED-BLOCK LEAK ===")
    num_layers, num_kv_heads, head_dim = 24, 2, 64
    bpt = 2 * num_layers * num_kv_heads * head_dim * 2  # 12,288 B/tok
    block_bytes = BLOCK_TOKENS * bpt  # 196,608 B = 192 KiB

    # 2A: Exact physical KV VRAM across sequence lengths at B=8
    frag_rows = []
    B = 8
    for seq in [32, 64, 128, 256, 512, 1024, 2048]:
        ideal_mib = (B * seq * bpt) / (1024 * 1024)
        paged16_mib = (B * math.ceil(seq / BLOCK_TOKENS) * block_bytes) / (1024 * 1024)
        rust_vmm_mib = (B * math.ceil((seq * bpt) / PAGE_BYTES) * PAGE_BYTES) / (1024 * 1024)
        vatt_mib = (B * math.ceil(seq / 341) * 2 * PAGE_BYTES) / (1024 * 1024)
        static4k_mib = (B * 4096 * bpt) / (1024 * 1024)
        row = {
            "seq_len": seq,
            "ideal_mib": round(ideal_mib, 2),
            "paged16_mib": round(paged16_mib, 2),
            "verified_vmm_mib": round(rust_vmm_mib, 2),
            "ms_vattention_mib": round(vatt_mib, 2),
            "static_4k_mib": round(static4k_mib, 2),
            "vmm_vs_paged_ratio": round(rust_vmm_mib / paged16_mib, 2),
        }
        frag_rows.append(row)
        print(f"  seq={seq:4d} | ideal={row['ideal_mib']:6.2f}M | paged16={row['paged16_mib']:6.2f}M | verified_vmm={row['verified_vmm_mib']:6.2f}M ({row['vmm_vs_paged_ratio']:.2f}x) | vatt={row['ms_vattention_mib']:6.2f}M | static4k={row['static_4k_mib']:6.1f}M")

    # 2B: Live PagedAttention recycled-block leak proof with real Qwen2.5-0.5B KV tensors
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, attn_implementation="triton_kv").to("cuda").eval()
    prompt_a = "Confidential tenant A financial secret: account routing 994812041, projected Q4 revenue is $48.2M. " * 4
    inputs_a = tokenizer(prompt_a, return_tensors="pt").to("cuda")
    prompt_len = int(inputs_a["input_ids"].shape[1])

    pc = TritonPagedAttentionCache(num_layers, 1, num_kv_heads, 1024, head_dim, total_blocks=16, scrub_on_alloc=False)
    global _ACTIVE_TRITON_CACHE
    _ACTIVE_TRITON_CACHE = pc
    with torch.no_grad():
        _ = model(**inputs_a, past_key_values=pc, use_cache=True)
    torch.cuda.synchronize()
    used_blks = list(pc.req_blocks[0])
    # Snapshot Tenant A's real Qwen KV bytes in those exact blocks
    a_k = pc.k_pool[used_blks].contiguous().view(torch.uint8).cpu().clone()
    a_v = pc.v_pool[used_blks].contiguous().view(torch.uint8).cpu().clone()
    a_total = int(a_k.numel() + a_v.numel())

    # Free Tenant A's blocks back to LIFO BlockPool (standard vLLM behavior: no zeroing)
    for pb in reversed(used_blks):
        pc.free_blocks.append(pb)
    pc.req_blocks[0].clear()
    pc.cur_allocated_blocks = 0

    # Allocate Tenant B from pool (reuses the exact same physical blocks) and inspect BEFORE writing
    pc.ensure_blocks(prompt_len)
    b_blks = list(pc.req_blocks[0])
    assert b_blks == used_blks
    b_k = pc.k_pool[b_blks].contiguous().view(torch.uint8).cpu()
    b_v = pc.v_pool[b_blks].contiguous().view(torch.uint8).cpu()
    exact_match = int((b_k == a_k).sum().item() + (b_v == a_v).sum().item())
    # Count non-zero bytes in the prompt_len tokens
    tok_bytes = prompt_len * bpt
    print(f"  [PagedAttention unscrubbed] Tenant B pre-write exact match with Tenant A's real Qwen KV blocks: {exact_match}/{a_total} B ({100.0*exact_match/a_total:.2f}% exact match across {len(used_blks)} blocks = {a_total/1024:.0f} KiB)")

    return {
        "fragmentation_b8": frag_rows,
        "paged16_leak_blocks": len(used_blks),
        "paged16_leak_exact_bytes": exact_match,
        "paged16_leak_total_bytes": a_total,
        "paged16_leak_pct": round(100.0 * exact_match / a_total, 2),
    }


def run_exp3_churn() -> dict[str, Any]:
    """
    48-request mixed-length (64..960 tok) continuous-batching churn trace at B=8.
    Runs real Triton KV writes + GQA decode across 24 layers while completing requests,
    recycling pages/blocks, and checking every recycled unit for cross-tenant leakage.
    """
    import vattention

    print("\n=== Churn trace: 48 mixed-length requests (B=8, Triton GQA) ===")
    rng = random.Random(291)
    # 48 mixed-length requests: 16 short (64-144), 16 medium (200-360), 16 long (520-960)
    lengths = (
        [rng.randint(64, 144) for _ in range(16)]
        + [rng.randint(200, 360) for _ in range(16)]
        + [rng.randint(520, 960) for _ in range(16)]
    )
    rng.shuffle(lengths)

    B = 8
    num_layers, H_q, H_kv, D = 24, 14, 2, 64
    max_ctx = 2048
    scale = 1.0 / math.sqrt(D)
    bpt = 2 * num_layers * H_kv * D * 2  # 12,288 B

    # Pre-allocate deterministic Q/K/V step inputs on GPU (non-zero BF16)
    q_step = torch.randn((B, H_q, D), dtype=torch.bfloat16, device="cuda")
    k_step = torch.randn((B, H_kv, D), dtype=torch.bfloat16, device="cuda") + 0.5
    v_step = torch.randn((B, H_kv, D), dtype=torch.bfloat16, device="cuda") - 0.5
    out_buf = torch.empty_like(q_step)
    pos_t = torch.zeros((B,), dtype=torch.int32, device="cuda")
    seqlens_t = torch.zeros((B,), dtype=torch.int32, device="cuda")

    stride_layer_c = H_kv * D
    stride_tok_c = num_layers * stride_layer_c
    stride_b_c = max_ctx * stride_tok_c
    stride_kv_r = num_layers * stride_layer_c
    stride_tok_r = 2 * stride_kv_r
    stride_slot_p = H_kv * D
    stride_layer_p = BLOCK_TOKENS * stride_slot_p
    stride_block_p = num_layers * stride_layer_p
    max_blks_per_req = (max_ctx + BLOCK_TOKENS - 1) // BLOCK_TOKENS

    # Warm up Triton JIT with non-0/non-1 args (Triton specializes 0 and 1 separately) before timing.
    _wu_k = torch.zeros((B, max_ctx, num_layers, H_kv, D), dtype=torch.bfloat16, device="cuda")
    _wu_v = torch.zeros_like(_wu_k)
    _wu_pos = torch.full((B,), 32, dtype=torch.int32, device="cuda")
    _wu_seq = torch.full((B,), 33, dtype=torch.int32, device="cuda")
    _wu_bt = torch.zeros((B, max_blks_per_req), dtype=torch.int32, device="cuda")
    _wu_kp = torch.zeros((4, num_layers, BLOCK_TOKENS, H_kv, D), dtype=torch.bfloat16, device="cuda")
    _wu_vp = torch.zeros_like(_wu_kp)
    _wu_ptrs = torch.full((B,), _wu_k.data_ptr(), dtype=torch.int64, device="cuda")
    for _wl in (0, 1, 3):
        _write_kv_paged_kernel[(B, H_kv)](
            _wu_kp, _wu_vp, _wu_bt, k_step, v_step, _wu_pos, _wl,
            max_blks_per_req, stride_block_p, stride_layer_p, stride_slot_p, BLOCK_TOKENS, H_kv, D,
        )
        _gqa_decode_paged_kernel[(B, H_q)](
            q_step, _wu_kp, _wu_vp, _wu_bt, _wu_seq, out_buf, _wl, scale,
            max_blks_per_req, stride_block_p, stride_layer_p, stride_slot_p, BLOCK_TOKENS, H_q, H_kv, D,
        )
        _write_kv_contig_kernel[(B, H_kv)](
            _wu_k, _wu_v, k_step, v_step, _wu_pos, _wl,
            stride_b_c, stride_tok_c, stride_layer_c, H_kv, D,
        )
        _gqa_decode_contig_kernel[(B, H_q)](
            q_step, _wu_k, _wu_v, _wu_seq, out_buf, _wl, scale,
            stride_b_c, stride_tok_c, stride_layer_c, H_q, H_kv, D, BLOCK_N=16,
        )
        _write_kv_ptr_table_kernel[(B, H_kv)](
            _wu_ptrs, k_step, v_step, _wu_pos, _wl,
            stride_tok_r, stride_kv_r, stride_layer_c, H_kv, D,
        )
        _gqa_decode_ptr_table_kernel[(B, H_q)](
            q_step, _wu_ptrs, _wu_seq, out_buf, _wl, scale,
            stride_tok_r, stride_kv_r, stride_layer_c, H_q, H_kv, D, BLOCK_N=16,
        )
    torch.cuda.synchronize()
    del _wu_k, _wu_v, _wu_pos, _wu_seq, _wu_bt, _wu_kp, _wu_vp, _wu_ptrs
    torch.cuda.empty_cache()

    results = {}

    # --- 3A & 3B: PagedAttention 16-tok (unscrubbed and scrubbed) ---
    for mode, scrub in [("paged16_unscrubbed", False), ("paged16_scrubbed", True)]:
        total_blks = 640
        k_pool = torch.zeros((total_blks, num_layers, BLOCK_TOKENS, H_kv, D), dtype=torch.bfloat16, device="cuda")
        v_pool = torch.zeros((total_blks, num_layers, BLOCK_TOKENS, H_kv, D), dtype=torch.bfloat16, device="cuda")
        free_blks = list(range(total_blks - 1, -1, -1))
        ever_used = set()
        bt_cpu = torch.zeros((B, max_blks_per_req), dtype=torch.int32)
        bt_gpu = torch.zeros((B, max_blks_per_req), dtype=torch.int32, device="cuda")

        queue = list(lengths)
        active = [{"target": queue.pop(0), "cur": 0, "blks": []} for _ in range(B)]
        step_us = []
        recycled_blks = 0
        leaked_recycled_blks = 0
        peak_blks = 0
        cur_blks = 0
        total_steps = 0

        torch.cuda.synchronize()
        t_all0 = time.perf_counter()
        while any(a is not None for a in active):
            ts0 = time.perf_counter()
            new_alloc_for_scrub = []
            # Grow blocks & build pos/seqlen tensors
            pos_list = []
            seq_list = []
            for i in range(B):
                if active[i] is None:
                    pos_list.append(0)
                    seq_list.append(1)
                    continue
                pos = active[i]["cur"]
                need_b = (pos + 1 + BLOCK_TOKENS - 1) // BLOCK_TOKENS
                while len(active[i]["blks"]) < need_b:
                    pb = free_blks.pop()
                    lb = len(active[i]["blks"])
                    active[i]["blks"].append(pb)
                    bt_cpu[i, lb] = pb
                    cur_blks += 1
                    if pb in ever_used:
                        recycled_blks += 1
                        if scrub:
                            new_alloc_for_scrub.append(pb)
                        else:
                            # Spot-check recycled block has stale non-zero bytes
                            if int((k_pool[pb, 0, 0] != 0).sum().item()) > 0:
                                leaked_recycled_blks += 1
                    else:
                        ever_used.add(pb)
                pos_list.append(pos)
                seq_list.append(pos + 1)
                active[i]["cur"] += 1
            peak_blks = max(peak_blks, cur_blks)
            if new_alloc_for_scrub:
                idx = torch.tensor(new_alloc_for_scrub, dtype=torch.long, device="cuda")
                k_pool.index_fill_(0, idx, 0)
                v_pool.index_fill_(0, idx, 0)
            bt_gpu.copy_(bt_cpu, non_blocking=False)
            pos_t.copy_(torch.tensor(pos_list, dtype=torch.int32))
            seqlens_t.copy_(torch.tensor(seq_list, dtype=torch.int32))

            # Run 24-layer KV write + PagedAttention GQA decode
            for lyr in range(num_layers):
                _write_kv_paged_kernel[(B, H_kv)](
                    k_pool, v_pool, bt_gpu, k_step, v_step, pos_t, lyr, max_blks_per_req,
                    stride_block_p, stride_layer_p, stride_slot_p, BLOCK_TOKENS, H_kv, D,
                )
                _gqa_decode_paged_kernel[(B, H_q)](
                    q_step, k_pool, v_pool, bt_gpu, seqlens_t, out_buf, lyr, scale, max_blks_per_req,
                    stride_block_p, stride_layer_p, stride_slot_p, BLOCK_TOKENS, H_q, H_kv, D,
                )
            torch.cuda.synchronize()

            # Complete finished requests & immediately recycle their blocks
            for i in range(B):
                if active[i] is not None and active[i]["cur"] >= active[i]["target"]:
                    for pb in reversed(active[i]["blks"]):
                        free_blks.append(pb)
                        cur_blks -= 1
                    active[i] = {"target": queue.pop(0), "cur": 0, "blks": []} if queue else None
            ts1 = time.perf_counter()
            step_us.append((ts1 - ts0) * 1e6)
            total_steps += 1

        tot_s = time.perf_counter() - t_all0
        blk_mib = (2 * num_layers * BLOCK_TOKENS * H_kv * D * 2) / (1024 * 1024)
        results[mode] = {
            "total_steps": total_steps,
            "total_s": round(tot_s, 3),
            "step_p50_us": round(pct(step_us, 50), 1),
            "step_p99_us": round(pct(step_us, 99), 1),
            "step_max_us": round(max(step_us), 1),
            "peak_kv_mib": round(peak_blks * blk_mib, 2),
            "recycled_units": recycled_blks,
            "recycled_mib": round(recycled_blks * blk_mib, 1),
            "leaked_recycled_units": leaked_recycled_blks,
        }
        print(f"  {mode:20s}: {results[mode]}")
        del k_pool, v_pool
        torch.cuda.empty_cache()

    # --- 3C: Microsoft vAttention (2 MiB, megacache=True, unscrubbed) ---
    vattention.set_verbose(False)
    tensors = vattention.init_kvcache(num_layers, H_kv, D, B, max_ctx, 0, torch.bfloat16, PAGE_BYTES, True)
    k_va, v_va = tensors[0], tensors[1]
    vattention.reserve_physical_pages(2 * num_layers * PAGE_BYTES * 2)  # 192 MiB = 48 KV blocks
    queue = list(lengths)
    active = []
    for _ in range(B):
        r = vattention.alloc_new_batch_idx(1)
        active.append({"req": r, "target": queue.pop(0), "cur": 0, "mapped_blks": 0})
    step_us = []
    recycled_kv_blks = 0
    leaked_kv_blks = 0
    ever_freed = 0
    peak_kv_blks = 0
    total_steps = 0

    torch.cuda.synchronize()
    t_all0 = time.perf_counter()
    while any(a is not None for a in active):
        ts0 = time.perf_counter()
        seq_va = [0] * B
        pos_list = [0] * B
        seq_list = [1] * B
        grew_slots = []
        active_indices = []
        for i in range(B):
            if active[i] is None:
                continue
            r = active[i]["req"]
            pos = active[i]["cur"]
            seq_va[r] = pos + 1
            need_blks = math.ceil((pos + 1) / 341)
            if need_blks > active[i]["mapped_blks"]:
                grew_slots.append((r, active[i]["mapped_blks"], need_blks))
                active[i]["mapped_blks"] = need_blks
            pos_list[r] = pos
            seq_list[r] = pos + 1
            active_indices.append(r)
            active[i]["cur"] += 1
        if grew_slots:
            vattention.step(seq_va, False)
            if ever_freed > 0:
                for (r, old_b, new_b) in grew_slots:
                    for bi in range(old_b, new_b):
                        recycled_kv_blks += 1
                        tok0 = bi * 341
                        if int((k_va[r, tok0, 0] != 0).sum().item()) > 0:
                            leaked_kv_blks += 1
        cur_blks = sum(a["mapped_blks"] for a in active if a is not None)
        peak_kv_blks = max(peak_kv_blks, cur_blks)
        pos_t.copy_(torch.tensor(pos_list, dtype=torch.int32))
        seqlens_t.copy_(torch.tensor(seq_list, dtype=torch.int32))

        # Only run kernels when all B slots are mapped; at tail (few slots left), only touch active slots
        if len(active_indices) == B:
            for lyr in range(num_layers):
                _write_kv_contig_kernel[(B, H_kv)](
                    k_va, v_va, k_step, v_step, pos_t, lyr,
                    stride_b_c, stride_tok_c, stride_layer_c, H_kv, D,
                )
                _gqa_decode_contig_kernel[(B, H_q)](
                    q_step, k_va, v_va, seqlens_t, out_buf, lyr, scale,
                    stride_b_c, stride_tok_c, stride_layer_c, H_q, H_kv, D, BLOCK_N=16,
                )
        else:
            for r in active_indices:
                k_va[r, pos_list[r]] = k_step[r]
                v_va[r, pos_list[r]] = v_step[r]
        torch.cuda.synchronize()

        any_freed = False
        for i in range(B):
            if active[i] is not None and active[i]["cur"] >= active[i]["target"]:
                vattention.free_batch_idx(active[i]["req"])
                ever_freed += active[i]["mapped_blks"]
                any_freed = True
                active[i] = None
        if any_freed:
            seq_reclaim = [0] * B
            for a in active:
                if a is not None:
                    seq_reclaim[a["req"]] = a["cur"]
            vattention.step(seq_reclaim, True)
            for i in range(B):
                if active[i] is None and queue:
                    r = vattention.alloc_new_batch_idx(1)
                    active[i] = {"req": r, "target": queue.pop(0), "cur": 0, "mapped_blks": 0}
        ts1 = time.perf_counter()
        step_us.append((ts1 - ts0) * 1e6)
        total_steps += 1

    tot_s = time.perf_counter() - t_all0
    vattention.cleanup()
    del k_va, v_va, tensors
    torch.cuda.empty_cache()
    results["ms_vattention"] = {
        "total_steps": total_steps,
        "total_s": round(tot_s, 3),
        "step_p50_us": round(pct(step_us, 50), 1),
        "step_p99_us": round(pct(step_us, 99), 1),
        "step_max_us": round(max(step_us), 1),
        "peak_kv_mib": round(peak_kv_blks * 4.0, 2),
        "recycled_units": recycled_kv_blks,
        "recycled_mib": round(recycled_kv_blks * 4.0, 1),
        "leaked_recycled_units": leaked_kv_blks,
    }
    print(f"  {'ms_vattention':20s}: {results['ms_vattention']}")

    # --- 3D: verified-kv-cache (Rust+Flux, 2 MiB, zero-copy ptr-table GQA, full scrub+sync) ---
    lib = load_rust_bridge()
    mgr = RustKvManager(lib, 0)
    cap_bytes = ((max_ctx * bpt + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
    queue = list(lengths)
    active = []
    raw_ptrs = [0] * B
    for i in range(B):
        h = mgr.create_request(cap_bytes)
        p = mgr.view_ptr(h)
        raw_ptrs[i] = p
        active.append({"h": h, "ptr": p, "target": queue.pop(0), "cur": 0, "prep_bytes": 0})
    # Dummy 1-page reservation for inactive slots at the tail of the trace
    dummy_h = mgr.create_request(PAGE_BYTES)
    mgr.prepare(dummy_h, PAGE_BYTES)
    dummy_ptr = mgr.view_ptr(dummy_h)
    base_ptrs_t = torch.tensor(raw_ptrs, dtype=torch.int64, device="cuda")

    step_us = []
    recycled_pages = 0
    leaked_recycled_pages = 0
    peak_mib = 0.0
    total_steps = 0

    torch.cuda.synchronize()
    t_all0 = time.perf_counter()
    while any(a is not None for a in active):
        ts0 = time.perf_counter()
        pos_list = []
        seq_list = []
        for i in range(B):
            if active[i] is None:
                raw_ptrs[i] = dummy_ptr
                pos_list.append(0)
                seq_list.append(1)
                continue
            pos = active[i]["cur"]
            need_b = (((pos + 1) * bpt + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
            if need_b > active[i]["prep_bytes"]:
                free_before = mgr.free_pages()
                old_prep = active[i]["prep_bytes"]
                mgr.prepare(active[i]["h"], need_b)
                active[i]["prep_bytes"] = need_b
                free_after = mgr.free_pages()
                reused = max(0, free_before - free_after)
                if reused > 0:
                    recycled_pages += reused
                    # Verify every byte of the newly mapped recycled page is 0!
                    pg_view = vmm_tensor_ext.from_ptr_u8(active[i]["ptr"] + old_prep, [need_b - old_prep], 0)
                    if int((pg_view != 0).sum().item()) > 0:
                        leaked_recycled_pages += reused
            raw_ptrs[i] = active[i]["ptr"]
            pos_list.append(pos)
            seq_list.append(pos + 1)
            active[i]["cur"] += 1
        peak_mib = max(peak_mib, (mgr.prepared_bytes() - PAGE_BYTES) / (1024 * 1024))
        base_ptrs_t.copy_(torch.tensor(raw_ptrs, dtype=torch.int64))
        pos_t.copy_(torch.tensor(pos_list, dtype=torch.int32))
        seqlens_t.copy_(torch.tensor(seq_list, dtype=torch.int32))

        for lyr in range(num_layers):
            _write_kv_ptr_table_kernel[(B, H_kv)](
                base_ptrs_t, k_step, v_step, pos_t, lyr,
                stride_tok_r, stride_kv_r, stride_layer_c, H_kv, D,
            )
            _gqa_decode_ptr_table_kernel[(B, H_q)](
                q_step, base_ptrs_t, seqlens_t, out_buf, lyr, scale,
                stride_tok_r, stride_kv_r, stride_layer_c, H_q, H_kv, D, BLOCK_N=16,
            )
        torch.cuda.synchronize()

        for i in range(B):
            if active[i] is not None and active[i]["cur"] >= active[i]["target"]:
                mgr.release_request(active[i]["h"])
                if queue:
                    h = mgr.create_request(cap_bytes)
                    p = mgr.view_ptr(h)
                    active[i] = {"h": h, "ptr": p, "target": queue.pop(0), "cur": 0, "prep_bytes": 0}
                else:
                    active[i] = None
        ts1 = time.perf_counter()
        step_us.append((ts1 - ts0) * 1e6)
        total_steps += 1

    tot_s = time.perf_counter() - t_all0
    mgr.release_request(dummy_h)
    mgr.close()
    results["verified_kv_cache"] = {
        "total_steps": total_steps,
        "total_s": round(tot_s, 3),
        "step_p50_us": round(pct(step_us, 50), 1),
        "step_p99_us": round(pct(step_us, 99), 1),
        "step_max_us": round(max(step_us), 1),
        "peak_kv_mib": round(peak_mib, 2),
        "recycled_units": recycled_pages,
        "recycled_mib": round(recycled_pages * 2.0, 1),
        "leaked_recycled_units": leaked_recycled_pages,
    }
    print(f"  {'verified_kv_cache':20s}: {results['verified_kv_cache']}")
    return results


def main():
    global BRIDGE_SO
    default_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["decode_b1", "decode_b8", "decode_b16", "fragmentation", "churn", "all"],
        default="all",
    )
    ap.add_argument("--out-dir", default=default_out)
    ap.add_argument("--bridge-lib", default=BRIDGE_SO)
    args = ap.parse_args()

    BRIDGE_SO = args.bridge_lib
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    file_map = {
        "decode_b1": "qwen_decode_b1.json",
        "decode_b8": "qwen_decode_b8.json",
        "decode_b16": "qwen_decode_b16.json",
        "fragmentation": "fragmentation.json",
        "churn": "churn_b8.json",
    }

    if args.mode == "all":
        # Run each experiment in its own subprocess so vattention.cleanup() stays isolated.
        for sub in ["decode_b1", "decode_b8", "decode_b16", "fragmentation", "churn"]:
            print(f"\n>>> Running subprocess: --mode {sub}")
            subprocess.run(
                [sys.executable, "-u", __file__, "--mode", sub, "--out-dir", out_dir, "--bridge-lib", BRIDGE_SO],
                check=True,
            )
        return

    if args.mode == "decode_b1":
        res = run_exp1_batch(1, 500)
    elif args.mode == "decode_b8":
        res = run_exp1_batch(8, 500)
    elif args.mode == "decode_b16":
        res = run_exp1_batch(16, 500)
    elif args.mode == "fragmentation":
        res = run_exp2_frag_and_paged_leak()
    elif args.mode == "churn":
        res = run_exp3_churn()

    with open(os.path.join(out_dir, file_map[args.mode]), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
