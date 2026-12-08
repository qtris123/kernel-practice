"""Practice: Chunked Linear Attention from Scratch in Triton.

Run directly in terminal:
    python practice_chunk_linear_attention.py

This script contains:
  1. A pure PyTorch reference recurrence (ground truth oracle).
  2. The custom Triton chunked linear attention implementation:
     - Kernel 1: `chunk_state_kernel` (Phase 1: sequential chunk boundary scan)
     - Kernel 2: `chunk_output_kernel` (Phase 2: parallel chunk output generation)
     - Python launch wrapper: `chunk_linear_attention`
  3. A verification test and benchmark script in `if __name__ == '__main__':`

Fill in the TODO sections and run the script to test accuracy and measure speedup!
"""

import math
import time
import torch
import triton
import triton.language as tl


# ==============================================================================
# 1. Ground Truth Reference (Pure PyTorch Recurrence)
# ==============================================================================
@torch.no_grad()
def reference_linear_attention(q, k, v, scale=None):
    """
    Standard sequential linear attention recurrence:
        S_t = S_{t-1} + k_t^T @ v_t
        o_t = (q_t * scale) @ S_t
    Shapes:
        q: [B, H, T, Dk]
        k: [B, H, T, Dk]
        v: [B, H, T, Dv]
    Returns:
        out:   [B, H, T, Dv]
        state: [B, H, Dk, Dv] (final state)
    """
    B, H, S, D = q.shape
    _, _, _, V = v.shape
    state = torch.zeros([B,H, S + 1, D, V], dtype = q.dtype, device = q.device)
    out = torch.zeros([B, H, S, V], dtype = q.dtype, device = q.device)
    for i in range(S):
        state[:, :, i + 1] = state[:, :, i] + k[:, :, i].unsqueeze(-1) @ v[:, :, i].unsqueeze(-2)
        out[:, :, i] = (q[:, :, i].unsqueeze(-2) @ state[:, :, i + 1]).squeeze(-2) # [1, Dk] @ [Dk, Dv] -> [1, Dv].squeeze(-2) = [Dv]
    return out, state[:, :, -1]


# # ==============================================================================
# # 2. Kernel 1: Chunk Boundary State Forward (Phase 1)
# # ==============================================================================
# @triton.jit
# def chunk_state_kernel(
#     K, V, States,
#     seq_len, num_chunks,
#     HEAD_DIM: tl.constexpr, VALUE_DIM: tl.constexpr,
#     CHUNK: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
# ):
#     """
#     Kernel 1: Sequential scan over chunks to compute all boundary states.
#     Grid: (HEAD_DIM // BLOCK_K, VALUE_DIM // BLOCK_V, B * H)
    
#     Each thread block owns a [BLOCK_K, BLOCK_V] tile of the state matrix
#     and scans through chunks 0 to num_chunks-1.
#     """
#     hk = tl.program_id(0)
#     vk = tl.program_id(1)
#     bh = tl.program_id(2)

#     k_offs = hk * BLOCK_K + tl.arange(0, BLOCK_K)
#     v_offs = vk * BLOCK_V + tl.arange(0, BLOCK_V)
#     row_base_idx = bh * (num_chunks + 1) * HEAD_DIM # first headdim on the first chunk of bh 
#     # get patch of chunk in a bh
#     state = tl.load(States + (row_base_idx + k_offs[:, None])* VALUE_DIM + v_offs[None,:])
#     # traverse along the sequence (chunk by chunk)
#     for i in range(num_chunks):
#         chunk = i * CHUNK + tl.arange(0, CHUNK)
#         # get chunk-portioned of k and v, [b, h, s, dk/dv] -> [CHUNK, BLOCK_K/BLOCK_V]
#         k_idx = (bh * seq_len + chunk[:, None])*HEAD_DIM + k_offs[None, :]
#         v_idx = (bh * seq_len + chunk[:, None])*VALUE_DIM + v_offs[None, :]

#         k_tile = tl.load(K + k_idx)
#         v_tile = tl.load(V + v_idx)

#         state += tl.dot(tl.trans(k_tile), v_tile) # [BLOCK_K, BLOCK_v]
#         # each bh requires (num_chunks + 1) to move to the next bh -> bh * (num_chunks + 1) is required to move to bh, then we get to the chunk id we want to
#         tl.store(States + ((bh * (num_chunks + 1) + i + 1) * HEAD_DIM + k_offs[:, None])*VALUE_DIM + v_offs[None, :], state)
#     # continually udpate the current chunk state, and write to States at a chunk_id-th + 1 position

# Nov 24, 26
@triton.jit #  (Dk // BLOCK_K, Dv // BLOCK_V, B * H)
def chunk_state_kernel(
    K, V, States, seq_len, num_chunks,
    HEAD_DIM: tl.constexpr, VALUE_DIM: tl.constexpr,
    CHUNK: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
):
    # traverse along the sequence dimension, working on small patch of K and V, for each BH
    # note: state[0] is initial state, so state_dim is +1
    kid = tl.program_id(0)
    vid = tl.program_id(1)
    bh = tl.program_id(2)
    k_offs = kid * BLOCK_K + tl.arange(0, BLOCK_K)
    v_offs = vid * BLOCK_V + tl.arange(0, BLOCK_V)
    # get a small patch of state
    state_idx = (bh * (num_chunks + 1) * HEAD_DIM + k_offs[:, None]) * VALUE_DIM + v_offs[None, :]
    state = tl.load(States + state_idx)
    # traverse across num_chunk dimension, get updated chunk at each chunk idx 
    for c_id in range(0, num_chunks):
        c_offs = c_id * CHUNK + tl.arange(0, CHUNK)
        k_idx =  (bh * seq_len + c_offs[:, None]) * HEAD_DIM + k_offs[None, :]
        v_idx = (bh * seq_len + c_offs[:, None]) * VALUE_DIM + v_offs[None, :]
        k_tile = tl.load(K + k_idx, mask = c_offs[:, None] < seq_len, other = 0.0)
        v_tile = tl.load(V + v_idx, mask = c_offs[:, None] < seq_len, other = 0.0)

        state += tl.dot(tl.trans(k_tile), v_tile)
        # update chunk, then save to corresponding position
        tl.store(States + ((bh * (num_chunks + 1) + (c_id + 1)) * HEAD_DIM + k_offs[:, None]) * VALUE_DIM + v_offs[None, :], state) 

# ==============================================================================
# 3. Kernel 2: Chunk Output Forward (Phase 2)
# ==============================================================================
# @triton.jit
# def chunk_output_kernel(
#     Q, K, V, States, Out,
#     scale: tl.constexpr, seq_len, num_chunks,
#     HEAD_DIM: tl.constexpr, VALUE_DIM: tl.constexpr,
#     CHUNK: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
# ):
#     """
#     Kernel 2: Parallel output generation across all chunks.
#     Grid: (num_chunks, VALUE_DIM // BLOCK_V, B * H)
#     Each thread block computes the output for ONE chunk in parallel:
#         out = Q @ S_{entry} + (Q @ K^T) @ V
#     """
#     chunk_id = tl.program_id(0) # -> each thread block is dedicated to calculating the output for ONE specific chunk_id (loop over numchunks is wrong)
#     # inside the chunk, attn calc has two parts:
#     # - inter-chunk; Q_chunk @ S_entry
#     # - intra-chunk: Q_chunk @ K_chunk.T * MASK) @ V_chunk
#     v_id = tl.program_id(1)
#     bh = tl.program_id(2)

#     v_offs = v_id * BLOCK_V + tl.arange(0, BLOCK_V)
#     chunk_offs = chunk_id * CHUNK + tl.arange(0, CHUNK)
#     # load state from the previous chunk -> inter chunk [b, h, chunk_id, arange(BLOCK_K)?, v_id * BLOCK_V + range(BLOCK)] 
#     # inter-chunk
#     row_base_idx = (bh * (num_chunks + 1) + chunk_id) * HEAD_DIM
#     inter = tl.zeros([CHUNK, BLOCK_V], dtype = tl.float32) 
#     # load q, k within the current chunk, and get the score matrix [CHUNK, CHUNK] -> intra chunk
#     scores = tl.zeros([CHUNK, CHUNK], dtype = tl.float32)
#     # WE MUST LOOP OVER HEAD_DIM!!
#     for i in range(HEAD_DIM // BLOCK_K):
#         offs = i * BLOCK_K + tl.arange(0, BLOCK_K)
#         q_idx = (bh * seq_len + chunk_offs[:, None])*HEAD_DIM + offs[None, :] # [CHUNK, BLOCK_K]
#         k_idx = (bh * seq_len + chunk_offs[:, None])*HEAD_DIM + offs[None, :]
#         state_idx = ((bh * (num_chunks + 1) + chunk_id)*HEAD_DIM + offs[:, None]) * VALUE_DIM + v_offs[None, :]
#         q_tile = tl.load(Q + q_idx)
#         k_tile = tl.load(K + k_idx)
#         state_tile = tl.load(States + state_idx)
        
#         scores += tl.dot(q_tile, tl.trans(k_tile)) * scale # [CHUNK, CHUNK]
#         inter += tl.dot(q_tile, state_tile)  # [CHUNK, BLOCK_K] @ [BLOCK_K, BLOCK_V] -> [CHUNK, BLOCK_V]
#     # then causal mask the score matrix - mask to 0.0
#     mask = chunk_offs[:, None] >= chunk_offs[None, :]
#     scores = tl.where(mask, scores, 0.0)

#     v_tile = tl.load(V + (bh * seq_len + chunk_id * CHUNK + tl.arange(0, CHUNK))[:, None] * VALUE_DIM + v_offs[None, :])
#     # out = inter + intra = 
#     out = tl.dot(scores, v_tile) + inter
#     tl.store(Out + (bh * seq_len + chunk_id * CHUNK + tl.arange(0, CHUNK))[:, None] * VALUE_DIM + v_offs[None, :], out)

# Nov 24
@triton.jit
def chunk_output_kernel(
    Q, K, V, States, O, scale, seq_len, num_chunks, 
    HEAD_DIM : tl.constexpr, VALUE_DIM : tl.constexpr, 
    CHUNK: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr
):
    cid = tl.program_id(0)
    vid = tl.program_id(1)
    bh = tl.program_id(2)
    # trarverse across the feature dimension of queries (keys) for each chunk, in each bh
    # note: each chunk corresponds to a section along the sequence dimension -> don't need to traverse along the seq dim
    v_offs = vid * BLOCK_V + tl.arange(0, BLOCK_V)
    c_offs = cid * CHUNK + tl.arange(0, CHUNK)
    inter = tl.zeros([CHUNK, BLOCK_V], dtype = tl.float32)
    scores = tl.zeros([CHUNK, CHUNK], dtype = tl.float32)
    # since we traverse along the dimension, [chunk, k_id'] x [k_id', chunk] = [chunk, chunk] -> += state of [chunk, chunk]
    # as we += into state, after traversing along the dimension, we will get the final state output for the chunk of bh
    for i in range(HEAD_DIM // BLOCK_K):
        # => we need to load the specific chunk first as the inter chunk
        # traverse along the feature dimension, to update both the inter (with * q) and intra scores (causal)
        # intially, inter = 0; then inter += q_tile' @ state' (sharding on the key feature dimension)
        # for intra (scores), q' @ k'.T (sharding on the key feature dimension)
        q_offs = i * BLOCK_K + tl.arange(0, BLOCK_K)
        q_idx = (bh * seq_len + c_offs[:, None]) * HEAD_DIM + q_offs[None, :]
        k_idx = (bh * seq_len + c_offs[:, None]) * HEAD_DIM + q_offs[None, :]
        state_idx = ((bh * (num_chunks + 1) + cid) * HEAD_DIM + q_offs[:, None]) * VALUE_DIM + v_offs[None,:]
        q_tile = tl.load(Q + q_idx, mask = c_offs[:, None] < seq_len, other = 0.0)
        k_tile = tl.load(K + k_idx, mask = c_offs[:, None] < seq_len, other = 0.0)
        state_tile = tl.load(States + state_idx)
        inter += tl.dot(q_tile, state_tile) # * scale # q_tile requires *scale.

        scores += tl.dot(q_tile, tl.trans(k_tile)) # * scale
    # mask the intra scores
    mask = c_offs[:, None] >= c_offs[None, :]
    scores = tl.where(mask, scores, 0.0)
    v_idx = (bh * seq_len + c_offs[:, None]) * VALUE_DIM + v_offs[None, :]
    v_tile = tl.load(V + v_idx, mask = c_offs[:, None] < seq_len, other = 0.0)
    out = inter + tl.dot(scores, v_tile)
    tl.store(O + v_idx, out)


# ==============================================================================
# 4. Python Launcher
# ==============================================================================
def chunk_linear_attention(q, k, v, scale=None, chunk_size=64):
    """
    Python wrapper that allocates buffers and launches the 2 Triton kernels.
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    assert T % chunk_size == 0, f"Sequence length T={T} must be a multiple of chunk_size={chunk_size}"
    assert Dk in (64, 128) and Dv in (64, 128), "Dimensions must be 64 or 128"

    if scale is None:
        scale = 1.0 / math.sqrt(Dk)

    num_chunks = T // chunk_size
    BLOCK_K = 64
    BLOCK_V = 64

    # 1. Allocate States buffer: [B, H, num_chunks + 1, Dk, Dv]
    # S_0 is zero by default
    states = torch.zeros(B, H, num_chunks + 1, Dk, Dv, device=q.device, dtype=torch.float32)

    # 2. Phase 1: Launch chunk_state_kernel (Sequential scan across chunks)
    grid_states = (Dk // BLOCK_K, Dv // BLOCK_V, B * H)
    chunk_state_kernel[grid_states](
        k, v, states,
        T, num_chunks,
        HEAD_DIM=Dk, VALUE_DIM=Dv,
        CHUNK=chunk_size, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V,
        num_stages=2,
    )

    # 3. Allocate Output buffer: [B, H, T, Dv]
    out = torch.empty_like(v)

    # 4. Phase 2: Launch chunk_output_kernel (Parallel across ALL chunks)
    grid_output = (num_chunks, Dv // BLOCK_V, B * H)
    chunk_output_kernel[grid_output](
        q, k, v, states, out,
        scale, T, num_chunks,
        HEAD_DIM=Dk, VALUE_DIM=Dv,
        CHUNK=chunk_size, BLOCK_K=BLOCK_K, BLOCK_V=BLOCK_V,
        num_stages=2,
    )

    final_state = states[:, :, -1]
    return out, final_state


# ==============================================================================
# 5. Verification & Benchmark Suite
# ==============================================================================
def benchmark_fn(fn, *args, warmup=5, iters=20, **kwargs):
    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        fn(*args, **kwargs)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / iters


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("CUDA is required to run Triton kernels.")
        exit(1)

    torch.manual_seed(42)
    device = "cuda"
    dtype = torch.float32

    # Dimensions
    B, H, T, Dk, Dv = 2, 4, 1024, 64, 64
    scale = 1.0 / math.sqrt(Dk)

    print("=" * 70)
    print(f"Testing Chunked Linear Attention on {torch.cuda.get_device_name()}")
    print(f"Shape: B={B}, H={H}, T={T}, Dk={Dk}, Dv={Dv}, dtype={dtype}")
    print("=" * 70)

    # Generate Q, K, V with realistic scales (normalized keys)
    q = torch.randn(B, H, T, Dk, device=device, dtype=dtype) * 0.2
    k = torch.randn_like(q)
    k = (k / k.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(dtype)
    v = torch.randn(B, H, T, Dv, device=device, dtype=dtype) * 0.2

    # Run PyTorch Reference
    print("\n[1/3] Running Reference Recurrent Implementation...")
    out_ref, state_ref = reference_linear_attention(q, k, v, scale)

    # Run Custom Triton Chunked Linear Attention
    print("[2/3] Running Custom Triton Chunked Kernel...")
    out_tri, state_tri = chunk_linear_attention(q, k, v, scale=scale, chunk_size=64)

    # Accuracy Check (Relative RMS and Max Absolute Error)
    diff_out = (out_tri.float() - out_ref.float()).abs()
    max_out_diff = diff_out.max().item()
    rms_out = (diff_out ** 2).mean().sqrt().item()
    ref_rms = (out_ref.float() ** 2).mean().sqrt().item()
    rel_rms_out = rms_out / max(ref_rms, 1e-12)

    diff_state = (state_tri.float() - state_ref.float()).abs()
    max_state_diff = diff_state.max().item()
    rel_rms_state = (diff_state ** 2).mean().sqrt().item() / max((state_ref.float() ** 2).mean().sqrt().item(), 1e-12)

    print("\n[3/3] Accuracy Verification:")
    print(f"  Output:      max_abs={max_out_diff:.3e}, relative_RMS={rel_rms_out:.3e}")
    print(f"  Final State: max_abs={max_state_diff:.3e}, relative_RMS={rel_rms_state:.3e}")

    # Check tolerances (matches course autograder)
    if rel_rms_out < 5e-3 and rel_rms_state < 5e-3:
        print("  --> [SUCCESS] Triton Chunked Attention matches PyTorch Reference!")
    else:
        print("  --> [FAILURE] Outputs differ! Check your kernel implementations.")

    # Speed Benchmark
    print("\n" + "=" * 70)
    print("Latency Benchmark (Sequence Length T = 1024):")
    print("=" * 70)
    t_ref = benchmark_fn(reference_linear_attention, q, k, v, scale)
    t_tri = benchmark_fn(chunk_linear_attention, q, k, v, scale=scale)

    print(f"  PyTorch Reference Recurrence: {t_ref:8.3f} ms")
    print(f"  Triton Chunked Attention:     {t_tri:8.3f} ms")
    print(f"  Speedup:                      {t_ref / t_tri:8.2f}x")
    print("=" * 70)
