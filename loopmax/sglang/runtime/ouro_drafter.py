"""The Ouro drafter: one pass over the target's layers with attention projections of its own.

It shares Ouro's frozen embedding, the four norms of every layer, the MLPs, the loop-end norm and
the head. Committed prefix rows are read from the last pass's KV, shallow-verified rows from the
first pass's.
"""

from safetensors import safe_open
import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from .draft_kernels import attend_block, attend_blocks, split_scratch
from .drafter import Drafter


@triton.jit
def _carry_kernel(update, residual, weight, next_weight, out, normalized,
                  width: tl.constexpr, tile: tl.constexpr,
                  eps: tl.constexpr, next_eps: tl.constexpr):
    col = tl.arange(0, tile)
    index = tl.program_id(0) * width + col
    valid = col < width
    x = tl.load(update + index, mask=valid, other=0).to(tl.float32)
    w = tl.load(weight + col, mask=valid, other=0).to(tl.float32)
    r = tl.load(residual + index, mask=valid, other=0).to(tl.float32)
    # SGLang Ouro's RMSNorm multiplies its weight in FP32 before storing.
    # The projection update AND the residual sum each cross a BF16 boundary.
    dtype = update.dtype.element_ty
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / width + eps)
    branch = (x * inv * w).to(dtype).to(tl.float32)
    carried = (branch + r).to(dtype)
    tl.store(out + index, carried, mask=valid)
    y = carried.to(tl.float32)
    inv2 = tl.rsqrt(tl.sum(y * y, axis=0) / width + next_eps)
    w2 = tl.load(next_weight + col, mask=valid, other=0).to(tl.float32)
    tl.store(normalized + index, y * inv2 * w2, mask=valid)


def carry_norm(update, residual, post_norm, next_norm):
    """Post-branch norm, BF16 residual add and the next input norm of Ouro's residual flow in one launch."""
    width = update.shape[-1]
    output = torch.empty_like(update)
    normalized = torch.empty_like(update)
    _carry_kernel[(update.numel() // width,)](
        update, residual, post_norm.weight, next_norm.weight, output, normalized,
        width, triton.next_power_of_2(width), post_norm.variance_epsilon,
        next_norm.variance_epsilon, num_warps=8,
    )
    return output, normalized


class OuroDrafter(Drafter):
    def __init__(self, target, checkpoint_path):
        super().__init__(target, checkpoint_path)
        model = self.model
        self.blocks = model.recurrent_executor.blocks
        saved = {"bfloat16": "BF16", "float32": "F32"}[self.config["dtype"]]
        hidden = model.config.hidden_size
        projections = ("q_proj", "k_proj", "v_proj", "o_proj")
        self.weights = []
        with safe_open(str(self.checkpoint_path / "drafter.safetensors"), framework="pt", device="cpu") as handle:
            if set(handle.keys()) != {f"attentions.{i}.{p}.weight" for i in range(len(self.blocks))
                                      for p in projections}:
                raise ValueError("Checkpoint attention keys differ from the target's layers")
            for i, block in enumerate(self.blocks):
                attention = block.self_attn
                shapes = [(attention.q_size, hidden), (attention.kv_size, hidden),
                          (attention.kv_size, hidden), (hidden, attention.q_size)]
                tensors = []
                for projection, shape in zip(projections, shapes):
                    name = f"attentions.{i}.{projection}.weight"
                    entry = handle.get_slice(name)
                    if tuple(entry.get_shape()) != shape or entry.get_dtype() != saved:
                        raise ValueError(f"Unexpected checkpoint shape or dtype for {name}")
                    tensors.append(handle.get_tensor(name).to(device=self.device, dtype=self.dtype))
                self.weights.append((torch.cat(tensors[:3], dim=0), tensors[3]))
        attention = self.blocks[0].self_attn
        layers, heads, dim = len(self.blocks), attention.num_kv_heads, attention.head_dim
        self.shallow = self.kv_planes(range(layers), heads, dim)
        self.full = self.kv_planes(range((model.recurrent_steps - 1) * layers, model.recurrent_steps * layers),
                                   heads, dim)
        self.scratch = split_scratch(self.device, attention.num_heads, dim)
        self.splits = self.scratch[1].shape[-1]
        if target.stages is not None:
            self.setup_window()

    def _mix(self, i, projected, hidden):
        """The residual updates of layer i after its attention; returns the next layer's input too."""
        block = self.blocks[i]
        hidden, mlp_input = carry_norm(projected, hidden, block.post_attention_layernorm,
                                       block.pre_feedforward_layernorm)
        next_norm = (self.blocks[i + 1].input_layernorm if i + 1 < len(self.blocks)
                     else self.model.recurrent_executor.step_norm)
        return carry_norm(block.mlp(mlp_input), hidden, block.post_feedforward_layernorm, next_norm)

    def _project(self, i, normalized, positions, shape):
        attention = self.blocks[i].self_attn
        q, k, v = F.linear(normalized, self.weights[i][0]).split(
            (attention.q_size, attention.kv_size, attention.kv_size), dim=-1)
        q, k = attention.rotary_emb(positions, q, k)
        dim = attention.head_dim
        return (q.reshape(*shape, attention.num_heads, dim), k.reshape(*shape, attention.num_kv_heads, dim),
                v.reshape(*shape, attention.num_kv_heads, dim))

    @torch.inference_mode()
    def propose_blocks(self, anchors, slots, visible, committed, *, proposal_count=None, return_logits=False):
        batch, width = anchors.numel(), self.block_size
        model = self.model
        if slots.stride(1) != 1:
            slots = slots.contiguous()
        positions = (visible[:, None] + self.offsets).reshape(-1)
        ids = torch.zeros((batch, width), dtype=torch.long, device=anchors.device)
        ids[:, 0] = anchors
        hidden = model.pre_executor.embed_tokens(ids.view(-1))
        normalized = self.blocks[0].input_layernorm(hidden)
        scratch = split_scratch(self.device, self.blocks[0].self_attn.num_heads, self.blocks[0].self_attn.head_dim,
                                batch=batch, splits=self.splits)
        for i, block in enumerate(self.blocks):
            attention = block.self_attn
            q, k, v = self._project(i, normalized, positions, (batch, width))
            attended = attend_blocks(q, k, v, self.full[i], self.shallow[i], slots, visible, committed,
                                     attention.scaling, scratch, self.split_prefix)
            hidden, normalized = self._mix(i, F.linear(attended.view(batch * width, attention.q_size),
                                                       self.weights[i][1]), hidden)
        count = width - 1 if proposal_count is None else proposal_count
        rows = normalized.view(batch, width, -1)[:, 1:1 + count].reshape(batch * count, -1)
        head = model.post_executor.lm_head.weight[:model.config.vocab_size]
        if return_logits:
            return F.linear(rows, head).view(batch, count, -1)
        return F.linear(rows, head).argmax(dim=-1).view(batch, count)

    def _forward(self, count):
        model = self.model
        positions = self.offsets + self.prefix_length
        hidden = model.pre_executor.embed_tokens(self.ids)
        normalized = self.blocks[0].input_layernorm(hidden)
        for i, block in enumerate(self.blocks):
            attention = block.self_attn
            q, k, v = self._project(i, normalized, positions, (self.block_size,))
            attended = attend_block(q, k, v, self.full[i], self.shallow[i], self.slot_indices,
                                    self.prefix_length, self.committed_length, attention.scaling,
                                    scratch=self.scratch if self.use_split else None)
            hidden, normalized = self._mix(i, F.linear(attended.view(self.block_size, attention.q_size),
                                                       self.weights[i][1]), hidden)
        # Slot zero is the known anchor. All other slots predict their own position.
        head = model.post_executor.lm_head.weight[:model.config.vocab_size]
        return F.linear(normalized[1:count + 1], head)
