"""What the two drafters share: one block per lane for the round runtime, and the fixed buffers
and captured graphs of the single-request worker's window."""

from pathlib import Path

import torch

from ..checkpoint import read_contract


class Drafter:
    """A drafter owns attention projections and borrows everything else from the frozen target.

    Subclasses implement `propose_blocks` (one block per lane, any number of lanes) and
    `_forward` (the single request's block at the fixed buffers below).
    """

    block_size = 16
    # A prefix of this many rows or more is read in several parts.
    split_prefix = 256
    # Whether the single-request graph differs between the two cases (if not, its kernel decides).
    split_graph = True

    def __init__(self, target, checkpoint_path):
        self.target = target
        self.model = target.model
        self.checkpoint_path = Path(checkpoint_path)
        self.config = read_contract(self.checkpoint_path, self.model)
        parameter = self.model.pre_executor.embed_tokens.weight
        self.device, self.dtype = parameter.device, parameter.dtype
        self.offsets = torch.arange(self.block_size, device=self.device)

    def kv_planes(self, planes, heads, dim):
        """(K, V) views of the target's KV planes, checked for the layout the kernels read."""
        pool = self.target.runner.token_to_kv_pool
        buffers = [pool.get_kv_buffer(plane) for plane in planes]
        for pair in buffers:
            for buf in pair:
                if (buf.ndim != 3 or buf.shape[1:] != (heads, dim) or buf.stride()[1:] != (dim, 1)
                        or buf.dtype != self.dtype):
                    raise ValueError("LoopMax requires BF16 token/head/dim KV views for every plane it reads")
        return buffers

    def propose_blocks(self, anchors, slots, visible, committed, *, proposal_count=None, return_logits=False):
        """Greedy candidates [lanes, 15] of one block per lane (with return_logits: their logits [lanes, 15, V]).

        `slots[b, p]` is the KV slot of logical token p of lane b. Positions before `committed[b]`
        are read from the full-depth KV, positions up to `visible[b]` from the shallow KV.
        """
        raise NotImplementedError

    # ---- the single-request worker's block: fixed addresses, prefix lengths read on replay
    def setup_window(self):
        from .solo import BlockGraphs, DeviceWindow, ShallowGate

        target = self.target
        self.ids = torch.zeros(self.block_size, dtype=torch.long, device=self.device)
        self.prefix_length = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.committed_length = torch.zeros_like(self.prefix_length)
        self.slot_indices = target._slots.to(dtype=torch.int32, copy=True)
        self.gate = ShallowGate(self.device, self.model.config.vocab_size)
        self.use_split = False
        # Stand-alone replays of the drafter cover a request's last, shorter block. Whole blocks
        # run in the graph that also holds their shallow verification (BlockGraphs).
        self.graphs = {False: self._capture_graph()}
        self.graphs[True] = self.graphs[False]
        if self.split_graph and target.context_limit >= self.split_prefix:
            self.use_split = True
            self.graphs[True] = self._capture_graph()
            self.use_split = False
        self.block_graphs = BlockGraphs(self)
        self.window = DeviceWindow(self)

    def _forward(self, count):
        """Logits of candidate rows 1..count of the block at `ids`, `prefix_length`, `committed_length`."""
        raise NotImplementedError

    @torch.inference_mode()
    def _capture_graph(self):
        # All addresses and launch grids stay fixed; the kernels read both prefix lengths on replay.
        # Warm up with an empty prefix to avoid reading uninitialized target KV.
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(device=self.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            self._forward(self.block_size - 1).argmax(dim=-1)
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            logits = self._forward(self.block_size - 1)
            ids = logits.argmax(dim=-1)
        return graph, ids, logits

    @torch.inference_mode()
    def propose_tail(self, anchor, count, prefix, *, logits=False):
        """Candidates of a block shorter than sixteen rows at the end of a request."""
        if not (0 <= count < self.block_size and self.target.cache_length <= prefix
                and prefix + count + 1 <= self.target.context_limit):
            raise ValueError("Draft slots must fit after the visible KV prefix")
        if count == 0:
            return self.ids[:0] if not logits else self.ids.new_zeros((0, self.model.config.vocab_size)).float()
        if isinstance(anchor, torch.Tensor):
            self.ids[0].copy_(anchor.reshape(()))
        else:
            self.ids[0].fill_(anchor)
        self.prefix_length.fill_(prefix)
        self.committed_length.fill_(self.target.cache_length)
        graph, ids, rows = self.graphs[prefix >= self.split_prefix]
        graph.replay()
        return rows[:count] if logits else ids[:count]
