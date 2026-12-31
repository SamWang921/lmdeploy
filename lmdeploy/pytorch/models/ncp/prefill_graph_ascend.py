# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend piecewise prefill with eager boundaries for stateful GDN and MLA operations."""
from dataclasses import replace

import torch

from lmdeploy.pytorch.backends.ascend.graph_runner.piecewise import (
    PiecewiseGraphBuild,
    PiecewiseGraphManager,
    _is_oom_error,
    count_failsoft,
    graph_buckets,
    piecewise_graph_execution,
    trace_piecewise_npu_graph,
)
from lmdeploy.pytorch.backends.graph_runner import is_preparing_prefill
from lmdeploy.utils import get_logger

from .graph_shapes import prefill_capture_sizes

logger = get_logger('lmdeploy')


def _stage_buckets(stage, max_tokens):
    # Overrides and warmup sizes are in text tokens. The predictor budget is already in concept rows.
    divisor = 4 if stage == 'predictor' else 1
    text_limit = max_tokens * divisor
    sizes = graph_buckets()
    if not sizes:
        sizes = [n for n in prefill_capture_sizes(text_limit) if 64 <= n <= 4096 and n & (n - 1) == 0]
    return sorted({n // divisor for n in sizes if divisor <= n <= text_limit} or {max_tokens})


class AscendNCPStageGraph:
    """Capture and replay the graphable parts of one NCP prefill stage."""

    def __init__(self, stack, routes, max_tokens, graph_pool=None):
        for layer in stack.layers:
            layer.attention.enable_piecewise_cuda_graph()
        self.stack = stack
        self.routes = routes
        self.max_tokens = max_tokens
        self.buckets = _stage_buckets(stack.stage, max_tokens)
        self.manager = PiecewiseGraphManager(self)
        self._graph_pool = graph_pool
        self._dead_descriptors: set[tuple[int, bool]] = set()

    def reset(self):
        """Discard this stage's prepared graph plans."""
        self.manager.reset()
        self._dead_descriptors.clear()

    def __call__(self, rows, routes, layout, gdn, mla, states, blocks, workspace, banks=(), aligned=None,
                 concept_rows=None):
        stack = self.stack

        def eager():
            return stack(rows, routes, layout, gdn, mla, states, blocks, workspace, banks, aligned, concept_rows)

        n = len(rows)
        if not 0 < n <= self.max_tokens:
            count_failsoft('no_plan', f'stage={stack.stage} rows={n}>max_tokens={self.max_tokens}')
            return eager()
        bucket = self._bucket(n)
        if bucket is None:
            count_failsoft('bucket_mismatch', f'stage={stack.stage} rows={n} buckets={self.buckets}')
            return eager()
        # Indexed decoder plans consume a compact source bank and an additional row map.
        indexed = concept_rows is not None
        descriptor = (bucket, indexed)
        if descriptor in self._dead_descriptors:
            return eager()
        has_plan = self.manager.has_plan(descriptor)
        if not has_plan and not is_preparing_prefill():
            count_failsoft('no_plan',
                           f'stage={stack.stage} bucket={bucket} indexed={indexed} serving hit without plan')
            return eager()
        frame = dict(gdn=gdn, mla=mla, states=states, blocks=blocks, workspace=workspace)
        inputs = (rows, *(s for bank in banks for s in bank))
        if aligned is not None:
            inputs += (aligned,)
        capacities = [bucket] * len(inputs)
        if indexed:
            # A request of q text rows touches at most (q + 6) // 4 source rows,
            # including its incoming latest. The capacity also covers mixed phases.
            capacity = min(bucket, (bucket + 6 * workspace.max_requests) // 4)
            if len(aligned) > capacity:
                count_failsoft('bucket_mismatch',
                               f'stage={stack.stage} aligned={len(aligned)}>capacity={capacity}')
                return eager()
            capacities[-(1 + len(banks[-1])):] = [capacity] * (1 + len(banks[-1]))
            inputs += (concept_rows,)
            capacities.append(bucket)
        args = dict(inputs=inputs, capacities=capacities, indexed=indexed,
                    layout=replace(layout, num_rows=bucket), frame=frame)
        with piecewise_graph_execution(n, bucket):
            if has_plan:
                # Replay is outside the fail-soft eager retry: a replay
                # exception can happen after stateful GDN/MLA caches have
                # advanced, so falling back to eager would advance state a
                # second time. Propagate the failure instead.
                try:
                    result = self.manager.replay(descriptor, args)
                except Exception as e:
                    count_failsoft('oom' if _is_oom_error(e) else 'replay_error',
                                   f'stage={stack.stage} bucket={bucket} indexed={indexed}: {e!r}')
                    raise
            else:
                # Only pre-mutation prepare failures are fail-soft; poison only
                # this (bucket, indexed) variant key and keep healthy plans.
                try:
                    result = self.manager.prepare(descriptor, args)
                except Exception as e:
                    is_oom = _is_oom_error(e)
                    count_failsoft('oom' if is_oom else 'capture_error',
                                   f'stage={stack.stage} bucket={bucket} indexed={indexed}: {e!r}')
                    self._dead_descriptors.add(descriptor)
                    if is_oom and hasattr(torch, 'npu') and torch.npu.is_available():
                        torch.npu.empty_cache()
                    logger.warning(f'NCP ascend piecewise capture failed for bucket={bucket} '
                                   f'indexed={indexed} stage={stack.stage}, falling back to eager: {e!r}')
                    return eager()
        hidden, sources = result
        return hidden[:n].clone(), tuple(s[:n].clone() for s in sources)

    def execution_rows(self, rows, resumed):
        """Count the rows the current graph or eager fallback would execute."""
        bucket = self._bucket(rows)
        if bucket is None:
            return rows
        # The metadata planner does not know which variant will run yet.
        return bucket if any(self.manager.has_plan((bucket, v)) for v in (True, False)) else rows

    def _bucket(self, rows):
        sizes = self.buckets
        return next((size for size in sizes if rows <= size), None)

    def get_capture_token_sizes(self):
        """Return this stage's capture sizes in its own row kind."""
        return list(self.buckets)

    def get_piecewise_graph_descriptor(self, context, kwargs):
        """Select the smallest capture bucket that fits this stage's rows."""
        return self._bucket(len(kwargs['rows']))

    def _forward(self, args, inputs, frame):
        banks = []
        start = 1
        for group in self.stack.cross_route_groups:
            stop = start + group[0].num_sources
            banks.append(inputs[start:stop])
            start = stop
        aligned = inputs[start] if self.stack.concept_routes is not None else None
        concept_rows = inputs[-1] if args['indexed'] else None
        return self.stack(inputs[0], self.routes, args['layout'], frame['gdn'], frame['mla'],
                          frame['states'], frame['blocks'], frame['workspace'], banks, aligned, concept_rows)

    @staticmethod
    def _inputs(bucket, args):
        padded = []
        for x, capacity in zip(args['inputs'], args['capacities']):
            y = x.new_zeros((capacity, *x.shape[1:]))
            y[:len(x)].copy_(x)
            padded.append(y)
        return padded

    def warmup(self, bucket, args):
        """Warm the padded shape without advancing live caches, then materialize derived weights."""
        self._forward(args, self._inputs(bucket, args), dict.fromkeys(args['frame']))
        for layer in self.stack.layers:
            attention = getattr(layer, 'attention', None)
            prefire = getattr(attention, 'prepare_key_projection', None)
            if callable(prefire):
                prefire()

    def build(self, bucket, args, bridges, stream):
        """Trace the padded stage with live cache operations at graph
        boundaries."""
        inputs = self._inputs(bucket, args)
        if stream is None and hasattr(torch, 'npu') and torch.npu.is_available():
            cur = torch.npu.current_stream()
            if cur != torch.npu.default_stream():
                stream = cur
        graph = trace_piecewise_npu_graph(lambda *xs: self._forward(args, xs, args['frame']), inputs,
                                          warmup_iterations=0, bridge_pool=bridges,
                                          frame_inputs=args['frame'], stream=stream,
                                          graph_pool=self._graph_pool)
        return PiecewiseGraphBuild(plan=graph, output=graph.output)

    def replay(self, graph, args):
        """Refresh the live input rows and replay with the current cache
        bindings."""

        def bind(static):
            if len(static) != len(args['inputs']):
                raise ValueError(f'plan holds {len(static)} inputs but the call passes '
                                 f'{len(args["inputs"])} (indexed={args["indexed"]})')
            for dst, src in zip(static, args['inputs']):
                n_src = len(src)
                dst[:n_src].copy_(src)
                if n_src < len(dst):
                    dst[n_src:].zero_()

        return graph.replay_with_input_binder(bind, frame_inputs=args['frame'])
