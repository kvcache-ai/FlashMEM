# SPDX-License-Identifier: Apache-2.0
# Adapted for FlashMEM. See serving/NOTICE.
from __future__ import annotations

import bisect
import hashlib
import logging
import os
import threading
import time
from typing import TYPE_CHECKING, List, Optional

import torch
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    EvictParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.memory_pool_host import (
    MHATokenToKVPoolHost,
    MLATokenToKVPoolHost,
)
from sglang.srt.mem_cache.radix_cache import (
    RadixCache,
    RadixKey,
)
from sglang.srt.utils import bind_to_closest_numa_node_cuda

if TYPE_CHECKING:
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.server_args import ServerArgs

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.evict_policy import (
    EvictionStrategy,
    LRUStrategy,
)

logger = logging.getLogger(__name__)
fusionrag_logger = logging.getLogger("sglang.fusionrag")


class HitCacheNode:
    def __init__(
        self,
        value: torch.Tensor,
        original_position: torch.Tensor,
        current_position: torch.Tensor,
    ):
        self.original_position: torch.Tensor = original_position
        self.current_position: torch.Tensor = current_position
        self.value: torch.Tensor = value


class ChunkNode:
    counter = 0

    def __init__(self, id: Optional[int] = None, priority: int = 0):
        self.prefix_text: str = ""
        self.text_without_prefix: str = ""
        self.cache_prefix_token_len: int = 0
        self.values: Optional[List[torch.Tensor]] = None
        self.evictable_values: Optional[List[torch.Tensor]] = None
        self.key: Optional[List[int]] = None
        self.last_access_time = time.monotonic()
        self.creation_time = time.monotonic()

        self.hit_count = 0
        # The first reference reserves the entry until its initial request completes.
        self.host_ref_counter = 1
        # Host KV indices and per-page hashes.
        self.host_value: Optional[torch.Tensor] = None
        self.hash_value: Optional[List[str]] = None
        self.priority = priority
        self.is_preprocess_cache = False
        # Distinguish preprocessed versions of the same chunk.
        self.preprocess_cache_key = ""
        self.text_without_prefix_ids: List[int] = []

        self.id = ChunkNode.counter if id is None else id
        ChunkNode.counter += 1

    @property
    def evicted(self):
        return len(self.values) == 0

    @property
    def backuped(self):
        return self.host_value is not None

    def protect_host(self):
        """Protect the host value from eviction."""
        self.host_ref_counter += 1

    def hash_key(self) -> str:
        text = f"is_preprocess_cache={self.is_preprocess_cache} text_without_prefix={self.text_without_prefix}"
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def release_host(self):
        """Release the host value, allowing it to be evicted."""
        if self.host_ref_counter > 0:
            self.host_ref_counter -= 1
        else:
            raise RuntimeError("Host reference counter is already zero.")

    def get_last_hash_value(self) -> Optional[str]:
        """Returns the hash value of the last page in this node."""
        if self.hash_value is None or len(self.hash_value) == 0:
            return None
        return self.hash_value[-1]

    def __lt__(self, other: "ChunkNode"):
        return self.last_access_time < other.last_access_time


class FusionragCache(RadixCache):
    """Host-resident document KV with per-request device copies for RoPE correction."""

    def __init__(
        self,
        params: CacheInitParams,
        server_args: ServerArgs,
        tp_rank: int,
        tp_size: int,
    ):
        if server_args.hicache_io_backend == "direct":
            if server_args.hicache_mem_layout == "page_first":
                server_args.hicache_mem_layout = "page_first_direct"
                logger.warning(
                    "Page first layout is not supported with direct IO backend, switching to page first direct layout"
                )

        if not server_args.disable_hicache_numa_detect:
            bind_to_closest_numa_node_cuda()

        self.page_size = params.page_size
        self.kv_cache = params.token_to_kv_pool_allocator.get_kvcache()

        cache_size = server_args.fusionrag_cache_size
        if cache_size == 0:
            cache_size = server_args.hicache_size

        fusionrag_logger.debug(
            "FusionRAG host cache: TP rank=%d size=%s", tp_rank, cache_size
        )

        if isinstance(self.kv_cache, MHATokenToKVPool):
            self.token_to_kv_pool_host = MHATokenToKVPoolHost(
                self.kv_cache,
                server_args.hicache_ratio,
                cache_size,
                self.page_size,
                server_args.hicache_mem_layout,
                allocator_type=server_args.hicache_storage_backend,
            )
        elif isinstance(self.kv_cache, MLATokenToKVPool):
            self.token_to_kv_pool_host = MLATokenToKVPoolHost(
                self.kv_cache,
                server_args.hicache_ratio,
                cache_size,
                self.page_size,
                server_args.hicache_mem_layout,
                allocator_type=server_args.hicache_storage_backend,
            )
        else:
            raise ValueError("FlashMEM document caching requires MHA or MLA")

        self.tp_group = params.tp_cache_group
        self.tp_world_size = torch.distributed.get_world_size(group=self.tp_group)
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.pp_rank = params.pp_rank
        self.pp_size = params.pp_size
        self.load_cache_event = threading.Event()
        self.cache_controller = HiCacheController(
            params.token_to_kv_pool_allocator,
            self.token_to_kv_pool_host,
            self.page_size,
            self.tp_group,
            load_cache_event=self.load_cache_event,
            write_policy=server_args.hicache_write_policy,
            io_backend=server_args.hicache_io_backend,
            model_name=server_args.served_model_name,
            pp_rank=self.pp_rank,
            pp_size=self.pp_size,
        )
        self.ongoing_write_through = {}
        self.ongoing_load_back = {}
        self.all_nodes: List[ChunkNode] = []
        self.key_to_nodes = {}
        self.evictable_size_ = 0
        self.protected_size_ = 0
        self.eviction_policy = "lru"
        self.eviction_strategy: EvictionStrategy = LRUStrategy()

        super().__init__(params=params)

    def reset(self):
        self.cache_controller.reset()
        self.token_to_kv_pool_host.clear()
        self.evictable_size_ = 0
        self.protected_size_ = 0
        self.ongoing_write_through.clear()
        self.ongoing_load_back.clear()
        self.all_nodes.clear()
        self.key_to_nodes.clear()

    def get_height(self, node):
        return 0

    # Write generated KV to host memory. Inference modifies the device copy only.
    def write_backup(self, node: ChunkNode, write_back=False):
        host_indices = self.cache_controller.write(
            device_indices=node.values[0],
            node_id=node.id,
        )
        if host_indices is None:
            self.evict_host(len(node.values[0]))
            host_indices = self.cache_controller.write(
                device_indices=node.values[0],
                node_id=node.id,
            )
        if host_indices is not None:
            node.host_value = host_indices
            assert len(node.host_value) > 0
            self.ongoing_write_through[node.id] = node
        else:
            raise RuntimeError("Insufficient FusionRAG host KV slots after eviction")

        return len(host_indices)

    def writing_check(self, write_back=False):
        if write_back:
            # Drain all pending writes before returning.
            while len(self.ongoing_write_through) > 0:
                for _, finish_event, ack_list in self.cache_controller.ack_write_queue:
                    finish_event.synchronize()
                    for ack_id in ack_list:
                        del self.ongoing_write_through[ack_id]
                self.cache_controller.ack_write_queue.clear()
                assert len(self.ongoing_write_through) == 0
            return

        # All ranks track the same writes, so an empty queue needs no collective.
        if len(self.ongoing_write_through) == 0:
            return

        finish_count = 0
        for _, finish_event, ack_list in self.cache_controller.ack_write_queue:
            if not finish_event.query():
                break
            finish_count += 1
        queue_size = torch.tensor(finish_count, dtype=torch.int, device="cpu")
        if self.tp_world_size > 1:
            # Retire only the writes that every tensor-parallel rank has completed.
            torch.distributed.all_reduce(
                queue_size,
                op=torch.distributed.ReduceOp.MIN,
                group=self.tp_group,
            )

        finish_count = int(queue_size.item())
        while finish_count > 0:
            _, finish_event, ack_list = self.cache_controller.ack_write_queue.pop(0)
            finish_event.synchronize()
            for ack_id in ack_list:
                self.ongoing_write_through.pop(ack_id)
            finish_count -= 1

    def loading_check(self):
        finish_count = 0
        for _, finish_event, ack_list in self.cache_controller.ack_load_queue:
            if not finish_event.query():
                break
            finish_count += 1

        # Batch execution already synchronizes the ranks for loads.
        del self.cache_controller.ack_load_queue[:finish_count]

    def evictable_size(self):
        return self.evictable_size_

    def evict(self, params: EvictParams):
        raise RuntimeError("Device KV must be evicted through the prefix cache")

    def host_cache_stats(self):
        pool = self.cache_controller.mem_pool_host
        free_tokens = pool.available_size()
        evictable_nodes = evictable_tokens = locked_nodes = locked_tokens = 0
        for node in self.all_nodes:
            if node.host_value is None:
                continue
            if node.host_ref_counter == 0:
                evictable_nodes += 1
                evictable_tokens += len(node.host_value)
            else:
                locked_nodes += 1
                locked_tokens += len(node.host_value)
        return {
            "capacity_tokens": pool.size,
            "free_tokens": free_tokens,
            "used_tokens": pool.size - free_tokens,
            "evictable_tokens": evictable_tokens,
            "locked_tokens": locked_tokens,
            "total_nodes": len(self.all_nodes),
            "evictable_nodes": evictable_nodes,
            "locked_nodes": locked_nodes,
            "bytes_per_token": pool.size_per_token,
        }

    def evict_host(self, num_tokens: Optional[int] = None):
        """
        Evict host cache nodes with host_ref_counter == 0,
        preferring nodes with the lowest hit_count. With no limit, evict all eligible nodes.
        """
        fusionrag_logger.debug("FusionRAG host eviction token budget: %s", num_tokens)
        pool = self.cache_controller.mem_pool_host
        free_before = pool.available_size()
        nodes_before = len(self.all_nodes)
        tokens_freed = 0

        evictable_nodes = [
            node
            for node in self.all_nodes
            if node.host_ref_counter == 0 and node.host_value is not None
        ]
        evictable_nodes.sort(key=lambda node: node.hit_count)

        for node in evictable_nodes:
            if num_tokens is not None and tokens_freed >= num_tokens:
                break

            self.cache_controller.mem_pool_host.free(node.host_value)
            tokens_freed += len(node.host_value)

            # A different node may already own this key.
            key = node.hash_key()
            if self.key_to_nodes.get(key) is node:
                del self.key_to_nodes[key]
            self.all_nodes.remove(node)
        free_after = pool.available_size()
        if num_tokens is not None and free_after < num_tokens:
            logger.warning(
                "Insufficient FusionRAG host KV slots after eviction: "
                "requested_tokens=%d capacity_tokens=%d free_before=%d "
                "free_after=%d evicted_tokens=%d nodes_before=%d "
                "evictable_nodes_before=%d nodes_after=%d",
                num_tokens,
                pool.size,
                free_before,
                free_after,
                tokens_freed,
                nodes_before,
                len(evictable_nodes),
                len(self.all_nodes),
            )
        fusionrag_logger.debug("Evicted %s FusionRAG host tokens", tokens_freed)

        return tokens_freed

    def load_back(
        self,
        nodes_to_load: List[ChunkNode],
        hicache: BasePrefixCache,
        prefix_cache_ids_len: int,
        mem_quota: Optional[int] = None,
    ) -> tuple[torch.Tensor, list[HitCacheNode]]:

        start_time = time.perf_counter()
        host_indices = torch.cat([n.host_value for n in nodes_to_load])
        last_hit_node = nodes_to_load[-1]

        device_indices = self.cache_controller.load(
            host_indices=host_indices, node_id=last_hit_node.id
        )
        if device_indices is None:
            fusionrag_logger.debug(
                "Chunk load needs %d device slots", len(host_indices)
            )
            if hicache is not None:
                hicache.evict(EvictParams(num_tokens=len(host_indices)))
                device_indices = self.cache_controller.load(
                    host_indices=host_indices, node_id=last_hit_node.id
                )
        if device_indices is None:
            raise RuntimeError("Insufficient device memory to load document KV")
        self.ongoing_load_back[last_hit_node.id] = last_hit_node
        offset = 0
        all_values = []
        # Transfer both position maps once. Preserve per-node views for eviction.
        packed_positions = os.environ.get("FLASHMEM_FAST_PREFILL") == "1"
        if packed_positions:
            original_positions = torch.tensor(
                [
                    i
                    for n in nodes_to_load
                    for i in range(
                        n.cache_prefix_token_len,
                        n.cache_prefix_token_len + len(n.host_value),
                    )
                ],
                device=device_indices.device,
                dtype=torch.int64,
            )
            current_positions = torch.arange(
                prefix_cache_ids_len,
                prefix_cache_ids_len + len(device_indices),
                device=device_indices.device,
                dtype=torch.int64,
            )
        for node in nodes_to_load:
            device_hit_index = device_indices[offset : offset + len(node.host_value)]
            node.values.append(device_hit_index)
            stop = offset + len(node.host_value)
            if packed_positions:
                current = current_positions[offset:stop]
                original = original_positions[offset:stop]
            else:
                current = torch.arange(
                    prefix_cache_ids_len + offset, prefix_cache_ids_len + stop
                ).to(device_hit_index.device)
                original = torch.arange(
                    node.cache_prefix_token_len,
                    node.cache_prefix_token_len + len(node.host_value),
                ).to(device_hit_index.device)
            all_values.append(HitCacheNode(device_hit_index, original, current))
            offset += len(node.host_value)

        if self.metrics_collector is not None:
            self.metrics_collector.observe_load_back_duration(
                time.perf_counter() - start_time
            )
            self.metrics_collector.increment_load_back_num_tokens(len(device_indices))

        return device_indices, all_values

    def init_load_back_chunk(
        self,
        all_hit_nodes: List[ChunkNode],
        hicache: BasePrefixCache,
        prefix_cache_ids_len: int,
    ):
        loading_values, values_list = self.load_back(
            all_hit_nodes, hicache, prefix_cache_ids_len
        )
        return loading_values, values_list

    def match_prefix(self, params: MatchPrefixParams):
        all_hit_chunk_nodes = []
        host_hit_length = 0
        if params.key.is_kv_gen:
            for node in self.all_nodes:
                if node.is_preprocess_cache == params.key.is_preprocess_kv_gen:
                    if node.is_preprocess_cache:
                        if node.preprocess_cache_key != params.key.preprocess_cache_key:
                            continue
                    prefix_text = params.key.prefix_prompt_text
                    text_without_prefix = params.key.origin_input_text[
                        len(prefix_text) :
                    ]
                    if text_without_prefix == node.text_without_prefix:
                        # Reserve the matched host entry for this request.
                        node.host_ref_counter += 1
                        return MatchResult(
                            device_indices=torch.empty(
                                (0,),
                                dtype=torch.int64,
                                device=self.device,
                            ),
                            all_hit_chunk_nodes=all_hit_chunk_nodes,
                            host_hit_length=host_hit_length,
                            last_host_node=None,
                            last_device_node=None,
                            no_need_to_run=True,
                        )

        input_text = params.key.prefix_prompt_text
        last_round_found = True
        match_idx = 0
        preprocess_cache_key_list = params.key.preprocess_cache_key_list
        cache_is_preprocess_list = params.key.cache_is_preprocess_list
        if cache_is_preprocess_list is None:
            use_preprocess_kv_cache = params.key.use_preprocess_kv_cache
        else:
            use_preprocess_kv_cache = cache_is_preprocess_list[match_idx]
        if use_preprocess_kv_cache or params.key.prefix_prompt_list in [
            [],
            None,
        ]:  # Fall back to string matching when prefix_prompt_list is empty.
            while len(input_text) > 0 and last_round_found:
                last_round_found = False
                for node in self.all_nodes:
                    if node.is_preprocess_cache == use_preprocess_kv_cache:
                        # The "skip" marker accepts any preprocessed version of a chunk.
                        if use_preprocess_kv_cache:
                            if (
                                preprocess_cache_key_list is not None
                                and preprocess_cache_key_list[match_idx] != "skip"
                            ):
                                if (
                                    node.preprocess_cache_key
                                    != params.key.preprocess_cache_key_list[match_idx]
                                ):
                                    continue
                        if len(node.text_without_prefix) > 5 and input_text.startswith(
                            node.text_without_prefix
                        ):
                            host_hit_length += len(node.host_value)
                            all_hit_chunk_nodes.append(node)
                            # Reserve entries before cache creation can evict them.
                            node.hit_count += 1
                            input_text = input_text[len(node.text_without_prefix) :]
                            last_round_found = True
                            break
                match_idx += 1
        else:
            for prefix_text_ in params.key.prefix_prompt_list:
                text = f"is_preprocess_cache={use_preprocess_kv_cache} text_without_prefix={prefix_text_}"
                hash_key = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if hash_key in self.key_to_nodes:
                    node = self.key_to_nodes[hash_key]
                    host_hit_length += len(node.host_value)
                    all_hit_chunk_nodes.append(node)
                    node.hit_count += 1
                else:
                    break

        return MatchResult(
            device_indices=torch.empty(
                (0,),
                dtype=torch.int64,
                device=self.device,
            ),
            all_hit_chunk_nodes=all_hit_chunk_nodes,
            host_hit_length=host_hit_length,
            last_host_node=None,
            last_device_node=None,
            no_need_to_run=False,
        )

    def insert(
        self,
        key: RadixKey,
        value=None,
        chunked: bool = False,
        priority: int | None = None,
        is_kv_gen: bool = False,
        kv_gen_prefix_len: int = 0,
        is_preprocess_cache: bool = False,
        preprocess_cache_key: str = "",
        text_without_prefix_ids: List[int] = None,
    ):
        if is_kv_gen:
            node = ChunkNode()
            # Store only the chunk beyond the prefix.
            node.text_without_prefix = key.origin_input_text[
                len(key.prefix_prompt_text) :
            ]
            node.prefix_text = key.prefix_prompt_text
            node.values = [value]
            node.priority = priority
            node.cache_prefix_token_len = kv_gen_prefix_len
            node.is_preprocess_cache = is_preprocess_cache
            node.preprocess_cache_key = preprocess_cache_key
            target_len = len(node.text_without_prefix)
            pos = bisect.bisect_left(
                self.all_nodes, -target_len, key=lambda n: -len(n.text_without_prefix)
            )
            self.all_nodes.insert(pos, node)
            # Copy the data back to host memory.
            self.write_backup(node)
            self.key_to_nodes[node.hash_key()] = node
            # Release the GPU copy.
            node.values = []

    def check_hicache_events(self):
        self.writing_check()
        self.loading_check()

    def ready_to_load_host_cache(self, timing_events=None) -> int:
        """Start loading KV and return the consumer index for the scheduler."""
        return self.cache_controller.start_loading(timing_events)

    def cache_unfinished_req(self, req: Req, chunked=False):
        # A partial prefill cannot publish an independent document.
        return

    def cache_finished_req(self, req: Req, is_insert: bool = True) -> None:
        if req.no_need_to_run:
            return
        if req.is_kv_gen:
            token_ids = req.origin_input_ids
            kv_indices = self.req_to_token_pool.req_to_token[
                req.req_pool_idx, : len(token_ids)
            ]
            radix_key = RadixKey(
                token_ids=token_ids,
                origin_input_text=req.origin_input_text,
                prefix_prompt_text=req.prefix_prompt,
            )
            values = kv_indices.to(dtype=torch.int64, copy=True)

            kv_prefix_len = req.kv_gen_prefix_len
            text_without_prefix_ids = req.origin_input_ids[kv_prefix_len:]
            assert len(text_without_prefix_ids) == len(values) - kv_prefix_len
            self.insert(
                radix_key,
                values[kv_prefix_len:],  # Store only the chunk beyond the prefix.
                priority=0,
                is_kv_gen=True,
                kv_gen_prefix_len=kv_prefix_len,
                is_preprocess_cache=req.save_preprocess_cache,
                preprocess_cache_key=req.preprocess_cache_key,
                text_without_prefix_ids=text_without_prefix_ids,
            )
            # Wait for the asynchronous GPU-to-host backup before freeing source slots.
            self.writing_check(write_back=True)

            # FusionRAG finalizes KV generation here. HiCache handles the other requests.
            kv_committed_len = req.pop_committed_kv_cache()
            token_ids = (req.origin_input_ids + req.output_ids)[:kv_committed_len]
            kv_indices = self.req_to_token_pool.req_to_token[
                req.req_pool_idx, : len(token_ids)
            ]
            if req.kv_gen_use_radix_prefix:
                self.cache_controller.mem_pool_device_allocator.free(
                    kv_indices[kv_prefix_len:]
                )  # Keep the prefix slots owned by RadixCache.
            else:
                self.cache_controller.mem_pool_device_allocator.free(kv_indices)

        for node_idx, node in enumerate(req.hit_chunk_nodes):
            value_to_remove = req.hit_chunk_values[node_idx].value
            # KV generation keeps its system prefix reserved.
            if not req.is_kv_gen:
                if node.host_ref_counter > 0:
                    node.host_ref_counter -= 1
            try:
                for value_idx, value in enumerate(node.values):
                    if value is value_to_remove or torch.equal(
                        value, value_to_remove
                    ):
                        del node.values[value_idx]
                        break
            except Exception as E:
                fusionrag_logger.warning(
                    "Could not remove finished chunk device indices (%s)",
                    type(E).__name__,
                )

        if req.clear_cache:
            self.evict_host()
