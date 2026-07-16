# Copyright 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 The TransferQueue Team
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MooncakeStore client with a persistent pre-registered slab pool.

Why: RDMA memory registration costs ~120 ms/GB plus ~2 ms fixed per call.
The original client registered/unregistered caller buffers on EVERY put/get,
which measured as 92-98% of total operation time (raw RDMA loopback:
per-op 1.5-4.4 GB/s vs pooled 91-126 GB/s on H20D nodes, 8x200MB / 64x4MB
batches). This version registers a few large slabs once and stages data
through them; oversized batches fall back to the legacy per-op path. Its
opt-in zero-copy GET mode returns views into exclusively leased slabs; callers
must release the returned handle after consuming those views.
"""

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any, cast

import torch
from torch import Tensor

from transfer_queue.storage.clients.base import StorageClientFactory, StorageKVClient
from transfer_queue.utils import serial_utils
from transfer_queue.utils.logging_utils import get_logger
from transfer_queue.utils.tensor_utils import allocate_empty_tensors, get_nbytes, merge_contiguous_memory

logger = get_logger(__name__)

MOONCAKE_STORE_IMPORTED: bool = True
try:
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig

except ImportError:
    MOONCAKE_STORE_IMPORTED = False

BATCH_SIZE_LIMIT: int = 400
MAX_BATCH_WORKER_THREADS = 4
MAX_SERIAL_WORKER_THREADS = 4
MAX_RETRIES = 15  # tolerate transient network errors (~45s window)
RETRY_DELAY_SECONDS = 1.0

# Slab pool defaults (overridable via backend config keys pool_slab_mb / pool_slabs / pool_enable)
POOL_SLAB_MB_DEFAULT = 1024
POOL_SLABS_DEFAULT = 8
POOL_BORROW_TIMEOUT_S = 30.0


class _RegisteredSlabPool:
    """A small pool of large, permanently registered host buffers.

    Threads borrow one slab at a time (exclusive), stage their chunk through
    it (copy-in for put / receive-into for get), and give it back. Borrowing
    blocks until a slab is free; on timeout the caller falls back to the
    legacy per-op registration path, so the pool can never deadlock progress.
    """

    def __init__(self, store, slab_bytes: int, num_slabs: int):
        self._store = store
        self.slab_bytes = slab_bytes
        self._lock = threading.Lock()
        self._available = threading.Condition(self._lock)
        self._free: list[Tensor] = []
        self._all: list[Tensor] = []
        for _ in range(num_slabs):
            slab = torch.empty(slab_bytes, dtype=torch.uint8)
            ret = store.register_buffer(slab.data_ptr(), slab_bytes)
            if ret != 0:
                logger.warning(f"slab register_buffer failed (ret={ret}); pool degraded")
                continue
            self._free.append(slab)
            self._all.append(slab)
        logger.info(f"MooncakeStore slab pool ready: {len(self._all)} x {slab_bytes >> 20} MB (registered once)")

    @property
    def usable(self) -> bool:
        return len(self._all) > 0

    @property
    def num_slabs(self) -> int:
        return len(self._all)

    def borrow(self, timeout: float = POOL_BORROW_TIMEOUT_S) -> Tensor | None:
        with self._available:
            deadline = time.monotonic() + timeout
            while not self._free:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._all:
                    return None
                self._available.wait(remaining)
            return self._free.pop()

    def borrow_many_nowait(self, count: int) -> list[Tensor] | None:
        """Atomically lease ``count`` slabs, or return ``None`` without waiting."""
        if count < 0:
            raise ValueError("count must be non-negative")
        with self._available:
            if count > len(self._free):
                return None
            return [self._free.pop() for _ in range(count)]

    def give_back(self, slab: Tensor) -> None:
        with self._available:
            self._free.append(slab)
            self._available.notify()

    def close(self) -> None:
        with self._lock:
            for slab in self._all:
                try:
                    self._store.unregister_buffer(slab.data_ptr())
                except Exception:  # noqa: BLE001
                    pass
            self._all.clear()
            self._free.clear()


class ZeroCopyGetHandle:
    """Owns registered slabs backing one live zero-copy GET result.

    ``release`` is thread-safe and idempotent. The handle deliberately has no
    finalizer: automatically releasing it when the wrapper is collected would
    be unsafe if a caller retained one of the tensor views.
    """

    def __init__(self, owner: "MooncakeStoreClient"):
        self._owner = owner
        self._lock = threading.Lock()
        self._leases: list[tuple[_RegisteredSlabPool, Tensor]] = []
        self._released = False

    @property
    def released(self) -> bool:
        with self._lock:
            return self._released

    @property
    def num_slabs(self) -> int:
        with self._lock:
            return len(self._leases)

    def _hold(self, pool: _RegisteredSlabPool, slab: Tensor) -> None:
        with self._lock:
            if self._released:
                raise RuntimeError("cannot add a slab to an already released zero-copy handle")
            self._leases.append((pool, slab))

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
            leases, self._leases = self._leases, []
        for pool, slab in leases:
            pool.give_back(slab)


class ZeroCopyGetResult(list[Any]):
    """List-compatible zero-copy GET result with explicit slab ownership.

    Tensor values (and tensors nested in decoded values) may alias registered
    pool memory. They are valid only until ``release()`` is called. Use the
    object as a context manager or call ``._tq_release()`` in integration code.
    """

    def __init__(self, values: list[Any], handle: ZeroCopyGetHandle):
        super().__init__(values)
        self.handle = handle

    @property
    def _tq_release(self):
        return self.release

    def release(self) -> None:
        self.handle.release()

    def __enter__(self) -> "ZeroCopyGetResult":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.release()


def _chunk_by_capacity(sizes: list[int], capacity: int) -> tuple[list[tuple[int, int]], list[int]]:
    """Split indices [0..n) into contiguous chunks whose byte sum fits capacity.

    Returns (chunks, oversized) where chunks are (start, end) half-open ranges
    covering all items with size <= capacity, and oversized lists indices of
    single items larger than the whole slab (these use the legacy path).
    """
    chunks: list[tuple[int, int]] = []
    oversized: list[int] = []
    start = None
    acc = 0
    for i, s in enumerate(sizes):
        if s > capacity:
            if start is not None:
                chunks.append((start, i))
                start = None
                acc = 0
            oversized.append(i)
            continue
        if start is None:
            start = i
            acc = s
        elif acc + s <= capacity:
            acc += s
        else:
            chunks.append((start, i))
            start = i
            acc = s
    if start is not None:
        chunks.append((start, len(sizes)))
    return chunks, oversized


def _chunk_by_aligned_capacity(
    sizes: list[int], alignments: list[int], capacity: int
) -> tuple[list[tuple[int, int]], list[int]]:
    """Capacity chunks accounting for dtype alignment padding within a slab."""
    chunks: list[tuple[int, int]] = []
    oversized: list[int] = []
    start = None
    offset = 0
    for i, (size, alignment) in enumerate(zip(sizes, alignments, strict=True)):
        if size > capacity:
            if start is not None:
                chunks.append((start, i))
                start = None
                offset = 0
            oversized.append(i)
            continue
        aligned_offset = (offset + alignment - 1) // alignment * alignment
        if start is not None and aligned_offset + size > capacity:
            chunks.append((start, i))
            start = i
            offset = size
        else:
            if start is None:
                start = i
                aligned_offset = 0
            offset = aligned_offset + size
    if start is not None:
        chunks.append((start, len(sizes)))
    return chunks, oversized


def _split_chunks_for_parallelism(
    chunks: list[tuple[int, int]], sizes: list[int], max_chunks: int
) -> list[tuple[int, int]]:
    """Split large multi-key chunks at byte-balanced key boundaries."""
    chunks = list(chunks)
    while len(chunks) < max_chunks:
        split_candidates = [
            (sum(sizes[start:end]), i) for i, (start, end) in enumerate(chunks) if end - start > 1
        ]
        if not split_candidates:
            break
        _, chunk_index = max(split_candidates)
        start, end = chunks[chunk_index]
        total = sum(sizes[start:end])
        prefix = 0
        split = start + 1
        best_delta = total
        for candidate in range(start + 1, end):
            prefix += sizes[candidate - 1]
            delta = abs(total - 2 * prefix)
            if delta < best_delta:
                best_delta = delta
                split = candidate
        chunks[chunk_index : chunk_index + 1] = [(start, split), (split, end)]
    return chunks


@StorageClientFactory.register("MooncakeStoreClient")
class MooncakeStoreClient(StorageKVClient):
    """
    Storage client for MooncakeStore.
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        if not MOONCAKE_STORE_IMPORTED:
            raise ImportError("Mooncake Store not installed. Please install via: pip install mooncake-transfer-engine")

        # Required: Address of local host
        self.local_hostname = config.get("local_hostname", "")
        # Required: Address of the HTTP metadata server (e.g., "localhost:8080")
        self.metadata_server = config.get("metadata_server", None)
        # Required: Address of the master server RPC endpoint (e.g., "localhost:8081")
        self.master_server_address = config.get("master_server_address")

        self.global_segment_size = int(config.get("global_segment_size", 4096 * 1024 * 1024))
        self.local_buffer_size = int(config.get("local_buffer_size", 1024 * 1024 * 1024))
        self.protocol = config.get("protocol", "tcp")
        self.device_name = config.get("device_name", "")
        if self.device_name is None:
            self.device_name = ""

        if self.local_hostname is None or self.local_hostname == "":
            from transfer_queue.utils.zmq_utils import get_node_ip_address

            ip = get_node_ip_address()
            logger.info(f"Try to use Ray IP ({ip}) as local hostname for MooncakeStore.")
            self.local_hostname = ip

        if self.metadata_server is None or not isinstance(self.metadata_server, str):
            raise ValueError("Missing or invalid 'metadata_server' in config")
        if self.master_server_address is None or not isinstance(self.master_server_address, str):
            raise ValueError("Missing or invalid 'master_server_address' in config")

        if not self.metadata_server.startswith("http://") and not self.metadata_server.startswith("etcd://"):
            self.metadata_server = f"http://{self.metadata_server}"
        if not self.metadata_server.startswith("etcd://") and not self.metadata_server.endswith("/metadata"):
            self.metadata_server = self.metadata_server + "/metadata"

        self.replica_config = ReplicateConfig()
        self.replica_config.with_hard_pin = True

        self._store = MooncakeDistributedStore()
        ret = self._store.setup(
            self.local_hostname,
            self.metadata_server,
            self.global_segment_size,
            self.local_buffer_size,
            self.protocol,
            self.device_name,
            self.master_server_address,
        )
        if ret != 0:
            raise RuntimeError(f"Mooncake store setup failed with error code: {ret}")

        # ---- persistent registered slab pool (the register-tax fix) ----
        pool_enable = bool(config.get("pool_enable", True))
        slab_mb = int(config.get("pool_slab_mb", POOL_SLAB_MB_DEFAULT))
        num_slabs = int(config.get("pool_slabs", POOL_SLABS_DEFAULT))
        self._zero_copy_get = bool(config.get("zero_copy", False))
        self._pool_borrow_timeout_s = float(config.get("pool_borrow_timeout_s", POOL_BORROW_TIMEOUT_S))
        if self._pool_borrow_timeout_s < 0:
            raise ValueError("pool_borrow_timeout_s must be non-negative")
        self._pool: _RegisteredSlabPool | None = None
        if pool_enable:
            try:
                self._pool = _RegisteredSlabPool(self._store, slab_mb * 1024 * 1024, num_slabs)
                if not self._pool.usable:
                    self._pool = None
            except Exception as e:  # noqa: BLE001
                logger.warning(f"slab pool init failed ({e}); falling back to per-op registration")
                self._pool = None
        # The known mooncake concurrency issue is concurrent register/unregister
        # (races -> leaked regions -> addr nullptr). The pool removes hot-path
        # registration entirely; the residual fallback path serializes calls.
        self._reg_lock = threading.Lock()

    # ------------------------------------------------------------------ put

    def put(self, keys: list[str], values: list[Any]) -> list[dict | None]:
        """Stores multiple key-value pairs to MooncakeStore.

        Args:
            keys (List[str]): List of unique string identifiers.
            values (List[Any]): List of values to store (tensors, scalars, dicts, etc.).

        Returns:
            Per-key metadata aligned with ``keys``. Tensor entries are ``None``;
            non-tensor entries carry ``{"packed_size": int}`` so the get-side
            can pre-allocate the receive buffer.
        """

        if not isinstance(keys, list) or not isinstance(values, list):
            raise ValueError("keys and values must be lists")
        if len(keys) != len(values):
            raise ValueError("Number of keys must match number of values")

        tensor_keys = []
        tensor_values = []
        non_tensor_keys = []
        non_tensor_values = []

        for key, value in zip(keys, values, strict=True):
            if isinstance(value, torch.Tensor):
                tensor_keys.append(key)
                tensor_values.append(value)
            else:
                non_tensor_keys.append(key)
                non_tensor_values.append(value)

        tensor_futures: list[Future[None]] = []
        bytes_futures: list[Future[list[int]]] = []
        with ThreadPoolExecutor(max_workers=MAX_BATCH_WORKER_THREADS) as executor:
            for i in range(0, len(tensor_keys), BATCH_SIZE_LIMIT):
                batch_keys = tensor_keys[i : i + BATCH_SIZE_LIMIT]
                batch_tensors = tensor_values[i : i + BATCH_SIZE_LIMIT]
                tensor_futures.append(executor.submit(self._put_tensors_thread_worker, batch_keys, batch_tensors))

            for i in range(0, len(non_tensor_keys), BATCH_SIZE_LIMIT):
                batch_keys = non_tensor_keys[i : i + BATCH_SIZE_LIMIT]
                batch_values = non_tensor_values[i : i + BATCH_SIZE_LIMIT]
                bytes_futures.append(executor.submit(self._put_bytes_thread_worker, batch_keys, batch_values))

            packed_sizes: list[int] = []
            for bf in bytes_futures:
                packed_sizes.extend(bf.result())

            for tf in tensor_futures:
                tf.result()

        sizes_iter = iter(packed_sizes)
        custom_backend_meta: list[dict | None] = [
            {"packed_size": next(sizes_iter)} if not isinstance(value, torch.Tensor) else None for value in values
        ]

        return custom_backend_meta

    def _put_tensors_thread_worker(self, batch_keys: list[str], batch_tensors: list[Tensor]) -> None:
        """Put a batch of tensors, staging through a registered slab when possible."""

        sizes = [t.nbytes for t in batch_tensors]
        slab = self._pool.borrow() if self._pool is not None else None
        if slab is None:
            self._put_tensors_legacy(batch_keys, batch_tensors)
            return

        try:
            chunks, oversized = _chunk_by_capacity(sizes, self._pool.slab_bytes)
            for start, end in chunks:
                ptrs: list[int] = []
                offset = 0
                for t in batch_tensors[start:end]:
                    n = t.nbytes
                    if n > 0:
                        view = slab.narrow(0, offset, n)
                        src = t.contiguous()
                        # reinterpret as bytes; works for dense tensors on cpu/cuda
                        view.copy_(src.view(-1).view(torch.uint8), non_blocking=False)
                    ptrs.append(slab.data_ptr() + offset)
                    offset += n
                self._batch_upsert_with_retry(batch_keys[start:end], ptrs, sizes[start:end])
            if oversized:
                self._put_tensors_legacy(
                    [batch_keys[i] for i in oversized], [batch_tensors[i] for i in oversized]
                )
        finally:
            self._pool.give_back(slab)

    def _put_tensors_legacy(self, batch_keys: list[str], batch_tensors: list[Tensor]) -> None:
        """Legacy path: register caller buffers per operation (slow, always correct)."""
        batch_ptrs, batch_sizes, _contiguous_tensors = self._preprocess_tensors_for_put(batch_tensors)
        batch_ptr_reduced, batch_sizes_reduced = merge_contiguous_memory(batch_ptrs, batch_sizes)
        with self._reg_lock:
            self._register_all_buffers(batch_ptr_reduced, batch_sizes_reduced)
        try:
            self._batch_upsert_with_retry(batch_keys, batch_ptrs, batch_sizes)
        finally:
            with self._reg_lock:
                self._unregister_all_buffers(batch_ptr_reduced)

    def _put_bytes_thread_worker(self, batch_keys: list[str], batch_values: list[Any]) -> list[int]:
        """Put a batch of non-tensors: serialize directly into a registered slab when it fits."""

        slab = self._pool.borrow() if self._pool is not None else None
        pool_used = False
        region_ptrs: list[int] = []
        region_sizes: list[int] = []

        def alloc(sizes: list[int]) -> list[Tensor]:
            nonlocal pool_used, region_ptrs, region_sizes
            total = sum(sizes)
            if slab is not None and total <= self._pool.slab_bytes:
                pool_used = True
                buffers = []
                offset = 0
                for s in sizes:
                    buffers.append(slab.narrow(0, offset, max(s, 1))[:s])
                    offset += s
                return buffers
            dtypes = [torch.uint8] * len(sizes)
            shapes = [(s,) for s in sizes]
            buffers, _, region_ptrs, region_sizes = allocate_empty_tensors(dtypes, shapes)
            return buffers

        try:
            buffers, batch_sizes = serial_utils.batch_encode_into(
                batch_values, alloc, num_workers=MAX_SERIAL_WORKER_THREADS
            )
            batch_ptrs = [cast(Tensor, b).data_ptr() for b in buffers]

            if pool_used:
                self._batch_upsert_with_retry(batch_keys, batch_ptrs, batch_sizes)
            else:
                with self._reg_lock:
                    self._register_all_buffers(region_ptrs, region_sizes)
                try:
                    self._batch_upsert_with_retry(batch_keys, batch_ptrs, batch_sizes)
                finally:
                    with self._reg_lock:
                        self._unregister_all_buffers(region_ptrs)
            return batch_sizes
        finally:
            if slab is not None:
                self._pool.give_back(slab)

    # ------------------------------------------------------------------ get

    def get(
        self,
        keys: list[str],
        shapes: list[Any] | None = None,
        dtypes: list[Any] | None = None,
        custom_backend_meta: list[dict | None] | None = None,
        zero_copy: bool | None = None,
    ) -> list[Any] | ZeroCopyGetResult:
        """Get multiple key-value pairs from MooncakeStore.

        Zero-copy mode is opt-in, either per call with ``zero_copy=True`` or
        through the backend ``zero_copy: true`` config. It returns a
        :class:`ZeroCopyGetResult`; values backed by its registered slabs are
        valid only until ``result.release()`` / ``result._tq_release()``. The
        default copy mode returns a normal list with unrestricted lifetime.

        A zero-copy request reserves every slab it will need atomically before
        starting I/O. If the whole request cannot be backed by currently free
        slabs, it falls back immediately to fresh owned output buffers. The
        result still has one handle, and releasing it is always safe.
        """

        if shapes is None or dtypes is None:
            raise ValueError("MooncakeStoreClient needs shapes and dtypes for zero-copy transfer.")
        if not (len(keys) == len(shapes) == len(dtypes)):
            raise ValueError("Lengths of keys, shapes, dtypes must match")

        tensor_indices: list[int] = []
        tensor_keys: list[str] = []
        tensor_shapes: list[Any] = []
        tensor_dtypes: list[Any] = []
        non_tensor_indices: list[int] = []
        non_tensor_keys: list[str] = []
        non_tensor_packed_sizes: list[int] = []

        for i, dtype in enumerate(dtypes):
            if dtype is not None:
                tensor_indices.append(i)
                tensor_keys.append(keys[i])
                tensor_shapes.append(shapes[i])
                tensor_dtypes.append(dtype)
            else:
                non_tensor_indices.append(i)
                non_tensor_keys.append(keys[i])

        if non_tensor_indices and (custom_backend_meta is None or len(custom_backend_meta) != len(keys)):
            raise ValueError("custom_backend_meta with per-key packed_size is required when any dtype is None.")

        if non_tensor_indices:
            assert custom_backend_meta is not None
            for j in non_tensor_indices:
                meta = custom_backend_meta[j]
                assert meta is not None
                non_tensor_packed_sizes.append(meta["packed_size"])

        use_zero_copy = self._zero_copy_get if zero_copy is None else zero_copy
        results = [None] * len(keys)
        handle = ZeroCopyGetHandle(self) if use_zero_copy else None

        # A zero-copy result must retain its slabs until the caller releases
        # it. Plan the entire request globally and reserve all required slabs
        # in one atomic operation. The old per-400-key workers each split again
        # to pool.num_slabs and retained their successful leases, allowing one
        # GET to consume the pool and then wait on its own leases for 30 s.
        if use_zero_copy and self._pool is not None:
            pool = self._pool
            tensor_nbytes = get_nbytes(tensor_dtypes, tensor_shapes)
            alignments = [torch.empty(0, dtype=dtype).element_size() for dtype in tensor_dtypes]
            tensor_chunks, tensor_oversized = _chunk_by_aligned_capacity(
                tensor_nbytes, alignments, pool.slab_bytes
            )
            bytes_chunks, bytes_oversized = _chunk_by_capacity(non_tensor_packed_sizes, pool.slab_bytes)

            minimum_slabs = len(tensor_chunks) + len(bytes_chunks)
            if not tensor_oversized and not bytes_oversized and minimum_slabs <= pool.num_slabs:
                # Use otherwise-idle slabs for transfer parallelism, but only
                # once for the whole GET (never once per outer batch).
                tensor_budget = pool.num_slabs - len(bytes_chunks)
                tensor_chunks = _split_chunks_for_parallelism(
                    tensor_chunks, tensor_nbytes, tensor_budget
                )
                bytes_budget = pool.num_slabs - len(tensor_chunks)
                bytes_chunks = _split_chunks_for_parallelism(
                    bytes_chunks, non_tensor_packed_sizes, bytes_budget
                )
                slab_count = len(tensor_chunks) + len(bytes_chunks)
                slabs = pool.borrow_many_nowait(slab_count)
                if slabs is not None:
                    assert handle is not None
                    for slab in slabs:
                        handle._hold(pool, slab)
                    tensor_slabs = slabs[: len(tensor_chunks)]
                    bytes_slabs = slabs[len(tensor_chunks) :]
                    try:
                        if tensor_keys:
                            retrieved_values, batch_indexes = self._get_tensors_zero_copy_thread_worker(
                                tensor_keys,
                                tensor_shapes,
                                tensor_dtypes,
                                tensor_indices,
                                tensor_chunks,
                                tensor_slabs,
                            )
                            for idx, val in zip(batch_indexes, retrieved_values, strict=True):
                                results[idx] = val
                        if non_tensor_keys:
                            retrieved_values, batch_indexes = self._get_bytes_zero_copy_thread_worker(
                                non_tensor_keys,
                                non_tensor_packed_sizes,
                                non_tensor_indices,
                                bytes_chunks,
                                bytes_slabs,
                            )
                            for idx, val in zip(batch_indexes, retrieved_values, strict=True):
                                results[idx] = val
                    except BaseException:
                        handle.release()
                        raise
                    return ZeroCopyGetResult(results, handle)

            logger.warning(
                "zero-copy GET cannot reserve enough slabs for the whole request; "
                "falling back immediately to owned output buffers"
            )

        futures = []
        try:
            with ThreadPoolExecutor(max_workers=MAX_BATCH_WORKER_THREADS) as executor:
                for i in range(0, len(tensor_indices), BATCH_SIZE_LIMIT):
                    batch_keys = tensor_keys[i : i + BATCH_SIZE_LIMIT]
                    batch_shapes = tensor_shapes[i : i + BATCH_SIZE_LIMIT]
                    batch_dtypes = tensor_dtypes[i : i + BATCH_SIZE_LIMIT]
                    batch_indexes = tensor_indices[i : i + BATCH_SIZE_LIMIT]
                    if use_zero_copy:
                        # No partial zero-copy fallback: fresh buffers have
                        # independent lifetime and never wait for pool leases.
                        futures.append(
                            executor.submit(
                                self._get_tensors_legacy,
                                batch_keys,
                                batch_shapes,
                                batch_dtypes,
                                batch_indexes,
                            )
                        )
                    else:
                        futures.append(
                            executor.submit(
                                self._get_tensors_thread_worker,
                                batch_keys,
                                batch_shapes,
                                batch_dtypes,
                                batch_indexes,
                            )
                        )

                for i in range(0, len(non_tensor_indices), BATCH_SIZE_LIMIT):
                    batch_keys = non_tensor_keys[i : i + BATCH_SIZE_LIMIT]
                    batch_packed_sizes = non_tensor_packed_sizes[i : i + BATCH_SIZE_LIMIT]
                    batch_indexes = non_tensor_indices[i : i + BATCH_SIZE_LIMIT]
                    if use_zero_copy:
                        futures.append(
                            executor.submit(
                                self._get_bytes_legacy,
                                batch_keys,
                                batch_packed_sizes,
                                batch_indexes,
                            )
                        )
                    else:
                        futures.append(
                            executor.submit(
                                self._get_bytes_thread_worker, batch_keys, batch_packed_sizes, batch_indexes
                            )
                        )

                for future in as_completed(futures):
                    retrieved_values, batch_indexes = future.result()
                    for idx, val in zip(batch_indexes, retrieved_values, strict=True):
                        results[idx] = val
        except BaseException:
            if handle is not None:
                handle.release()
            raise

        if handle is not None:
            return ZeroCopyGetResult(results, handle)
        return results

    def release(self, handle: ZeroCopyGetHandle | ZeroCopyGetResult) -> None:
        """Release the registered slabs owned by a zero-copy GET result."""
        if isinstance(handle, ZeroCopyGetResult):
            handle = handle.handle
        if not isinstance(handle, ZeroCopyGetHandle):
            raise TypeError("release expects a ZeroCopyGetHandle or ZeroCopyGetResult")
        if handle._owner is not self:
            raise ValueError("zero-copy handle belongs to a different MooncakeStoreClient")
        handle.release()

    def _get_tensors_zero_copy_thread_worker(
        self,
        batch_keys: list[str],
        batch_shapes: list[tuple],
        batch_dtypes: list[torch.dtype],
        indexes: list[int],
        chunks: list[tuple[int, int]],
        slabs: list[Tensor],
    ) -> tuple[list[Tensor], list[int]]:
        """RDMA into slabs already reserved for this whole GET."""
        batch_nbytes = get_nbytes(batch_dtypes, batch_shapes)
        alignments = [torch.empty(0, dtype=dtype).element_size() for dtype in batch_dtypes]
        out: list[Tensor | None] = [None] * len(batch_keys)

        def get_chunk(start: int, end: int, slab: Tensor) -> list[tuple[int, Tensor]]:
            ptrs: list[int] = []
            offsets: list[int] = []
            offset = 0
            for nbytes, alignment in zip(batch_nbytes[start:end], alignments[start:end], strict=True):
                offset = (offset + alignment - 1) // alignment * alignment
                offsets.append(offset)
                ptrs.append(slab.data_ptr() + offset)
                offset += nbytes

            # Mooncake limits one batch call to BATCH_SIZE_LIMIT keys. Reuse
            # the same reserved slab; its pointer offsets remain unchanged.
            for local_start in range(0, end - start, BATCH_SIZE_LIMIT):
                local_end = min(local_start + BATCH_SIZE_LIMIT, end - start)
                self._batch_get_into_with_retry(
                    batch_keys[start + local_start : start + local_end],
                    ptrs[local_start:local_end],
                    batch_nbytes[start + local_start : start + local_end],
                )

            chunk_results: list[tuple[int, Tensor]] = []
            for j, offset in zip(range(start, end), offsets, strict=True):
                byte_view = slab.narrow(0, offset, batch_nbytes[j])
                chunk_results.append((j, byte_view.view(batch_dtypes[j]).view(batch_shapes[j])))
            return chunk_results

        if len(chunks) == 1:
            for slot, result in get_chunk(*chunks[0], slabs[0]):
                out[slot] = result
        elif chunks:
            with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
                futures = [
                    executor.submit(get_chunk, start, end, slab)
                    for (start, end), slab in zip(chunks, slabs, strict=True)
                ]
                for future in as_completed(futures):
                    for slot, result in future.result():
                        out[slot] = result

        return cast(list[Tensor], out), indexes

    def _get_tensors_thread_worker(
        self, batch_keys: list[str], batch_shapes: list[tuple], batch_dtypes: list[torch.dtype], indexes: list[int]
    ) -> tuple[list[Tensor], list[int]]:
        """Get tensors through one or more exclusively borrowed registered slabs."""
        batch_nbytes = get_nbytes(batch_dtypes, batch_shapes)
        pool = self._pool
        if pool is None:
            return self._get_tensors_legacy(batch_keys, batch_shapes, batch_dtypes, indexes)

        out: list[Tensor | None] = [None] * len(batch_keys)
        chunks, oversized = _chunk_by_capacity(batch_nbytes, pool.slab_bytes)

        # A capacity-only split may produce one chunk even when several slabs
        # are available. Split eligible ranges further at key boundaries so a
        # single multi-key GET can drive the pool concurrently.
        max_workers = min(pool.num_slabs, sum(end - start for start, end in chunks))
        while len(chunks) < max_workers:
            split_candidates = [
                (sum(batch_nbytes[start:end]), i)
                for i, (start, end) in enumerate(chunks)
                if end - start > 1
            ]
            if not split_candidates:
                break
            _, chunk_index = max(split_candidates)
            start, end = chunks[chunk_index]
            total = sum(batch_nbytes[start:end])
            prefix = 0
            split = start + 1
            best_delta = total
            for candidate in range(start + 1, end):
                prefix += batch_nbytes[candidate - 1]
                delta = abs(total - 2 * prefix)
                if delta < best_delta:
                    best_delta = delta
                    split = candidate
            chunks[chunk_index : chunk_index + 1] = [(start, split), (split, end)]

        def get_chunks(
            assigned_chunks: list[tuple[int, int]],
        ) -> tuple[list[tuple[int, int]], list[tuple[int, Tensor]]]:
            slab = pool.borrow()
            if slab is None:
                return assigned_chunks, []

            chunk_results: list[tuple[int, Tensor]] = []
            try:
                for start, end in assigned_chunks:
                    ptrs = []
                    offset = 0
                    for n in batch_nbytes[start:end]:
                        ptrs.append(slab.data_ptr() + offset)
                        offset += n
                    self._batch_get_into_with_retry(batch_keys[start:end], ptrs, batch_nbytes[start:end])
                    offset = 0
                    for j in range(start, end):
                        n = batch_nbytes[j]
                        result = torch.empty(batch_shapes[j], dtype=batch_dtypes[j])
                        if n > 0:
                            result.view(-1).view(torch.uint8).copy_(slab.narrow(0, offset, n))
                        chunk_results.append((j, result))
                        offset += n
                return [], chunk_results
            finally:
                pool.give_back(slab)

        fallback_chunks: list[tuple[int, int]] = []
        worker_count = min(pool.num_slabs, len(chunks))
        if worker_count <= 1:
            if chunks:
                failed_chunks, chunk_results = get_chunks(chunks)
                fallback_chunks.extend(failed_chunks)
                for slot, result in chunk_results:
                    out[slot] = result
        else:
            assignments: list[list[tuple[int, int]]] = [[] for _ in range(worker_count)]
            assignment_bytes = [0] * worker_count
            # Greedily balance bytes, since keys can differ greatly in size.
            chunks_by_size = sorted(
                chunks, key=lambda chunk: sum(batch_nbytes[chunk[0] : chunk[1]]), reverse=True
            )
            for worker, chunk in enumerate(chunks_by_size[:worker_count]):
                assignments[worker].append(chunk)
                assignment_bytes[worker] += sum(batch_nbytes[chunk[0] : chunk[1]])
            for chunk in chunks_by_size[worker_count:]:
                worker = min(range(worker_count), key=assignment_bytes.__getitem__)
                assignments[worker].append(chunk)
                assignment_bytes[worker] += sum(batch_nbytes[chunk[0] : chunk[1]])
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = [executor.submit(get_chunks, assignment) for assignment in assignments]
                for future in as_completed(futures):
                    failed_chunks, chunk_results = future.result()
                    fallback_chunks.extend(failed_chunks)
                    for slot, result in chunk_results:
                        out[slot] = result

        fallback_indices = list(oversized)
        for start, end in fallback_chunks:
            fallback_indices.extend(range(start, end))
        if fallback_indices:
            fallback_indices.sort()
            fallback_keys = [batch_keys[i] for i in fallback_indices]
            fallback_shapes = [batch_shapes[i] for i in fallback_indices]
            fallback_dtypes = [batch_dtypes[i] for i in fallback_indices]
            fallback_tensors, _ = self._get_tensors_legacy(
                fallback_keys, fallback_shapes, fallback_dtypes, list(range(len(fallback_keys)))
            )
            for slot, result in zip(fallback_indices, fallback_tensors, strict=True):
                out[slot] = result

        return cast(list[Tensor], out), indexes

    def _get_tensors_legacy(
        self, batch_keys: list[str], batch_shapes: list[tuple], batch_dtypes: list[torch.dtype], indexes: list[int]
    ) -> tuple[list[Tensor], list[int]]:
        batch_nbytes = get_nbytes(batch_dtypes, batch_shapes)
        batch_buffer_tensors, batch_buffer_ptrs, region_ptrs, region_sizes = allocate_empty_tensors(
            batch_dtypes, batch_shapes
        )
        with self._reg_lock:
            self._register_all_buffers(region_ptrs, region_sizes)
        try:
            self._batch_get_into_with_retry(batch_keys, batch_buffer_ptrs, batch_nbytes)
        finally:
            with self._reg_lock:
                self._unregister_all_buffers(region_ptrs)

        return batch_buffer_tensors, indexes

    def _get_bytes_zero_copy_thread_worker(
        self,
        batch_keys: list[str],
        batch_packed_sizes: list[int],
        indexes: list[int],
        chunks: list[tuple[int, int]],
        slabs: list[Tensor],
    ) -> tuple[list[Any], list[int]]:
        """RDMA serialized values into slabs reserved for this whole GET."""
        out: list[Any] = [None] * len(batch_keys)

        def get_chunk(start: int, end: int, slab: Tensor) -> list[tuple[int, Any]]:
            ptrs: list[int] = []
            views: list[Tensor] = []
            offset = 0
            for packed_size in batch_packed_sizes[start:end]:
                ptrs.append(slab.data_ptr() + offset)
                views.append(slab.narrow(0, offset, packed_size))
                offset += packed_size

            for local_start in range(0, end - start, BATCH_SIZE_LIMIT):
                local_end = min(local_start + BATCH_SIZE_LIMIT, end - start)
                self._batch_get_into_with_retry(
                    batch_keys[start + local_start : start + local_end],
                    ptrs[local_start:local_end],
                    batch_packed_sizes[start + local_start : start + local_end],
                )
            decoded = serial_utils.batch_decode_from(views)
            return list(zip(range(start, end), decoded, strict=True))

        if len(chunks) == 1:
            for slot, value in get_chunk(*chunks[0], slabs[0]):
                out[slot] = value
        elif chunks:
            with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
                futures = [
                    executor.submit(get_chunk, start, end, slab)
                    for (start, end), slab in zip(chunks, slabs, strict=True)
                ]
                for future in as_completed(futures):
                    for slot, value in future.result():
                        out[slot] = value

        return out, indexes

    def _get_bytes_thread_worker(
        self, batch_keys: list[str], batch_packed_sizes: list[int], indexes: list[int]
    ) -> tuple[list[Any], list[int]]:
        slab = self._pool.borrow() if self._pool is not None else None
        if slab is None:
            return self._get_bytes_legacy(batch_keys, batch_packed_sizes, indexes)

        try:
            out: list[Any] = [None] * len(batch_keys)
            chunks, oversized = _chunk_by_capacity(batch_packed_sizes, self._pool.slab_bytes)
            for start, end in chunks:
                ptrs = []
                offset = 0
                for n in batch_packed_sizes[start:end]:
                    ptrs.append(slab.data_ptr() + offset)
                    offset += n
                chunk_total = offset
                self._batch_get_into_with_retry(batch_keys[start:end], ptrs, batch_packed_sizes[start:end])
                # batch_decode_from is zero-copy: decoded tensors are views into the
                # source buffer. The slab is reused, so copy packed bytes out to a
                # fresh (unregistered) buffer first and decode from that.
                fresh = slab.narrow(0, 0, max(chunk_total, 1)).clone()
                views = []
                offset = 0
                for n in batch_packed_sizes[start:end]:
                    views.append(fresh.narrow(0, offset, max(n, 1))[:n])
                    offset += n
                decoded = serial_utils.batch_decode_from(views)
                for j, val in zip(range(start, end), decoded, strict=True):
                    out[j] = val
            if oversized:
                ov_keys = [batch_keys[i] for i in oversized]
                ov_sizes = [batch_packed_sizes[i] for i in oversized]
                ov_vals, _ = self._get_bytes_legacy(ov_keys, ov_sizes, list(range(len(ov_keys))))
                for slot, val in zip(oversized, ov_vals, strict=True):
                    out[slot] = val
            return out, indexes
        finally:
            self._pool.give_back(slab)

    def _get_bytes_legacy(
        self, batch_keys: list[str], batch_packed_sizes: list[int], indexes: list[int]
    ) -> tuple[list[Any], list[int]]:
        batch_shapes = [(sz,) for sz in batch_packed_sizes]
        batch_dtypes = [torch.uint8] * len(batch_keys)
        batch_nbytes = get_nbytes(batch_dtypes, batch_shapes)
        batch_buffer_tensors, batch_buffer_ptrs, region_ptrs, region_sizes = allocate_empty_tensors(
            batch_dtypes, batch_shapes
        )
        with self._reg_lock:
            self._register_all_buffers(region_ptrs, region_sizes)
        try:
            self._batch_get_into_with_retry(batch_keys, batch_buffer_ptrs, batch_nbytes)
        finally:
            with self._reg_lock:
                self._unregister_all_buffers(region_ptrs)

        return serial_utils.batch_decode_from(batch_buffer_tensors), indexes

    # ------------------------------------------------------------- misc

    def clear(self, keys: list[str], custom_backend_meta: list[Any] | None = None) -> None:
        ret_codes = self._store.batch_remove(keys, force=True)
        for i, ret in enumerate(ret_codes):
            if not (ret == 0 or ret == -704):
                logger.error(f"remove failed for key `{keys[i]}` with error code: {ret}")

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool = None
        if self._store:
            self._store.close()
            self._store = None

    def _batch_upsert_with_retry(self, batch_keys: list[str], batch_ptrs: list[int], batch_sizes: list[int]) -> None:
        results = self._store.batch_upsert_from(batch_keys, batch_ptrs, batch_sizes, config=self.replica_config)
        if len(results) != len(batch_keys):
            raise RuntimeError(f"batch_upsert_from returned {len(results)} results, expected {len(batch_keys)}")

        failed_indices = [j for j, r in enumerate(results) if r != 0]
        if not failed_indices:
            return

        current_failed_keys = [batch_keys[i] for i in failed_indices]
        current_failed_codes = [results[i] for i in failed_indices]
        current_failed_indices = failed_indices

        logger.error(
            f"batch_upsert_from failed for keys {current_failed_keys} with error codes {current_failed_codes}. "
            f"Retrying up to {MAX_RETRIES} times..."
        )

        for attempt in range(1, MAX_RETRIES + 1):
            retry_ptrs = [batch_ptrs[i] for i in current_failed_indices]
            retry_sizes = [batch_sizes[i] for i in current_failed_indices]

            retry_results = self._store.batch_upsert_from(
                current_failed_keys, retry_ptrs, retry_sizes, config=self.replica_config
            )

            next_failed_indices = []
            next_failed_keys = []
            next_failed_codes = []

            for i, ret in enumerate(retry_results):
                if ret != 0:
                    next_failed_indices.append(current_failed_indices[i])
                    next_failed_keys.append(current_failed_keys[i])
                    next_failed_codes.append(ret)

            if not next_failed_indices:
                logger.info("batch_upsert_from succeeded after retransmission.")
                return

            logger.error(
                f"batch_upsert_from retry {attempt}/{MAX_RETRIES} failed for {len(next_failed_keys)} keys "
                f"with error codes {next_failed_codes}."
            )

            current_failed_indices = next_failed_indices
            current_failed_keys = next_failed_keys
            current_failed_codes = next_failed_codes

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)

        raise RuntimeError(
            f"batch_upsert_from failed for keys {current_failed_keys} with error codes "
            f"{current_failed_codes} after retrying {MAX_RETRIES} times."
        )

    def _batch_get_into_with_retry(
        self, batch_keys: list[str], batch_buffer_ptrs: list[int], batch_nbytes: list[int]
    ) -> None:
        ret_codes = self._store.batch_get_into(batch_keys, batch_buffer_ptrs, batch_nbytes)
        if len(ret_codes) != len(batch_keys):
            raise RuntimeError(f"batch_get_into returned {len(ret_codes)} results, expected {len(batch_keys)}")

        failed_indices = [i for i, ret in enumerate(ret_codes) if ret < 0]
        if not failed_indices:
            return

        current_failed_keys = [batch_keys[i] for i in failed_indices]
        current_failed_codes = [ret_codes[i] for i in failed_indices]
        current_failed_indices = failed_indices

        logger.error(
            f"batch_get_into failed for keys {current_failed_keys} with error codes {current_failed_codes}. "
            f"Retrying up to {MAX_RETRIES} times..."
        )

        for attempt in range(1, MAX_RETRIES + 1):
            retry_ptrs = [batch_buffer_ptrs[i] for i in current_failed_indices]
            retry_nbytes = [batch_nbytes[i] for i in current_failed_indices]

            retry_codes = self._store.batch_get_into(current_failed_keys, retry_ptrs, retry_nbytes)

            next_failed_indices = []
            next_failed_keys = []
            next_failed_codes = []

            for i, ret in enumerate(retry_codes):
                if ret < 0:
                    next_failed_indices.append(current_failed_indices[i])
                    next_failed_keys.append(current_failed_keys[i])
                    next_failed_codes.append(ret)

            if not next_failed_indices:
                logger.info("batch_get_into succeeded after retransmission.")
                return

            logger.error(
                f"batch_get_into retry {attempt}/{MAX_RETRIES} failed for {len(next_failed_keys)} keys "
                f"with error codes {next_failed_codes}."
            )

            current_failed_indices = next_failed_indices
            current_failed_keys = next_failed_keys
            current_failed_codes = next_failed_codes

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)

        raise RuntimeError(
            f"batch_get_into failed for keys {current_failed_keys} with error codes "
            f"{current_failed_codes} after retrying {MAX_RETRIES} times."
        )

    @staticmethod
    def _preprocess_tensors_for_put(values: list[Tensor]) -> tuple[list[int], list[int], list[Tensor]]:
        ptr_list: list[int] = []
        size_list: list[int] = []
        tensor_list: list[Tensor] = []  # hold reference for the contiguous tensor
        for t in values:
            if t.device.type == "cuda":
                t = t.cpu()
            t = t.contiguous()
            tensor_list.append(t)
            ptr_list.append(t.data_ptr())
            size_list.append(t.nbytes)
        return ptr_list, size_list, tensor_list

    def _register_all_buffers(self, ptrs, sizes):
        for ptr, size in zip(ptrs, sizes, strict=True):
            self._store.register_buffer(ptr, size)

    def _unregister_all_buffers(self, ptrs):
        for ptr in ptrs:
            self._store.unregister_buffer(ptr)
