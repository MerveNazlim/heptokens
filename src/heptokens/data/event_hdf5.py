"""Stream one configurable collection of objects from event-major HDF5 files."""

from contextlib import ExitStack, closing
from itertools import islice
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import IterableDataset, default_convert, get_worker_info

from heptokens.data.base import BaseMapModule


def _field(handle, path):
    """Resolve a dataset path or a field of a compound dataset."""
    parent, _, name = path.strip("/").rpartition("/")
    node = handle[parent] if parent else handle
    if isinstance(node, h5py.Dataset):
        dtype = node.dtype.fields[name][0]
        return node.fields(name), node.shape + dtype.shape
    node = node[name]
    return node, node.shape


def _prefix_count(n, first_workers, workers, batch_size):
    """Rows assigned to the first k workers when distributing whole batches."""
    cycles, remaining = divmod(n, workers * batch_size)
    return cycles * batch_size * first_workers + min(remaining, first_workers * batch_size)


class _EventStream(IterableDataset):
    def __init__(self, module, file_rows, num_elements, shuffle):
        self.paths = module.data_paths
        self.features = module.feature_paths
        self.mask_path = module.mask_path
        self.event_fields = module.event_fields
        self.input_key = module.input_key
        self.mask_key = module.mask_key
        self.chunk_size = module.chunk_size
        self.file_window = module.file_window
        self.batch_size = module.batch_size
        self.seed = module.seed
        self.epoch = 0
        self.rows = file_rows
        self.num_elements = num_elements
        self.shuffle = shuffle

    def __len__(self):
        return sum(map(len, self.rows))

    def _blocks(self, path, rows, rng):
        # Group requested rows by physical chunk, even for a sparse validation split.
        starts = np.flatnonzero(np.diff(rows // self.chunk_size)) + 1
        boundaries = np.r_[0, starts, len(rows)]
        order = np.arange(len(boundaries) - 1)
        if self.shuffle:
            rng.shuffle(order)
        with h5py.File(path, "r") as handle:
            columns = [_field(handle, name)[0] for name in self.features]
            mask = _field(handle, self.mask_path)[0]
            scalars = {key: _field(handle, name)[0] for key, name in self.event_fields.items()}
            for block in order:
                selected = rows[boundaries[block] : boundaries[block + 1]]
                span = slice(selected[0], selected[-1] + 1)
                take = selected - selected[0]
                features = np.stack([col[span] for col in columns], axis=-1)
                yield {
                    self.input_key: features[take].astype(np.float32, copy=False),
                    self.mask_key: mask[span][take].astype(bool, copy=False),
                    **{key: column[span][take] for key, column in scalars.items()},
                }

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        # Give each worker a contiguous range per file. Across all files only the
        # final batch can be partial, so len(dataloader) agrees with iteration.
        sources = []
        offset = 0
        for path, rows in zip(self.paths, self.rows, strict=True):
            end = offset + len(rows)
            bounds = [
                _prefix_count(end, k, workers, self.batch_size)
                - _prefix_count(offset, k, workers, self.batch_size)
                for k in (worker, worker + 1)
            ]
            if bounds[0] < bounds[1]:
                sources.append((path, rows[bounds[0] : bounds[1]]))
            offset = end

        rng = np.random.default_rng([info.seed if info else self.seed, self.epoch])
        self.epoch += 1
        if self.shuffle:
            rng.shuffle(sources)
        sources = iter(sources)
        window = self.file_window if self.shuffle else 1
        while group := list(islice(sources, window)):
            with ExitStack() as stack:
                streams = [stack.enter_context(closing(self._blocks(p, r, rng))) for p, r in group]
                while blocks := [b for stream in streams if (b := next(stream, None)) is not None]:
                    positions = [(b, i) for b in blocks for i in range(len(b[self.mask_key]))]
                    if self.shuffle:
                        rng.shuffle(positions)
                    for block, i in positions:
                        yield {key: values[i] for key, values in block.items()}


class EventHDF5Module(BaseMapModule):
    """Stream a named object's ordered feature paths from an ordered list of files.

    Each feature and mask has shape [events, elements]. Optional event_fields
    map output keys to scalar paths of shape [events]. Paths can address HDF5
    datasets or compound fields. Split membership follows torch.random_split
    on the concatenated events (integer train/validation sizes, remainder test).
    """

    def __init__(
        self,
        *,
        data_paths: list[str],
        feature_paths: list[str],
        mask_path: str,
        event_fields: dict[str, str] | None = None,
        input_key: str = "csts",
        mask_key: str = "mask",
        train_frac: float = 0.7,
        val_frac: float = 0.15,
        seed: int = 42,
        chunk_size: int = 256,
        file_window: int = 4,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not data_paths or isinstance(data_paths, str):
            raise ValueError("data_paths must be a nonempty ordered list")
        self.data_paths = [Path(p).resolve() for p in data_paths]
        if len(set(self.data_paths)) != len(self.data_paths):
            raise ValueError("data_paths contains duplicate files")
        if not feature_paths or isinstance(feature_paths, str) or not mask_path:
            raise ValueError("Specify feature_paths and mask_path for one collection")
        if not (0 <= train_frac <= 1 and 0 <= val_frac <= 1 and train_frac + val_frac <= 1):
            raise ValueError("Invalid train/validation fractions")
        if min(chunk_size, file_window, self.batch_size) < 1:
            raise ValueError("chunk_size, file_window and batch_size must be positive")
        self.feature_paths = list(feature_paths)
        self.mask_path = mask_path
        self.event_fields = dict(event_fields or {})
        if input_key == mask_key or {input_key, mask_key} & self.event_fields.keys():
            raise ValueError("Output keys must be distinct")
        self.input_key, self.mask_key = input_key, mask_key
        self.train_frac, self.val_frac = train_frac, val_frac
        self.chunk_size, self.file_window = chunk_size, file_window
        self.seed = seed
        self.loader_generator = torch.Generator().manual_seed(seed)

    def setup(self, stage=None):
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            raise ValueError("EventHDF5Module currently supports one training process")
        if hasattr(self, "train_set"):
            return
        lengths = []
        width = None
        for path in self.data_paths:
            with h5py.File(path, "r") as handle:
                _, shape = _field(handle, self.mask_path)
                if len(shape) != 2 or (width is not None and shape[1] != width):
                    raise ValueError(f"{path}: expected a mask with a consistent object width")
                size, width = shape
                for name in self.feature_paths:
                    if _field(handle, name)[1] != shape:
                        raise ValueError(f"{path}: {name} must match mask shape {shape}")
                for name in self.event_fields.values():
                    if _field(handle, name)[1] != (size,):
                        raise ValueError(f"{path}: {name} must be one scalar per event")
                lengths.append(size)
        n = sum(lengths)
        permutation = torch.randperm(n, generator=torch.Generator().manual_seed(self.seed)).numpy()
        train, val = int(n * self.train_frac), int(n * self.val_frac)
        membership = np.full(n, 2, dtype=np.uint8)
        membership[permutation[:train]] = 0
        membership[permutation[train : train + val]] = 1
        per_file = np.split(membership, np.cumsum(lengths)[:-1])
        self.train_set, self.valid_set, self.test_set = (
            _EventStream(
                self, [np.flatnonzero(ids == split) for ids in per_file], width, split == 0
            )
            for split in range(3)
        )

    def get_data_sample(self):
        self.setup()
        # Probe without advancing the training stream's shuffle order.
        for dataset in (self.valid_set, self.train_set, self.test_set):
            for path, rows in zip(self.data_paths, dataset.rows, strict=True):
                if len(rows):
                    probe = dataset._blocks(path, rows[:1], np.random.default_rng(0))
                    with closing(probe) as blocks:
                        return default_convert({k: v[0] for k, v in next(blocks).items()})
        raise ValueError("No events in the supplied HDF5 files")

    def train_dataloader(self):
        loader = self._get_dataloader(self.train_set, shuffle=False, drop_last=False)
        loader.generator = self.loader_generator
        return loader
