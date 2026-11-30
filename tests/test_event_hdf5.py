"""Check streaming against a direct HDF5 read and the reference event split."""

import h5py
import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from heptokens.data.event_hdf5 import EventHDF5Module


@pytest.fixture
def paths(tmp_path):
    paths = []
    offset = 0
    for i, n in enumerate((23, 0, 31)):
        path = tmp_path / f"events-{i}.h5"
        ids = np.arange(offset, offset + n, dtype=np.int64)
        offset += n
        values = 10 * ids[:, None] + np.arange(3)
        with h5py.File(path, "w") as f:
            f["event/id"] = ids
            objects = np.empty(n, dtype=[("a", "f4", (3,)), ("valid", "?", (3,))])
            objects["a"] = values
            objects["valid"] = values % 3 != 0
            f["objects"] = objects
            f["other/b"] = -values
        paths.append(str(path))
    return paths


def config(paths, workers=0, **kwargs):
    return dict(
        data_paths=paths,
        feature_paths=["other/b", "objects/a"],
        mask_path="objects/valid",
        event_fields={"eventNumber": "event/id"},
        batch_size=4,
        num_workers=workers,
        chunk_size=3,
        pin_memory=False,
        **kwargs,
    )


def collect(loader):
    events = []
    sizes = []
    for batch in loader:
        ids = batch["eventNumber"]
        values = 10 * ids[:, None] + torch.arange(3)
        torch.testing.assert_close(batch["csts"], torch.stack((-values, values), dim=-1).float())
        torch.testing.assert_close(batch["mask"], values % 3 != 0)
        events.extend(ids.tolist())
        sizes.append(len(ids))
    assert len(sizes) == len(loader)
    assert sum(s < loader.batch_size for s in sizes) <= 1
    return events


@pytest.mark.parametrize("workers", [0, 2, 4])
def test_split_and_worker_coverage(paths, workers):
    dm = EventHDF5Module(**config(paths, workers))
    dm.setup("fit")
    perm = torch.randperm(54, generator=torch.Generator().manual_seed(42))
    nt, nv = int(0.7 * 54), int(0.15 * 54)
    expected = [perm[:nt], perm[nt : nt + nv], perm[nt + nv :]]
    loaders = (dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader())
    for loader, membership in zip(loaders, expected, strict=True):
        assert sorted(collect(loader)) == sorted(membership.tolist())
    assert collect(loaders[1]) == collect(loaders[1])
    epoch1, epoch2 = collect(loaders[0]), collect(loaders[0])
    assert epoch1 != epoch2
    assert sorted(epoch1) == sorted(epoch2)
    del loaders


def test_config_sample_and_cross_file_mixing(paths):
    cfg = config(paths, train_frac=1.0, val_frac=0.0)
    dm = instantiate(
        OmegaConf.create({"_target_": "heptokens.data.event_hdf5.EventHDF5Module", **cfg})
    )
    assert dm.get_data_sample()["csts"].shape == (3, 2)
    order = collect(dm.train_dataloader())
    assert min(order[:6]) < 23 <= max(order[:6])
    fresh = EventHDF5Module(**cfg)
    fresh.setup()
    assert order == collect(fresh.train_dataloader())


def test_shape_error_identifies_file_and_field(paths):
    with h5py.File(paths[-1], "a") as f:
        del f["other/b"]
        f["other/b"] = np.zeros((31, 2))
    with pytest.raises(ValueError, match=r"events-2.h5: other/b must match mask shape"):
        EventHDF5Module(**config(paths)).setup()
