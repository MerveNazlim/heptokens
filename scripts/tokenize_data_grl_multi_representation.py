#!/usr/bin/env python3
"""Create aligned tokenized and continuous pretraining Parquets in one H5 pass.

The tokenizers are configured in the Yaml config: list any number of them (RVQ Q1/Q8, 
PQ, etc.), each with its own model class, checkpoints and saved preprocessing.

The converter is intentionally group-scoped.  A production campaign assigns a
deterministic list of H5 files to each group, runs one converter process per
group, and merges the uniquely named Parquet outputs in object storage.  All
three representations use the same event-level train/validation decision.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from omegaconf import DictConfig, OmegaConf

import tokenize_objects_to_grouped_parquet as grouped_export
import tokenize_objects_to_parquet_with_atlasopenmagic_metadata as flat_export
from heptokens.data.continuous_schema import build_continuous_schema
from heptokens.data.data_grl_conversion import DataGrlConversionModule


log = logging.getLogger(__name__)

REPRESENTATIONS = ("q1", "q8", "continuous")
SPLITS = ("train", "val")
CONTINUOUS_COLUMNS = {
    "continuous_features",
    "continuous_feature_mask",
    "position_role_ids",
    "decoded_continuous_features",
}
TOKEN_COLUMNS = {"tokens", "input_ids"}
TOKEN_VOCABULARY_KEY = b"heptokens_token_vocabulary"
CONTINUOUS_SCHEMA_KEY = b"heptokens_continuous_schema"

DEFAULT_CONVERSION_CONFIG = (
    "configs/datamodule/data_grl_q1_q8_continuous_conversion.yaml"
)

TOKENIZER_KEYS = ("tokenizers", "continuous_from")

def load_conversion_module(path: str | Path) -> DataGrlConversionModule:
    """Load the offline conversion policy from its declarative YAML."""
    raw = OmegaConf.load(path)
    if not isinstance(raw, DictConfig):
        raise TypeError(f"Conversion config must be a mapping: {path}")
    for key in TOKENIZER_KEYS:
        raw.pop(key, None)
    config = OmegaConf.to_container(raw, resolve=True)
    target = config.pop("_target_", None)
    expected_target = (
        "heptokens.data.data_grl_conversion.DataGrlConversionModule"
    )
    if target != expected_target:
        raise ValueError(
            f"Conversion config target is {target!r}; expected {expected_target!r}"
        )
    return DataGrlConversionModule(**config)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--conversion-config",
        default=DEFAULT_CONVERSION_CONFIG,
    )
    config_args, _ = config_parser.parse_known_args(argv)
    conversion_module = load_conversion_module(config_args.conversion_config)

    parser = argparse.ArgumentParser(
        description=(
            "Read each H5 once and write aligned train/validation Parquet shards "
            "for every configured tokenizer, plus continuous features."
        )
    )
    parser.add_argument(
        "--conversion-config",
        default=config_args.conversion_config,
        help=(
            "YAML defining the shared H5-to-Parquet scientific policy, including "
            "tokenizer requirements and deterministic event split."
        ),
    )
    parser.add_argument(
        "--input-manifest",
        type=Path,
        required=True,
        help=(
            "JSON containing group_id and files. Each file needs local_path and "
            "source_uri; source_uri is the stable event identity."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--datamodule-config",
        default=conversion_module.datamodule_config,
    )
    parser.add_argument(
        "--object-order",
        nargs="+",
        default=list(conversion_module.object_order),
    )
    parser.add_argument(
        "--batch-size", type=int, default=conversion_module.batch_size
    )
    parser.add_argument("--num-events-per-file", type=int)
    parser.add_argument("--num-objects", type=int)
    parser.add_argument(
        "--max-seq-length", type=int, default=conversion_module.max_seq_length
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=conversion_module.seed)
    parser.add_argument(
        "--train-frac", type=float, default=conversion_module.train_frac
    )
    parser.add_argument(
        "--shard-rows", type=int, default=conversion_module.shard_rows
    )
    parser.add_argument(
        "--row-group-rows", type=int, default=conversion_module.row_group_rows
    )
    parser.add_argument("--compression", default=conversion_module.compression)
    parser.add_argument(
        "--event-bins", type=int, default=conversion_module.event_bins
    )
    parser.add_argument(
        "--event-token-inputs",
        nargs="+",
        default=list(conversion_module.event_token_inputs),
    )
    parser.add_argument(
        "--event-token-ranges",
        nargs="*",
        default=list(conversion_module.event_token_ranges),
    )
    parser.add_argument(
        "--pad-token-id", type=int, default=conversion_module.pad_token_id
    )
    parser.add_argument(
        "--cls-token-id", type=int, default=conversion_module.cls_token_id
    )
    parser.add_argument(
        "--sep-token-id", type=int, default=conversion_module.sep_token_id
    )
    parser.add_argument(
        "--mask-token-id", type=int, default=conversion_module.mask_token_id
    )
    parser.add_argument(
        "--allow-mc",
        action="store_true",
        help="Allow an input whose H5 metadata identifies it as simulation.",
    )
    parser.add_argument("--overwrite-group", action="store_true")

    # These attributes are consumed by the established vocabulary/assembler
    # helpers.  The data-GRL campaign always keeps CLS, event tokens, and object
    # separators enabled.
    parser.set_defaults(
        no_cls=False,
        no_event_token=False,
        no_separators=False,
        event_token_input=None,
        write_legacy_columns=False,
    )
    args = parser.parse_args(argv)
    args.conversion_module = DataGrlConversionModule(
        datamodule_config=args.datamodule_config,
        seed=args.seed,
        train_frac=args.train_frac,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        shard_rows=args.shard_rows,
        row_group_rows=args.row_group_rows,
        compression=args.compression,
        event_bins=args.event_bins,
        object_order=tuple(args.object_order),
        event_token_inputs=tuple(args.event_token_inputs),
        event_token_ranges=tuple(args.event_token_ranges),
        pad_token_id=args.pad_token_id,
        cls_token_id=args.cls_token_id,
        sep_token_id=args.sep_token_id,
        mask_token_id=args.mask_token_id,
        require_real_data=(
            conversion_module.require_real_data and not args.allow_mc
        ),
    )
    return args


# --------------------------------------------------------------------------
# Tokenizer specifications
# --------------------------------------------------------------------------

# Short aliases for model_class.  Any importable "package.module.Class" also
# works, so a new tokenization method needs no change to this converter.
MODEL_CLASS_ALIASES = {
    "vqvae": "heptokens.models.vq_vae.LitVqVae",
    "pqvae": "heptokens.models.pq_vae.LitPqVae",
}


@dataclass(frozen=True)
class TokenizerSpec:
    """One tokenizer to run: it produces the ``<name>/{train,val}`` output.

    ``expected_spec`` ({object: (codebook_size, num_quantizers)}) and
    ``expected_vocab_size`` optionally pin the checkpoints a campaign accepts.

    The model class must be a Lightning module with ``load_from_checkpoint``,
    ``hparams.codebook_size`` and ``hparams.num_quantizers``, whose forward
    returns code indices shaped [events, objects, num_quantizers] with -1 at
    masked objects (the LitVqVae interface; LitPqVae inherits it).
    """

    name: str
    model_class: str
    checkpoints: dict[str, str]
    preprocessing: dict[str, str]
    expected_spec: dict[str, tuple[int, int]] | None = None
    expected_vocab_size: int | None = None


def import_model_class(path: str) -> type:
    path = MODEL_CLASS_ALIASES.get(path, path)
    module_name, _, class_name = path.rpartition(".")
    if not module_name:
        raise ValueError(
            f"model_class {path!r} is neither an alias {sorted(MODEL_CLASS_ALIASES)} "
            "nor a dotted import path"
        )
    return getattr(importlib.import_module(module_name), class_name)


def _object_paths(value, object_order: list[str], *, label: str) -> dict[str, str]:
    """Expand ``"<dir>/{object}.ckpt"`` or validate an explicit object mapping."""
    if isinstance(value, str):
        if "{object}" not in value:
            raise ValueError(f"{label} template must contain '{{object}}': {value!r}")
        return {name: value.format(object=name) for name in object_order}
    if isinstance(value, dict):
        return {str(name): str(path) for name, path in value.items()}
    raise TypeError(f"{label} must be a '{{object}}' path template or an object mapping")


def load_tokenizer_config(
    path: Path, object_order: list[str]
) -> tuple[list[TokenizerSpec], str | None]:
    """Read the tokenizer YAML; ${oc.env:VAR} interpolation is supported."""
    payload = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("tokenizers"), list):
        raise ValueError(f"{path} must contain a 'tokenizers' list")
    specs = []
    for index, entry in enumerate(payload["tokenizers"]):
        label = f"tokenizers[{index}]"
        missing = {"name", "model_class", "checkpoints", "preprocessing"} - set(entry)
        if missing:
            raise ValueError(f"{label} is missing {sorted(missing)}")
        expected_spec = entry.get("expected_spec")
        specs.append(
            TokenizerSpec(
                name=str(entry["name"]),
                model_class=str(entry["model_class"]),
                checkpoints=_object_paths(
                    entry["checkpoints"], object_order, label=f"{label}.checkpoints"
                ),
                preprocessing=_object_paths(
                    entry["preprocessing"], object_order, label=f"{label}.preprocessing"
                ),
                expected_spec=(
                    {str(k): tuple(int(x) for x in v) for k, v in expected_spec.items()}
                    if expected_spec
                    else None
                ),
                expected_vocab_size=(
                    int(entry["expected_vocab_size"])
                    if entry.get("expected_vocab_size") is not None
                    else None
                ),
            )
        )
    if not specs:
        raise ValueError(f"{path} lists no tokenizers")
    continuous_from = payload.get("continuous_from", specs[0].name)
    return specs, (None if continuous_from is None else str(continuous_from))


def tokenizer_specs_from_args(
    args: argparse.Namespace,
) -> tuple[list[TokenizerSpec], str | None]:
    """Read and check the tokenizers and continuous source from --tokenizer-config."""
    specs, continuous_from = load_tokenizer_config(
        Path(args.conversion_config), list(args.object_order)
    )

    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"Tokenizer names must be unique: {names}")
    for name in names:
        if name == "continuous" or not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError(f"Invalid tokenizer name {name!r}")
    if continuous_from is not None and continuous_from not in names:
        raise ValueError(f"continuous_from={continuous_from!r} is not a tokenizer: {names}")
    for spec in specs:
        if set(spec.preprocessing) != set(args.object_order):
            raise ValueError(
                "Direct conversion requires exactly one saved preprocessing transformer "
                f"for each object ({spec.name}): "
                f"missing={sorted(set(args.object_order) - set(spec.preprocessing))}, "
                f"unexpected={sorted(set(spec.preprocessing) - set(args.object_order))}"
            )
        if spec.expected_spec is not None:
            if set(spec.expected_spec) != set(args.object_order):
                raise ValueError(
                    f"{spec.name} expected_spec must list exactly {sorted(args.object_order)}"
                )
            for object_name, (codebook_size, num_quantizers) in spec.expected_spec.items():
                if codebook_size <= 0 or num_quantizers <= 0:
                    raise ValueError(
                        f"Invalid {spec.name} expected_spec for {object_name}: "
                        f"{(codebook_size, num_quantizers)!r}"
                    )
        if set(spec.checkpoints) != set(args.object_order):
            raise ValueError(
                f"{spec.name} needs one tokenizer checkpoint for each object: "
                f"missing={sorted(set(args.object_order) - set(spec.checkpoints))}, "
                f"unexpected={sorted(set(spec.checkpoints) - set(args.object_order))}"
            )
    return specs, continuous_from


def validate_tokenizer(spec: TokenizerSpec, models: dict, vocabulary: dict) -> None:
    """Check the loaded models against the tokenizer's optional YAML pins."""
    if spec.expected_spec is not None:
        observed = {
            name: (int(model.hparams.codebook_size), int(model.hparams.num_quantizers))
            for name, model in models.items()
        }
        if observed != spec.expected_spec:
            raise ValueError(
                f"{spec.name.upper()} tokenizer specification mismatch: "
                f"observed={observed!r} expected={spec.expected_spec!r}"
            )
    if (
        spec.expected_vocab_size is not None
        and int(vocabulary["vocab_size"]) != spec.expected_vocab_size
    ):
        raise ValueError(
            f"{spec.name.upper()} vocabulary is {vocabulary['vocab_size']}, expected "
            f"{spec.expected_vocab_size}"
        )


@dataclass(frozen=True)
class InputFile:
    local_path: Path
    source_uri: str


def preflight_input_files(
    input_files: list[InputFile],
) -> tuple[list[InputFile], dict[str, dict | None], list[dict]]:
    """Identify unreadable HDF5 inputs before expensive tokenization starts."""
    valid_files = []
    source_counts: dict[str, dict | None] = {
        input_file.source_uri: None for input_file in input_files
    }
    invalid_sources = []
    for input_file in input_files:
        input_bytes = input_file.local_path.stat().st_size
        error = None
        if input_bytes == 0:
            error = "zero-byte input file"
        else:
            try:
                with h5py.File(input_file.local_path, "r"):
                    pass
            except OSError as exc:
                error = f"unreadable HDF5 input: {exc}"
        if error is None:
            valid_files.append(input_file)
            continue

        log.warning("Skipping %s: %s", input_file.source_uri, error)
        record = {
            "source_uri": input_file.source_uri,
            "local_input_bytes": input_bytes,
            "status": "invalid_hdf5",
            "error": error,
        }
        invalid_sources.append(record)
        source_counts[input_file.source_uri] = {
            "available": 0,
            "processed": 0,
            "train": 0,
            "val": 0,
            "local_input_bytes": input_bytes,
            "status": "invalid_hdf5",
            "error": error,
        }
    return valid_files, source_counts, invalid_sources


def load_input_manifest(path: Path) -> tuple[str, list[InputFile]]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError("Input manifest must be a JSON object")
    group_id = str(payload.get("group_id", "")).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", group_id):
        raise ValueError(f"Unsafe or missing group_id: {group_id!r}")
    entries = payload.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Input manifest must contain a non-empty files list")

    files = []
    seen_sources = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise TypeError(f"files[{index}] is not a JSON object")
        local_path = Path(str(entry.get("local_path", ""))).resolve()
        source_uri = str(entry.get("source_uri", "")).strip()
        if not local_path.is_file():
            raise FileNotFoundError(local_path)
        if not source_uri:
            raise ValueError(f"files[{index}] has no source_uri")
        if source_uri in seen_sources:
            raise ValueError(f"Duplicate source_uri in input manifest: {source_uri}")
        seen_sources.add(source_uri)
        files.append(InputFile(local_path=local_path, source_uri=source_uri))
    return group_id, files


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _replace_metadata(table: pa.Table, metadata: dict[bytes, bytes]) -> pa.Table:
    return table.replace_schema_metadata(metadata)


def split_tokens_and_continuous_table(
    combined: pa.Table,
    *,
    token_vocabulary: dict,
    continuous_schema: dict,
) -> tuple[pa.Table, pa.Table]:
    """Split one tokenizer's combined table into token and continuous tables.

    Projects the columns without copying their buffers.
    """
    q8_vocabulary = token_vocabulary
    q8_columns = [name for name in combined.column_names if name not in CONTINUOUS_COLUMNS]
    continuous_columns = [
        name
        for name in combined.column_names
        if name not in TOKEN_COLUMNS and name != "decoded_continuous_features"
    ]

    base_metadata = dict(combined.schema.metadata or {})
    q8_metadata = dict(base_metadata)
    q8_metadata[TOKEN_VOCABULARY_KEY] = json.dumps(
        q8_vocabulary, sort_keys=True
    ).encode()
    q8_metadata.pop(CONTINUOUS_SCHEMA_KEY, None)

    continuous_metadata = dict(base_metadata)
    continuous_metadata.pop(TOKEN_VOCABULARY_KEY, None)
    continuous_metadata[CONTINUOUS_SCHEMA_KEY] = json.dumps(
        continuous_schema, sort_keys=True
    ).encode()

    return (
        _replace_metadata(combined.select(q8_columns), q8_metadata),
        _replace_metadata(combined.select(continuous_columns), continuous_metadata),
    )


def split_q8_and_continuous_table(
    combined: pa.Table, *, q8_vocabulary: dict, continuous_schema: dict
) -> tuple[pa.Table, pa.Table]:
    """Backward-compatible name for split_tokens_and_continuous_table."""
    return split_tokens_and_continuous_table(
        combined, token_vocabulary=q8_vocabulary, continuous_schema=continuous_schema
    )


def assert_aligned_tables(tables: dict[str, pa.Table]) -> None:
    row_counts = {name: table.num_rows for name, table in tables.items()}
    if len(set(row_counts.values())) != 1:
        raise ValueError(f"Representation row counts are not aligned: {row_counts}")
    reference_name = "q1" if "q1" in tables else next(iter(tables))
    reference = tables[reference_name]
    for name, table in tables.items():
        for column in ("source_file", "event_index", "mask", "type_ids"):
            if not table[column].combine_chunks().equals(
                reference[column].combine_chunks()
            ):
                raise ValueError(f"{name} {column} values are not aligned with {reference_name}")


class AlignedShardWriter:
    """Write matching part files for all representations using one permutation."""

    def __init__(
        self,
        output_dir: Path,
        *,
        group_id: str,
        split: str,
        shard_rows: int,
        row_group_rows: int,
        compression: str,
        seed: int,
        representations: tuple[str, ...] = REPRESENTATIONS,
    ) -> None:
        if not representations or len(set(representations)) != len(representations):
            raise ValueError("Representations must be non-empty and unique")
        if any(not re.fullmatch(r"[a-z][a-z0-9_]*", name) for name in representations):
            raise ValueError("Unsafe representation name")
        if shard_rows <= 0 or row_group_rows <= 0:
            raise ValueError("shard_rows and row_group_rows must be positive")
        self.representations = representations
        self.reference = representations[0]
        self.output_dir = output_dir
        self.group_id = group_id
        self.split = split
        self.shard_rows = shard_rows
        self.row_group_rows = row_group_rows
        self.compression = compression
        self.rng = np.random.default_rng(seed)
        self.buffers = {name: [] for name in representations}
        self.buffered_rows = 0
        self.written_rows = 0
        self.shard_index = 0
        self.files = {name: [] for name in representations}
        for representation in representations:
            (output_dir / representation / split).mkdir(parents=True, exist_ok=True)

    def add(self, tables: dict[str, pa.Table]) -> None:
        if set(tables) != set(self.representations):
            raise ValueError("Table names differ from the writer representations")
        assert_aligned_tables(tables)
        rows = tables[self.reference].num_rows
        if rows == 0:
            return
        for representation in self.representations:
            self.buffers[representation].append(tables[representation])
        self.buffered_rows += rows
        self._flush_full_shards()

    def _combined(self) -> dict[str, pa.Table]:
        return {
            representation: (
                values[0] if len(values) == 1 else pa.concat_tables(values)
            )
            for representation, values in self.buffers.items()
        }

    def _flush_full_shards(self) -> None:
        if self.buffered_rows < self.shard_rows:
            return
        combined = self._combined()
        offset = 0
        while combined[self.reference].num_rows - offset >= self.shard_rows:
            self._write(
                {
                    name: table.slice(offset, self.shard_rows)
                    for name, table in combined.items()
                }
            )
            offset += self.shard_rows
        remainder = {
            name: table.slice(offset) for name, table in combined.items()
        }
        remaining_rows = remainder[self.reference].num_rows
        self.buffers = {
            name: [table] if remaining_rows else []
            for name, table in remainder.items()
        }
        self.buffered_rows = remaining_rows

    def finish(self) -> None:
        if self.buffered_rows:
            self._write(self._combined())
        self.buffers = {name: [] for name in self.representations}
        self.buffered_rows = 0

    def _write(self, tables: dict[str, pa.Table]) -> None:
        assert_aligned_tables(tables)
        rows = tables[self.reference].num_rows
        permutation = pa.array(
            self.rng.permutation(rows), type=pa.int64()
        )
        stem = f"part-{self.group_id}-{self.shard_index:05d}.parquet"
        for representation, table in tables.items():
            path = self.output_dir / representation / self.split / stem
            if path.exists():
                raise FileExistsError(path)
            # Rebase sliced columns before take: some Arrow versions mishandle
            # non-zero offsets in nested fixed-size lists. This copies at most
            # one bounded shard, never a complete input file.
            table = pa.Table.from_arrays(
                [column.combine_chunks() for column in table.columns],
                schema=table.schema,
            )
            pq.write_table(
                table.take(permutation),
                path,
                compression=self.compression,
                row_group_size=self.row_group_rows,
                use_dictionary=True,
            )
            self.files[representation].append(
                {
                    "path": str(path.relative_to(self.output_dir)),
                    "rows": rows,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        self.shard_index += 1
        self.written_rows += rows
        log.info(
            "Wrote aligned %s shard %s with %s rows",
            self.split,
            stem,
            f"{rows:,}",
        )


def encode_batch(
    *,
    handle: h5py.File,
    event_slice: slice,
    args: argparse.Namespace,
    config: dict,
    collections: dict,
    specs: list[TokenizerSpec],
    preprocessors: dict[str, object],
    models: dict[str, dict],
    device: torch.device,
) -> dict[str, dict]:
    """Encode one batch with every tokenizer.

    Each object is read from the H5 once.  Each distinct joblib is applied
    once and shared by the tokenizers that use it.  ``preprocessors`` maps a
    joblib path to the loaded transformer.

    Returns {tokenizer: {object: (indices, mask, preprocessed_features)}}.
    """
    encoded = {spec.name: {} for spec in specs}
    for object_name in args.object_order:
        raw_csts, object_mask = flat_export.read_collection_batch(
            handle,
            collections[object_name],
            event_slice,
            num_objects=args.num_objects,
            global_mask_input=config.get("mask_input"),
        )
        preprocessed = {}
        for spec in specs:
            joblib_path = spec.preprocessing[object_name]
            if joblib_path not in preprocessed:
                csts = flat_export.apply_object_preprocessing(
                    raw_csts,
                    object_mask,
                    preprocessors[joblib_path],
                    object_name,
                )
                if not torch.isfinite(csts[object_mask]).all():
                    raise ValueError(
                        f"{object_name} saved preprocessing produced non-finite valid features"
                    )
                preprocessed[joblib_path] = csts
            csts = preprocessed[joblib_path]
            indices = flat_export.encode_object_batch(
                models[spec.name][object_name], csts, object_mask, device
            )
            encoded[spec.name][object_name] = (indices, object_mask, csts)
    return encoded


def convert(args: argparse.Namespace) -> dict:
    conversion_module = args.conversion_module

    group_id, input_files = load_input_manifest(args.input_manifest)
    status_dir = args.output_dir / "conversion_status"
    status_path = status_dir / f"{group_id}.json"
    success_path = status_dir / f"{group_id}.SUCCESS.txt"
    if (status_path.exists() or success_path.exists()) and not args.overwrite_group:
        raise FileExistsError(
            f"Group {group_id} already has status output; use --overwrite-group"
        )
    status_dir.mkdir(parents=True, exist_ok=True)

    config = flat_export.load_data_config(args.datamodule_config)
    collections = flat_export.collection_map(config.get("object_collections") or [])
    missing_collections = sorted(set(args.object_order) - set(collections))
    if missing_collections:
        raise ValueError(f"Datamodule config is missing collections: {missing_collections}")

    device = flat_export.choose_device(args.device)
    specs, continuous_from = tokenizer_specs_from_args(args)
    names = [spec.name for spec in specs]
    representations = (*names, "continuous") if continuous_from else tuple(names)

    models = {
        spec.name: flat_export.load_models(
            spec.checkpoints, device, import_model_class(spec.model_class)
        )
        for spec in specs
    }
    preprocessors = flat_export.load_preprocessors(
        {path: path for spec in specs for path in spec.preprocessing.values()}
    )
    event_range_map = flat_export.parse_event_range_map(args.event_token_ranges)
    vocabularies = {}
    for spec in specs:
        flat_export.validate_export_inputs(
            models[spec.name],
            collections,
            args.object_order,
            {name: preprocessors[path] for name, path in spec.preprocessing.items()},
        )
        vocabularies[spec.name] = grouped_export.build_grouped_vocabulary(
            models[spec.name], args.event_token_inputs, event_range_map, args
        )
        validate_tokenizer(spec, models[spec.name], vocabularies[spec.name])
    reference = names[0]
    for name in names[1:]:
        if vocabularies[name]["event_tokens"] != vocabularies[reference]["event_tokens"]:
            raise ValueError(
                f"{reference.upper()} and {name.upper()} event-token vocabularies differ"
            )
    event_token_specs = vocabularies[reference]["event_tokens"]

    continuous_schema = None
    assembly_vocabularies = dict(vocabularies)
    if continuous_from:
        # The continuous columns are assembled in the same pass as this
        # tokenizer, from the features its joblibs produced.
        continuous_schema = build_continuous_schema(
            collections=collections,
            object_order=list(vocabularies[continuous_from]["objects"]),
            event_token_specs=event_token_specs,
            type_ids=flat_export.TYPE_IDS,
            include_decoded_q8=False,
        )
        assembly_vocabularies[continuous_from] = copy.deepcopy(
            vocabularies[continuous_from]
        )
        assembly_vocabularies[continuous_from]["continuous_schema"] = continuous_schema

    train_writer = AlignedShardWriter(
        args.output_dir,
        group_id=group_id,
        split="train",
        shard_rows=args.shard_rows,
        row_group_rows=args.row_group_rows,
        compression=args.compression,
        seed=args.seed + 1,
        representations=representations,
    )
    val_writer = AlignedShardWriter(
        args.output_dir,
        group_id=group_id,
        split="val",
        shard_rows=args.shard_rows,
        row_group_rows=args.row_group_rows,
        compression=args.compression,
        seed=args.seed + 2,
        representations=representations,
    )
    membership_digest = hashlib.sha256()
    valid_input_files, source_counts, invalid_sources = preflight_input_files(
        input_files
    )
    log.info(
        "HDF5 preflight: %s valid, %s invalid",
        len(valid_input_files),
        len(invalid_sources),
    )

    with torch.inference_mode():
        for input_file in valid_input_files:
            log.info("Processing %s", input_file.source_uri)
            with h5py.File(input_file.local_path, "r") as handle:
                full_events = flat_export.infer_n_events(handle, config)
                total_events = full_events
                if args.num_events_per_file is not None:
                    total_events = min(total_events, args.num_events_per_file)
                sample_metadata = flat_export.sample_metadata_from_handle(
                    handle,
                    input_file.source_uri,
                    metadata_source="h5",
                    atlasopenmagic_release="",
                )
                sample_metadata["source_file_events"] = full_events
                conversion_module.validate_source_metadata(
                    input_file.source_uri, sample_metadata
                )

                source_train = 0
                source_val = 0
                encoded_source = input_file.source_uri.encode("utf-8")
                membership_digest.update(len(encoded_source).to_bytes(8, "little"))
                membership_digest.update(encoded_source)

                for start in range(0, total_events, args.batch_size):
                    end = min(start + args.batch_size, total_events)
                    event_slice = slice(start, end)
                    batch_events = end - start
                    encoded = encode_batch(
                        handle=handle,
                        event_slice=event_slice,
                        args=args,
                        config=config,
                        collections=collections,
                        specs=specs,
                        preprocessors=preprocessors,
                        models=models,
                        device=device,
                    )
                    event_tokens = flat_export.read_event_token_values(
                        handle, event_token_specs, event_slice
                    )
                    event_values = flat_export.read_normalized_event_values(
                        handle, event_token_specs, event_slice
                    )

                    tables = {}
                    reference_layout = None
                    for name in names:
                        carries_continuous = name == continuous_from
                        assembled = grouped_export.assemble_grouped_rows(
                            encoded[name],
                            event_tokens,
                            batch_events,
                            assembly_vocabularies[name],
                            args,
                            event_values=event_values if carries_continuous else None,
                        )
                        tokens, mask, type_ids = assembled[:3]
                        if reference_layout is None:
                            reference_layout = (name, mask, type_ids)
                        else:
                            if not np.array_equal(reference_layout[1], mask):
                                raise ValueError(
                                    f"{reference_layout[0].upper()}/{name.upper()} sequence "
                                    f"masks differ for {input_file.source_uri} "
                                    f"events {start}:{end}"
                                )
                            if not np.array_equal(reference_layout[2], type_ids):
                                raise ValueError(
                                    f"{reference_layout[0].upper()}/{name.upper()} type IDs "
                                    f"differ for {input_file.source_uri} "
                                    f"events {start}:{end}"
                                )
                        table = grouped_export.make_grouped_table(
                            tokens,
                            mask,
                            type_ids,
                            start_index=start,
                            source_file=input_file.source_uri,
                            sample_metadata=sample_metadata,
                            write_legacy_columns=False,
                            vocabulary=assembly_vocabularies[name],
                            extra_columns=assembled[3] if carries_continuous else None,
                        )
                        if carries_continuous:
                            table, tables["continuous"] = split_tokens_and_continuous_table(
                                table,
                                token_vocabulary=vocabularies[name],
                                continuous_schema=continuous_schema,
                            )
                        tables[name] = table
                    tables = {name: tables[name] for name in representations}
                    assert_aligned_tables(tables)

                    event_indices = np.arange(start, end, dtype=np.uint64)
                    train_mask = conversion_module.train_mask(
                        input_file.source_uri, event_indices
                    )
                    val_mask = ~train_mask
                    source_train += int(train_mask.sum())
                    source_val += int(val_mask.sum())
                    membership_digest.update(event_indices.tobytes())
                    membership_digest.update(train_mask.astype(np.uint8).tobytes())

                    train_writer.add(
                        {
                            name: table.filter(pa.array(train_mask))
                            for name, table in tables.items()
                        }
                    )
                    val_writer.add(
                        {
                            name: table.filter(pa.array(val_mask))
                            for name, table in tables.items()
                        }
                    )

                source_counts[input_file.source_uri] = {
                    "available": full_events,
                    "processed": total_events,
                    "train": source_train,
                    "val": source_val,
                    "local_input_bytes": input_file.local_path.stat().st_size,
                    "status": "valid",
                }

    train_writer.finish()
    val_writer.finish()
    total_rows = train_writer.written_rows + val_writer.written_rows
    if total_rows == 0:
        raise RuntimeError(
            "Conversion produced zero rows across all input H5 files; "
            "refusing to write a success marker"
        )
    if any(item is None for item in source_counts.values()):
        raise RuntimeError("HDF5 preflight left unresolved source-count entries")
    if total_rows != sum(item["processed"] for item in source_counts.values()):
        raise RuntimeError("Written rows do not match processed H5 event count")

    manifest = {
        "format_version": 1,
        "group_id": group_id,
        "representations": list(representations),
        "conversion_config": str(args.conversion_config),
        "conversion_settings": conversion_module.manifest_settings(),
        "seed": args.seed,
        "train_fraction_requested": args.train_frac,
        "split_method": conversion_module.split_method,
        "membership_sha256": membership_digest.hexdigest(),
        "max_seq_length": args.max_seq_length,
        # <name>_vocab_size / <name>_max_quantizers for every tokenizer output.
        **{
            f"{name}_{key}": vocabularies[name][key]
            for name in names
            for key in ("vocab_size", "max_quantizers")
        },
        "tokenizers": {
            spec.name: {
                "model_class": MODEL_CLASS_ALIASES.get(spec.model_class, spec.model_class),
                "checkpoints": spec.checkpoints,
                "preprocessing": spec.preprocessing,
                "expected_spec": (
                    {name: list(value) for name, value in spec.expected_spec.items()}
                    if spec.expected_spec is not None
                    else None
                ),
                "expected_vocab_size": spec.expected_vocab_size,
            }
            for spec in specs
        },
        "continuous_source": continuous_from,
        "input_file_count": len(input_files),
        "valid_input_file_count": len(valid_input_files),
        "invalid_input_file_count": len(invalid_sources),
        "invalid_sources": invalid_sources,
        "source_counts": source_counts,
        "train_rows": train_writer.written_rows,
        "val_rows": val_writer.written_rows,
        "total_rows": total_rows,
        "outputs": {
            representation: {
                "train": train_writer.files[representation],
                "val": val_writer.files[representation],
            }
            for representation in representations
        },
    }
    if continuous_schema is not None:
        manifest["continuous_max_feature_dim"] = continuous_schema["max_feature_dim"]
    status_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    success_path.write_text(
        f"group_id={group_id}\n"
        f"total_rows={total_rows}\n"
        f"train_rows={train_writer.written_rows}\n"
        f"val_rows={val_writer.written_rows}\n"
        f"invalid_input_file_count={len(invalid_sources)}\n"
        f"membership_sha256={membership_digest.hexdigest()}\n"
    )
    return manifest


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    manifest = convert(parse_args())
    log.info(
        "Completed group %s: total=%s train=%s val=%s",
        manifest["group_id"],
        f"{manifest['total_rows']:,}",
        f"{manifest['train_rows']:,}",
        f"{manifest['val_rows']:,}",
    )


if __name__ == "__main__":
    main()
