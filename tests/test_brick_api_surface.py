"""The API surface the other bricks use (#123): every name they import, at the path they use.

Generated from the consumers' actual imports of ``morphobricks_normalization``: an AST scan of
every ``.py`` file (``src``, ``tests``, ``tools``) and notebook for ``import`` and
``from ... import`` statements, attribute reads on the imported package or submodule, and dotted
names in strings (``monkeypatch.setattr``): ``tools/api_surface_scan.py``. The release-wave
consumers were scanned again at their ``main`` on 7 December 2026 (L40); the others keep their
scan of 6 December 2026:

- CellPatcher ``814e6e7`` (7 December)
- MorphoFeature ``c4b4073`` (7 December)
- MorphoCoverage ``a3d95c8`` (7 December)
- morphobricks-preprocessing ``2051257`` (7 December, unchanged since 6 December; two entries
  the first scan gave it, ``contracts`` as a module and ``stain.check_options``, are in none of
  its files and were removed)
- MorphoEmbed ``21e456f``, MorphoObjects ``6d73065``, MorphoRelate ``a36958e``,
  fiberfeatures ``11a4a5c`` (6 December)

A name removed or moved, or a pinned signature changed, fails here. Such a change breaks a
calling brick: it needs the owner's approval, a plan §12 entry and a **Breaking** CHANGELOG
entry, with this test updated in the same change. A name may be added freely; regenerate the
table when a consumer starts importing a new one.
"""

from __future__ import annotations

import importlib
import inspect

import pytest

PACKAGE = "morphobricks_normalization"

# Module path as the consumers write it -> {name: the bricks that import it there}.
# ``None`` as the name: the module itself is imported (``import x`` or ``from pkg import x``).
CP, ME, MF, MO, MR, MC, FF, PP = (
    "CellPatcher",
    "MorphoEmbed",
    "MorphoFeature",
    "MorphoObjects",
    "MorphoRelate",
    "MorphoCoverage",
    "fiberfeatures",
    "preprocessing",
)
SURFACE: dict[str, dict[str | None, tuple[str, ...]]] = {
    PACKAGE: {
        None: (CP, ME, MF, PP),
        "__version__": (PP,),
        "ChannelScopeIncompleteError": (CP,),
        "NormalizationParameters": (CP, ME),
        "NormalizationSettings": (CP, ME, MF, PP),
        "OUTPUT_FILENAME": (CP,),
        "Parameters": (CP,),
        "PlaneHistogram": (CP,),
        "PlaneHistogramsError": (CP,),
        "PlaneRecord": (CP,),
        "PooledHistogram": (CP, ME, MF),
        "SINGLE": (ME,),
        "compute_plane_histogram": (CP, ME, MF, PP),
        "content_sha256": (CP, PP),
        "default_bin_count": (PP,),
        "fit": (CP, MF, PP),
        "group_key": (CP,),
        "group_name": (CP,),
        "min_max": (MF,),
        "percentile_range": (CP, ME),
        "read_plane_histogram_table": (CP, PP),
        "robust_z_score": (MF,),
        "scope_groups": (CP, MF, PP),
        "write_plane_histograms": (CP,),
        "z_score": (MF,),
    },
    f"{PACKAGE}.channels": {
        "CHANNEL_ID_PATTERN": (FF,),
        "check_channel_id": (PP,),
        "check_channel_ids": (CP, PP),
    },
    f"{PACKAGE}.checks": {
        "IntensityCheckSettings": (PP,),
        "intensity_checks": (PP,),
        "unchecked_channels": (PP,),
    },
    f"{PACKAGE}.contracts": {
        "ResolverVersionError": (CP, MO, MR, PP),
        "refuse_resolver_version": (CP, ME, MF, MO, MR, FF, PP),
    },
    f"{PACKAGE}.csv_io": {"SCHEMA_VERSION": (PP,)},
    f"{PACKAGE}.dtypes": {
        "MAX_BIN_COUNT": (PP,),
        "MIN_FLOAT_BIN_COUNT": (PP,),
        "UnsupportedDtypeError": (MR, PP),
        "check_supported": (PP,),
        "default_bin_count": (PP,),
        "is_integer": (MR, PP),
        "validate_bin_count": (PP,),
    },
    f"{PACKAGE}.fitting": {
        "ChannelScopeIncompleteError": (MF, PP),
        "fit": (PP,),
    },
    f"{PACKAGE}.histogram": {
        "PlaneHistogram": (MR, PP),
        "compute_block_histogram": (PP,),
        "compute_plane_histogram": (MR, PP),
        "estimate_histogram_memory": (PP,),
        "histogram_with_range_check": (PP,),
    },
    f"{PACKAGE}.issues": {
        "CHANNEL_WITHOUT_FINITE_PIXELS": (PP,),
        "IMAGE_INTENSITY_OUTLIER": (PP,),
        "Issue": (PP,),
        "NO_INTENSITY_SPREAD": (PP,),
        "REPEAT_INTENSITY_SHIFT": (PP,),
        "SATURATED_IMAGE": (PP,),
    },
    f"{PACKAGE}.normalization": {"NORMAL_CONSISTENCY": (PP,)},
    f"{PACKAGE}.optical_density": {
        "check_white": (PP,),
        "optical_density": (PP,),
    },
    f"{PACKAGE}.parquet_io": {
        None: (PP,),
        "content_sha256": (PP,),
        "read_plane_histogram_table": (PP,),
        "read_plane_histograms": (PP,),
        "read_with_content_sha256": (PP,),
        "write_plane_histograms": (PP,),
    },
    f"{PACKAGE}.pooling": {
        "NoValidPixelsError": (MF, PP),
        "PooledHistogram": (PP,),
    },
    f"{PACKAGE}.ranges": {
        "DEFAULT_ROBUST_QUANTILES": (PP,),
        "HISTOGRAM_RANGES": (PP,),
        "HistogramSettings": (CP, MF, PP),
        "RangeCheck": (PP,),
        "range_check_issues": (PP,),
    },
    f"{PACKAGE}.records": {
        "LEVELS": (PP,),
        "PlaneRecord": (MF, PP),
        "SINGLE": (CP, MC, PP),
        "group_records": (PP,),
    },
    f"{PACKAGE}.regions": {
        None: (FF,),
        "EMPTY_REGION": (FF,),
        "RegionMaskError": (CP, ME, MF, MO, MR, FF),
        "check_region": (CP, ME, MF, MO, MR, FF, PP),
    },
    f"{PACKAGE}.rgb": {
        "RGB_CHANNELS": (CP,),
        "check_rgb": (CP, PP),
    },
    f"{PACKAGE}.scalar_inputs": {"rgb_yxc": (PP,)},
    f"{PACKAGE}.scope_words": {
        None: (CP,),
        "DEFAULT_SCOPE": (CP,),
        "SCOPES": (CP,),
        "canonical_scope": (CP,),
    },
    f"{PACKAGE}.scopes": {"group_name": (MF, PP)},
    f"{PACKAGE}.settings": {
        "DEFAULT_PERCENTILE": (CP, ME),
        "NormalizationSettings": (PP,),
        "PARTIAL_CHANNELS": (PP,),
        "load_settings": (CP,),
        "request_parameters": (CP,),
    },
    f"{PACKAGE}.stain": {
        None: (FF, MF, PP),
        "PRESETS": (FF, PP),
        "PRESETS_BY_MODALITY": (FF,),
        "check_options": (FF,),
        "to_scalar": (FF, PP),
    },
    f"{PACKAGE}.summaries": {
        "ImageSummary": (PP,),
        "image_summaries": (PP,),
    },
    f"{PACKAGE}.table_format": {
        "EARLIER_FILENAME": (PP,),
        "OUTPUT_FILENAME": (MF, PP),
        "PlaneHistogramsError": (PP,),
        "SCHEMA_VERSION": (MF, PP),
        "channel_columns": (PP,),
        "header_channels": (PP,),
    },
}
ENTRIES = [(module, name) for module, names in SURFACE.items() for name in names]

# A method a consumer reaches by its dotted name (CellPatcher's monkeypatch of the legacy apply).
METHODS = [("NormalizationParameters", "apply")]

# The helpers whose signatures are pinned (contract §3.6, Spec ADR 0005): the region checker of
# every brick, the one constructor of RESOLVER_VERSION_UNSUPPORTED, the three optical-density
# helpers already pinned with their behaviour in tests/test_stable_od_api.py, and the three
# functions of contract §2.3 that replaced private names (roadmap GR1). The modules use
# postponed evaluation of annotations, so the annotations are the source text.
SIGNATURES = {
    f"{PACKAGE}.regions.check_region": (
        "(mask: 'object', shape: 'tuple[int, int]', *, name: 'str') -> 'np.ndarray'"
    ),
    f"{PACKAGE}.contracts.refuse_resolver_version": (
        "(found: 'object', supported: 'Iterable[int]') -> 'ResolverVersionError'"
    ),
    f"{PACKAGE}.optical_density.optical_density": (
        "(rgb: 'np.ndarray', white: 'np.ndarray') -> 'tuple[np.ndarray, float]'"
    ),
    f"{PACKAGE}.optical_density.check_white": "(white: 'object') -> 'np.ndarray'",
    f"{PACKAGE}.scalar_inputs.rgb_yxc": "(pixels: 'np.ndarray', axes: 'str') -> 'np.ndarray'",
    # The public names of the helpers preprocessing reads the table in parts with (GR1).
    f"{PACKAGE}.content_digest.column_chunk_bytes": "(chunk: 'object', kind: 'str') -> 'bytes'",
    f"{PACKAGE}.count_merge.merge_counts": (
        "(values: 'list[np.ndarray]', counts: 'list[np.ndarray]') "
        "-> 'tuple[np.ndarray, np.ndarray]'"
    ),
    f"{PACKAGE}.table_rows.check_batch_records": (
        "(batch: 'object', ids: 'tuple[str, ...]', path: 'object', start: 'int', "
        "state: 'TableCheckState') -> 'list[PlaneRecord]'"
    ),
}


# The methods CellPatcher calls on fitted parameters (patch_normalization.py at 814e6e7), and
# the legacy apply: pinned with the keyword-only ``clip`` #133 added (L40), so a moved or renamed
# argument fails here before it fails in a calling brick.
METHOD_SIGNATURES = {
    "NormalizationParameters.apply": (
        "(self, pixels: 'np.ndarray', *, clip: 'tuple[float, float] | None' = None, "
        "dtype: 'np.dtype | type' = <class 'numpy.float32'>) -> 'np.ndarray'"
    ),
    "Parameters.apply": (
        "(self, pixels: 'np.ndarray', *, channel_axis: 'int | None' = None, "
        "channels: 'Iterable[str] | None' = None, clip: 'tuple[float, float] | None' = None) "
        "-> 'np.ndarray'"
    ),
    "Parameters.unapply": (
        "(self, values: 'np.ndarray', *, channel_axis: 'int | None' = None, "
        "channels: 'Iterable[str] | None' = None) -> 'np.ndarray'"
    ),
    "Parameters.select": "(self, channels: 'Iterable[str]') -> 'Parameters'",
    "Parameters.from_columns": (
        "(columns: 'Mapping[str, Any]', settings: 'NormalizationSettings') -> 'Parameters'"
    ),
    "Parameters.to_columns": "(self) -> 'dict[str, str]'",
}


@pytest.mark.parametrize("dotted", sorted(METHOD_SIGNATURES))
def test_the_methods_bricks_call_keep_their_signatures(dotted):
    owner, method = dotted.split(".")
    function = getattr(getattr(importlib.import_module(PACKAGE), owner), method)
    assert str(inspect.signature(function)) == METHOD_SIGNATURES[dotted]


@pytest.mark.parametrize(("module_name", "name"), ENTRIES, ids=lambda value: str(value))
def test_every_name_a_brick_imports_exists_at_its_path(module_name, name):
    module = importlib.import_module(module_name)
    if name is None:  # ``from pkg import module`` must give the module, not a shadowing name
        parent, _, child = module_name.rpartition(".")
        if parent:
            assert getattr(importlib.import_module(parent), child) is module
        return
    assert hasattr(module, name), (
        f"{module_name}.{name} is imported by {SURFACE[module_name][name]}"
    )
    exported = getattr(module, "__all__", None)
    if exported is not None:  # a module that lists its interface lists every name bricks use
        assert name in exported, f"{name} is missing from {module_name}.__all__"


def test_every_root_name_is_in_the_package_all():
    package = importlib.import_module(PACKAGE)
    root = [name for name in SURFACE[PACKAGE] if name is not None]
    assert sorted(set(root) - set(package.__all__)) == []


@pytest.mark.parametrize(("owner", "method"), METHODS)
def test_the_methods_bricks_reach_by_name_exist(owner, method):
    assert callable(getattr(getattr(importlib.import_module(PACKAGE), owner), method))


def test_names_imported_from_two_paths_are_one_object():
    # The re-exports are the same objects, so a brick importing from either path sees one rule.
    pairs = [(PACKAGE, module, name) for module in SURFACE for name in SURFACE[module]]
    for root, module_name, name in pairs:
        if module_name == root or name is None or name not in SURFACE[root]:
            continue
        here = getattr(importlib.import_module(module_name), name)
        assert getattr(importlib.import_module(root), name) is here, (module_name, name)


@pytest.mark.parametrize("dotted", sorted(SIGNATURES))
def test_the_cross_brick_helpers_signatures_are_pinned(dotted):
    module_name, name = dotted.rsplit(".", 1)
    function = getattr(importlib.import_module(module_name), name)
    assert function.__module__ == module_name  # defined there, not re-exported from elsewhere
    assert str(inspect.signature(function)) == SIGNATURES[dotted]
