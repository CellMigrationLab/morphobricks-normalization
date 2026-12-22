"""MorphoBricks normalization brick.

Defines and computes the per-plane statistics that normalization needs, reads
and writes their files, turns pooled statistics into normalization
parameters, and checks the images' intensities from those statistics. Other
bricks (preprocessing, patch extraction) call it; it never reads folders or
modifies source images.
"""

from ._version import __version__
from .channels import CHANNEL_ID_PATTERN, check_channel_id, check_channel_ids
from .checks import IntensityCheckSettings, intensity_checks, unchecked_channels
from .content_digest import column_chunk_bytes
from .contracts import ResolverVersionError, refuse_resolver_version
from .dtypes import UnsupportedDtypeError, default_bin_count, is_integer
from .fitting import ChannelScopeIncompleteError, Parameters, fit, scope_incomplete
from .histogram import (
    HistogramTail,
    PlaneHistogram,
    compute_block_histogram,
    compute_plane_histogram,
    histogram_with_range_check,
)
from .issues import Issue
from .normalization import (
    NormalizationParameters,
    min_max,
    percentile_range,
    robust_z_score,
    z_score,
)
from .normalization_request import NormalizationRequest, resolve_normalization_request
from .parquet_io import (
    PlaneHistogramTable,
    content_sha256,
    read_plane_histogram_table,
    read_plane_histograms,
    read_with_content_sha256,
    write_plane_histograms,
)
from .pooling import (
    NoValidPixelsError,
    PooledHistogram,
    PooledStatistics,
    WeightedHistogram,
    merge_counts,
    pooled_statistics,
)
from .ranges import (
    DEFAULT_PERCENTILE,
    HistogramSettings,
    IncompatibleRangeChecksError,
    RangeCheck,
    range_check_issues,
)
from .records import (
    SINGLE,
    ChannelMeasurementError,
    ChannelMeasurementFailure,
    PlaneRecord,
    check_measurements,
    group_records,
    make_plane_id,
    parse_plane_id,
)
from .regions import EMPTY_REGION, RegionMaskError, check_region
from .repeat_comparison import RepeatComparison, compare_repeats
from .rgb import RGB_CHANNELS, apply_rgb, check_rgb, rgb_percentile
from .scope_words import canonical_scope
from .scopes import group_key, group_name, scope_groups
from .settings import MethodNotAllowedError, NormalizationSettings, check_settings
from .summaries import (
    ImageSummary,
    IncompatibleSummariesError,
    image_summaries,
    iter_image_summaries,
    saturated_count,
    summary_columns,
)
from .table_format import (
    OUTPUT_FILENAME,
    SCHEMA_VERSION,
    CsvFormatError,
    PlaneHistogramsError,
)
from .table_rows import TableCheckState, check_batch_records
from .time_series import (
    TimeSeriesError,
    brightness_trend,
    equalise_brightness,
    frame_means,
    match_histograms,
)

__all__ = [
    "CHANNEL_ID_PATTERN",
    "DEFAULT_PERCENTILE",
    "EMPTY_REGION",
    "OUTPUT_FILENAME",
    "RGB_CHANNELS",
    "SCHEMA_VERSION",
    "SINGLE",
    "ChannelMeasurementError",
    "ChannelMeasurementFailure",
    "ChannelScopeIncompleteError",
    "CsvFormatError",
    "HistogramSettings",
    "HistogramTail",
    "ImageSummary",
    "IncompatibleRangeChecksError",
    "IncompatibleSummariesError",
    "IntensityCheckSettings",
    "Issue",
    "MethodNotAllowedError",
    "NoValidPixelsError",
    "NormalizationParameters",
    "NormalizationRequest",
    "NormalizationSettings",
    "Parameters",
    "PlaneHistogram",
    "PlaneHistogramTable",
    "PlaneHistogramsError",
    "PlaneRecord",
    "PooledHistogram",
    "PooledStatistics",
    "RangeCheck",
    "RegionMaskError",
    "RepeatComparison",
    "ResolverVersionError",
    "TableCheckState",
    "TimeSeriesError",
    "UnsupportedDtypeError",
    "WeightedHistogram",
    "__version__",
    "apply_rgb",
    "brightness_trend",
    "canonical_scope",
    "check_batch_records",
    "check_channel_id",
    "check_channel_ids",
    "check_measurements",
    "check_region",
    "check_rgb",
    "check_settings",
    "column_chunk_bytes",
    "compare_repeats",
    "compute_block_histogram",
    "compute_plane_histogram",
    "content_sha256",
    "default_bin_count",
    "equalise_brightness",
    "fit",
    "frame_means",
    "group_key",
    "group_name",
    "group_records",
    "histogram_with_range_check",
    "image_summaries",
    "iter_image_summaries",
    "intensity_checks",
    "is_integer",
    "make_plane_id",
    "match_histograms",
    "merge_counts",
    "min_max",
    "parse_plane_id",
    "percentile_range",
    "pooled_statistics",
    "range_check_issues",
    "read_plane_histogram_table",
    "read_plane_histograms",
    "read_with_content_sha256",
    "refuse_resolver_version",
    "resolve_normalization_request",
    "rgb_percentile",
    "robust_z_score",
    "saturated_count",
    "scope_groups",
    "scope_incomplete",
    "summary_columns",
    "unchecked_channels",
    "write_plane_histograms",
    "z_score",
]
