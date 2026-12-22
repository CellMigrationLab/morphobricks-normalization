"""Per-image intensity summaries from ``plane_histograms.parquet`` rows (contract §7.1, N38).

One :class:`ImageSummary` per image pools all its Z and T planes, channel by
channel, with the group statistics of contract §1.2.3: the median and the low
and high percentiles are inverse-CDF percentiles of the pooled histogram
(:class:`~morphobricks_normalization.pooling.PooledHistogram`), exact for 8- and
16-bit histograms. Images are never read.

The saturated fraction counts the pixels equal to the pixel type's maximum, with
:func:`saturated_count`. It is known exactly only for integer planes, and only
when the maximum value is in a bin (or a robust-range tail, contract §1.4) of its
own; a plane whose maximum stays below the type's maximum has no saturated pixel
whatever its binning. Otherwise the fraction is blank (None); floating-point
pixels have no saturation level at all. :func:`saturated_count` also takes the
camera's significant bits (issue #120).

:meth:`ImageSummary.to_row` gives the columns of contract §7.1, channels in
CellProfiler-style columns named by canonical channel ID (N41, N42 as amended by
ADR 0003 HV2), for the calling brick to show or write; the library writes no file
(N50). Images of one experiment may have different channels; each summary holds
the channels of its image, and a channel the image does not have has no value
(blank in a table), never zero.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import groupby
from typing import Any

import numpy as np

from .channels import check_channel_ids
from .dtypes import is_integer
from .float_text import positive_zero
from .histogram import PlaneHistogram
from .pooling import NoValidPixelsError, PooledHistogram
from .records import PlaneRecord, duplicate_planes, same_channels_per_image
from .settings import DEFAULT_PERCENTILE
from .table_format import channel_column

SHARED_COLUMNS = (
    "source_relative_path",
    "condition",
    "biological_repeat",
    "technical_repeat",
    "image_file",
)
# Per-channel columns as <Category>_<Feature>; the channel token is appended by
# channel_column.
SUMMARY_FEATURES = (
    "Intensity_MedianIntensity",
    "Intensity_LowPercentile",
    "Intensity_HighPercentile",
    "Intensity_SaturatedFraction",
    "Histogram_Exact",
)


class IncompatibleSummariesError(ValueError):
    """Raised for image summaries that cannot be compared or pooled with each other.

    Different percentile definitions or pixel types make the values measure different
    things, and per-channel values without one value per channel describe no channel;
    nothing is converted or guessed.
    """


@dataclass(frozen=True)
class ImageSummary:
    """Intensity summary of one image, all Z and T planes pooled per channel.

    Attributes
    ----------
    source_relative_path, condition, biological_repeat, technical_repeat
        The image's shared columns, as in ``plane_histograms.parquet``.
    dtype
        Pixel type of the image.
    percentile
        ``(low, high)`` in percent: the percentiles held by ``p_low`` and ``p_high``.
    channels
        The canonical channel IDs of the image, sorted; the per-channel values below
        follow this order.
    median, p_low, p_high
        One value per channel; None for a channel without finite pixels.
    saturated_fraction
        Per channel, the pixels equal to the pixel type's maximum over the valid
        pixels; None for float images, for a maximum that shares its bin with
        other values, and for a channel without finite pixels.
    exact
        Per channel, whether every pooled histogram was exact
        (``max_representative_error == 0``); None for a channel without finite
        pixels, which has no statistics to be exact (issue #57).
    """

    source_relative_path: str
    condition: str
    biological_repeat: str
    technical_repeat: str
    dtype: np.dtype
    percentile: tuple[float, float]
    channels: tuple[str, ...]
    median: tuple[float | None, ...]
    p_low: tuple[float | None, ...]
    p_high: tuple[float | None, ...]
    saturated_fraction: tuple[float | None, ...]
    exact: tuple[bool | None, ...]

    def __post_init__(self) -> None:
        """Refuse per-channel tuples of different lengths, or none (issue #56)."""
        channels = check_channel_ids(self.channels, f"Image {self.source_relative_path}")
        if list(channels) != sorted(channels):
            raise IncompatibleSummariesError(
                f"Image {self.source_relative_path}: its channels {list(channels)} are not in "
                "sorted order. Build the summary with image_summaries()."
            )
        object.__setattr__(self, "channels", channels)
        lengths = {
            name: len(getattr(self, name))
            for name in ("channels", "median", "p_low", "p_high", "saturated_fraction", "exact")
        }
        if len(set(lengths.values())) > 1 or lengths["median"] == 0:
            found = ", ".join(f"{name}: {n}" for name, n in lengths.items())
            raise IncompatibleSummariesError(
                f"Image {self.source_relative_path}: its per-channel values do not have one "
                f"entry per channel ({found}), so the channels of the image are not defined. "
                "Give channels, median, p_low, p_high, saturated_fraction and exact the same, "
                "non-zero length, or build the summary with image_summaries()."
            )

    @property
    def image_file(self) -> str:
        """File name of the image."""
        return self.source_relative_path.rsplit("/", 1)[-1]

    @property
    def channel_count(self) -> int:
        """Number of channels of the image."""
        return len(self.median)

    def to_row(self) -> dict[str, Any]:
        """Return the columns of contract §7.1, in order.

        The shared columns as text, then for each channel of the image, in sorted ID
        order, the median, low and high percentiles and saturated fraction as floats
        (None for a blank; ``-0.0`` as ``0.0``, #105) and ``Histogram_Exact_<ID>`` as a
        bool (None for a channel without finite pixels). Channels the image does not have
        are not in the row; a table of the experiment (:func:`summary_columns`) leaves them
        blank, for example ``csv.DictWriter(..., restval="")``. A list of rows can be passed to
        ``pandas.DataFrame`` or ``csv.DictWriter``.
        """
        row: dict[str, Any] = {
            "source_relative_path": self.source_relative_path,
            "condition": self.condition,
            "biological_repeat": self.biological_repeat,
            "technical_repeat": self.technical_repeat,
            "image_file": self.image_file,
        }
        for k, channel in enumerate(self.channels):
            values = (
                positive_zero(self.median[k]),
                positive_zero(self.p_low[k]),
                positive_zero(self.p_high[k]),
                positive_zero(self.saturated_fraction[k]),
                self.exact[k],
            )
            for feature, value in zip(SUMMARY_FEATURES, values, strict=True):
                row[channel_column(feature, channel)] = value
        return row


def summary_columns(channel_ids: Iterable[str]) -> list[str]:
    """Column names of a table of :meth:`ImageSummary.to_row` rows of these channels.

    ``channel_ids`` are the experiment's channel IDs (sorted here), as for the header
    of ``plane_histograms.parquet``.
    """
    ids = sorted(check_channel_ids(channel_ids, "summary_columns"))
    return [
        *SHARED_COLUMNS,
        *(channel_column(feature, channel) for channel in ids for feature in SUMMARY_FEATURES),
    ]


def image_summaries(
    records: Iterable[PlaneRecord], percentile: tuple[float, float] = DEFAULT_PERCENTILE
) -> list[ImageSummary]:
    """Summarize every image of ``plane_histograms.parquet``, all Z and T planes pooled.

    Parameters
    ----------
    records
        Rows of the statistics file (one XYC plane each).
    percentile
        ``(low, high)`` in percent for ``p_low`` and ``p_high``,
        ``0 <= low < high <= 100``; default ``(1.0, 99.8)``.

    Returns
    -------
    list of ImageSummary
        One per image, sorted by condition, biological repeat, technical repeat
        and path.

    Raises
    ------
    ValueError
        For invalid percentiles, a source file listed under two sets of labels (as
        :func:`iter_image_summaries`), rows that repeat a ``plane_id``, or an image whose
        planes list different channels.
    IncompatibleSummariesError
        For an image whose Z or T planes have different pixel types (issue #54).
    """
    low, high = _check_percentile(percentile)
    records = list(records)
    duplicate_planes(records, "These rows")
    same_channels_per_image(records, "These rows")
    images: dict[tuple[str, ...], list[PlaneRecord]] = {}
    labels_of_path: dict[str, tuple[str, ...]] = {}
    for record in records:
        key = record.group_key("image")
        # As iter_image_summaries (#129): one file under two sets of labels is refused.
        if labels_of_path.setdefault(key[-1], key[:-1]) != key[:-1]:
            _refuse_two_labels(key[-1])
        images.setdefault(key, []).append(record)
    return [_summary(planes, (low, high)) for _, planes in sorted(images.items())]


def check_same_percentiles(summaries: list[ImageSummary]) -> None:
    """Refuse summaries of different percentile definitions, for the intensity checks (#55)."""
    by_definition: dict[tuple[float, float], list[str]] = {}
    for s in summaries:
        by_definition.setdefault(tuple(s.percentile), []).append(s.source_relative_path)
    if len(by_definition) > 1:
        parts = []
        for (low, high), names in sorted(by_definition.items()):
            shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            parts.append(f"percentiles ({low:g}, {high:g}): {shown}")
        raise IncompatibleSummariesError(
            f"These images have summaries with different percentile definitions "
            f"({'; '.join(parts)}). Values at different percentiles are different measurements and "
            "cannot be compared. Summarize every "
            "image with one percentile pair, with image_summaries(records, percentile=...)."
        )


def summary_order(summary: ImageSummary) -> tuple[str, ...]:
    """Return the order of image_summaries: labels from the top down, then the path."""
    return (
        summary.condition,
        summary.biological_repeat,
        summary.technical_repeat,
        summary.source_relative_path,
    )


def _check_percentile(percentile: tuple[float, float]) -> tuple[float, float]:
    low, high = (float(q) for q in percentile)
    if not 0 <= low < high <= 100:
        raise ValueError(f"Expected 0 <= low < high <= 100; got low={low}, high={high}.")
    return low, high


def iter_image_summaries(
    records: Iterable[PlaneRecord], percentile: tuple[float, float] = DEFAULT_PERCENTILE
) -> Iterator[ImageSummary]:
    """Summarize images one at a time from rows grouped by image, in bounded memory (issue #58).

    The streaming counterpart of :func:`image_summaries`: it holds only the planes of the
    image being read, emits its :class:`ImageSummary` when the next image starts, and drops
    its histograms. Each summary equals the one :func:`image_summaries` gives for that image.

    Precondition: all Z and T rows of an image are contiguous (next to each other in
    ``records``). Rows are never sorted or staged here, so input that breaks the precondition is
    refused, not summarized from part of an image. Summaries come in the order the images first
    appear, which is the order of :func:`image_summaries` when the rows are already sorted by
    condition, biological repeat, technical repeat and path.

    Parameters
    ----------
    records
        Rows of the statistics file (one XYC plane each), grouped by image.
    percentile
        ``(low, high)`` in percent, ``0 <= low < high <= 100``; default ``(1.0, 99.8)``.

    Yields
    ------
    ImageSummary
        One per image.

    Raises
    ------
    ValueError
        At the call, for invalid percentiles. While iterating: for an image whose rows are not
        contiguous, a source file listed under two sets of labels, rows that repeat a
        ``plane_id``, or an image whose planes list different channels.
    IncompatibleSummariesError
        For an image whose Z or T planes have different pixel types (issue #54).

    Notes
    -----
    Whether the rows are valid is only known as they are read, so an
    error can come after earlier summaries were emitted. Those summaries are valid on their
    own, but a run that ended with an error is incomplete: discard its output; do not publish
    it as the result for the experiment. :func:`image_summaries` validates every row before
    returning anything.
    """
    low, high = _check_percentile(percentile)
    return _stream_summaries(records, (low, high))


def _stream_summaries(
    records: Iterable[PlaneRecord], percentile: tuple[float, float]
) -> Iterator[ImageSummary]:
    """Group rows by adjacent image, check each group and yield its summary."""
    seen_keys: set[tuple[str, ...]] = set()
    labels_of_path: dict[str, tuple[str, ...]] = {}
    for key, group in groupby(records, key=lambda r: r.group_key("image")):
        planes = list(group)
        path = key[-1]
        if key in seen_keys:
            raise ValueError(
                f"The rows of image {path} are not together: other images come between its "
                "planes. The streaming summary reads one image at a time and never reorders "
                "rows, so it cannot pool them. Sort the rows by condition, biological repeat, "
                "technical repeat and path, or use image_summaries()."
            )
        seen_keys.add(key)
        if labels_of_path.setdefault(path, key[:-1]) != key[:-1]:
            _refuse_two_labels(path)
        duplicate_planes(planes, "These rows")
        same_channels_per_image(planes, "These rows")
        yield _summary(planes, percentile)
        del planes


def _refuse_two_labels(path: str) -> None:
    """Refuse a source file whose planes carry two sets of condition or repeat labels."""
    raise ValueError(
        f"The source file {path} appears under different condition or repeat labels, "
        "so which image its planes belong to is not defined. Correct the labels, or run "
        "the preprocessing brick again on this experiment."
    )


def _check_one_dtype(planes: list[PlaneRecord]) -> None:
    """Refuse an image whose Z/T planes have different pixel types (issue #54)."""
    by_dtype: dict[str, list[str]] = {}
    for plane in sorted(planes, key=lambda r: (r.t, r.z)):
        by_dtype.setdefault(str(plane.histograms[0].dtype), []).append(plane.plane_id)
    if len(by_dtype) > 1:
        parts = "; ".join(f"{dtype}: {', '.join(ids)}" for dtype, ids in sorted(by_dtype.items()))
        raise IncompatibleSummariesError(
            f"Image {planes[0].source_relative_path} has planes of different pixel types "
            f"({parts}). The saturated fraction and the pooled statistics need one pixel type "
            "per image, and the pixel types are not converted. Save the planes of the image "
            "with one pixel type, then run the preprocessing brick again."
        )


def _summary(planes: list[PlaneRecord], percentile: tuple[float, float]) -> ImageSummary:
    """Pool the planes of one image, channel by channel ID."""
    _check_one_dtype(planes)
    first = planes[0]
    channels = tuple(sorted(first.channels))
    median, p_low, p_high, saturated, exact = [], [], [], [], []
    for channel in channels:
        histograms = [plane.channel_histogram(channel) for plane in planes]
        try:
            pooled = PooledHistogram(histograms)
        except NoValidPixelsError:
            # A channel without finite pixels has no statistics; its values stay blank,
            # exactness included: nothing was measured that could be exact (issue #57).
            for values in (median, p_low, p_high, saturated, exact):
                values.append(None)
            continue
        median.append(pooled.median)
        p_low.append(pooled.percentile(percentile[0]))
        p_high.append(pooled.percentile(percentile[1]))
        saturated.append(_saturated_fraction(histograms, pooled.pixel_count))
        exact.append(pooled.max_representative_error == 0)
    return ImageSummary(
        source_relative_path=first.source_relative_path,
        condition=first.condition,
        biological_repeat=first.biological_repeat,
        technical_repeat=first.technical_repeat,
        dtype=first.histograms[0].dtype,
        percentile=percentile,
        channels=channels,
        median=tuple(median),
        p_low=tuple(p_low),
        p_high=tuple(p_high),
        saturated_fraction=tuple(saturated),
        exact=tuple(exact),
    )


def saturated_count(histogram: PlaneHistogram, significant_bits: int | None = None) -> int | None:
    """Return the saturated pixels of an integer plane's histogram; None if the bins cannot tell.

    A pixel is saturated when it is at or above the saturation level: ``2**significant_bits - 1``
    when ``significant_bits`` is given (a 12-bit camera stored in uint16: 4095), capped at the
    pixel type's maximum, else the pixel type's maximum (the definition of MorphoRelate's
    ``raw_ranges.saturation_level`` and ``count_at_or_above``, issue #120).

    Parameters
    ----------
    histogram
        The histogram of one integer plane.
    significant_bits
        The bits the camera filled, from 1 to the pixel type's bits; None for the pixel type's
        maximum.

    Returns
    -------
    int or None
        The exact number of pixels at or above the level: 0 when the plane's maximum is below
        it. None when a bin, or a tail of a robust range (contract §1.4), holds the level
        together with lower values, so the count is not known from the histogram; one bin per
        value always gives the count.

    Raises
    ------
    ValueError
        For a float histogram (floats have no saturation level), or ``significant_bits`` that is
        not a whole number from 1 to the pixel type's bits.
    """
    dtype = np.dtype(histogram.dtype)
    if not is_integer(dtype):
        raise ValueError(
            f"A {dtype} histogram has no saturated pixels: floating-point pixels have no "
            "saturation level. Count saturation on integer planes only."
        )
    info = np.iinfo(dtype)
    level = int(info.max)
    if significant_bits is not None:
        if (
            isinstance(significant_bits, bool)
            or not isinstance(significant_bits, (int, np.integer))
            or not 1 <= significant_bits <= info.bits
        ):
            raise ValueError(
                f"significant_bits must be a whole number from 1 to {info.bits} for {dtype} "
                f"pixels; got {significant_bits!r}. Give the bits the camera filled, or None "
                "for the pixel type's maximum."
            )
        level = min(2 ** int(significant_bits) - 1, level)
    return _count_at_or_above(histogram, level)


def _count_at_or_above(histogram: PlaneHistogram, level: int) -> int | None:
    """Return the pixels at or above ``level``; None if a bin or tail holds lower values too."""
    if histogram.is_empty or histogram.pixel_max < level:
        return 0
    if histogram.pixel_min >= level:
        return histogram.valid_pixel_count
    total = 0
    if not histogram.overflow.is_empty:
        # The overflow holds whole numbers from binning_max + 1 up to pixel_max >= level.
        if histogram.binning_max + 1 < level:
            return None
        total += histogram.overflow.count
    if not histogram.underflow.is_empty and histogram.binning_min > level:
        # The underflow holds pixel_min < level up to binning_min - 1 >= level.
        return None
    if histogram.binning_max < level:
        return total  # Every bin lies below the level.
    first, last = histogram._integer_bin_limits
    if isinstance(first, np.ndarray):
        # The bins are in order: those from ``reached`` on hold only values at or above the
        # level, and of those before it only the last can hold the level itself. Here
        # binning_min <= level <= binning_max, so the offset fits int64.
        offset = level - histogram.binning_min
        reached = int(np.searchsorted(first, offset))
        if reached and histogram.counts[reached - 1] and last[reached - 1] >= offset:
            return None
        return total + int(histogram.counts[reached:].sum())
    # A wide 64-bit range: exact Python integers.
    limits = histogram.integer_bin_limits()
    for index in np.flatnonzero(histogram.counts)[::-1].tolist():
        low, high = limits[index]
        if low >= level:
            total += int(histogram.counts[index])
        elif high >= level:
            return None
        else:
            break
    return total


def _saturated_fraction(histograms: list[PlaneHistogram], valid_pixels: int) -> float | None:
    """Return the pixels at the type's maximum over ``valid_pixels``; None for floats or unknown."""
    if not is_integer(histograms[0].dtype):
        return None
    saturated = 0
    for hist in histograms:
        count = saturated_count(hist)
        if count is None:
            return None
        saturated += count
    return saturated / valid_pixels
