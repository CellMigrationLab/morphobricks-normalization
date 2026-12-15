"""Intensity checks (contract §7.2, N38, N51-N53)."""

from dataclasses import replace

import numpy as np
import pytest

from check_designs import (
    SHAPE,
    balanced,
    direct_summary,
    few_repeats,
    found,
    image,
    path,
    summaries_of,
    warnings_of,
)
from morphobricks_normalization import (
    SINGLE,
    ImageSummary,
    IncompatibleSummariesError,
    IntensityCheckSettings,
    Issue,
    checks,
    intensity_checks,
)
from morphobricks_normalization.normalization import NORMAL_CONSISTENCY


def test_balanced_data_with_a_treatment_effect_is_silent():
    summaries = summaries_of(balanced())
    medians = {s.condition: s.median[0] for s in summaries}
    assert medians["treated"] > 2 * medians["control"]
    assert intensity_checks(summaries) == []


def test_a_shifted_image_is_an_outlier_in_its_median_and_high_percentile():
    design = balanced()
    design["control", "2024_05_02"][3] *= 1.6
    issues = intensity_checks(summaries_of(design))
    shifted = path("control", "2024_05_02", 3)
    assert found(issues) == [("image_intensity_outlier", (shifted,), "C0")] * 2
    median, high = issues
    assert median.message.startswith(f"Image {shifted}, channel C0: its median intensity ")
    assert "the median of the other 5 images of condition 'control', biological repeat " in (
        median.message
    )
    assert high.message.startswith(f"Image {shifted}, channel C0: its 99.8th percentile ")
    assert all(issue.severity == "warning" and issue.action for issue in issues)


def test_outlier_message_gives_the_value_the_group_value_and_the_distance():
    design = balanced()
    design["treated", "2024_05_01"][0] *= 0.5
    summaries = summaries_of(design)
    issue = intensity_checks(summaries)[0]
    target = next(s for s in summaries if s.source_relative_path in issue.items)
    others = [
        s.median[0]
        for s in summaries
        if (s.condition, s.biological_repeat) == ("treated", "2024_05_01") and s is not target
    ]
    reference = np.median(others)
    deviation = NORMAL_CONSISTENCY * np.median(np.abs(np.subtract(others, reference)))
    distance = abs(target.median[0] - reference) / deviation
    assert distance > 3
    assert (
        f"its median intensity {target.median[0]:.6g} is {distance:.3g} robust deviations from "
        f"{reference:.6g}, the median of the other 5 images" in issue.message
    )
    assert f"(robust deviation {deviation:.6g}; limit 3)" in issue.message


def test_groups_below_min_images_are_skipped():
    design = balanced(n_images=4)
    design["control", "2024_05_01"][1] *= 1.8
    summaries = summaries_of(design)
    assert found(intensity_checks(summaries), "image_intensity_outlier") == []
    issues = intensity_checks(summaries, IntensityCheckSettings(min_images=4))
    assert (
        found(issues, "image_intensity_outlier")
        == [("image_intensity_outlier", (path("control", "2024_05_01", 1),), "C0")] * 2
    )


def test_a_zero_spread_is_said_not_assessable_instead_of_silent():
    """Issue #22: five identical images and one at twice their intensity."""
    rng = np.random.default_rng(1)
    same = image(80, rng)
    design = {("control", "rep1"): [same] * 5 + [image(160, rng)]}
    summaries = summaries_of(design)
    assert len({s.median[0] for s in summaries[:5]}) == 1
    issues = intensity_checks(summaries)
    assert warnings_of(issues) == []
    odd = (path("control", "rep1", 5),)
    assert (
        found(issues, "image_outlier_not_assessable")
        == [("image_outlier_not_assessable", odd, "C0")] * 2
    )
    median, high = issues[:2]
    assert median.severity == "info" and median.action
    assert median.message == (
        "Condition 'control', biological repeat 'rep1', channel C0: whether 1 of its 6 images is "
        "an outlier in their median intensity cannot be assessed (zero spread): for each, the "
        "other images all have the same value (median absolute deviation and standard deviation "
        "both 0), so there is no spread to measure a distance in."
    )
    assert "in their 99.8th percentile cannot be assessed" in high.message


def test_saturated_images():
    rng = np.random.default_rng(2)
    many = image(100, rng)
    many.flat[:52] = 255  # 5.1 %
    few = image(100, rng)
    few.flat[:5] = 255  # 0.5 %
    design = {("control", "rep1"): [many, few, image(100, rng)]}
    summaries = summaries_of(design)
    issues = warnings_of(intensity_checks(summaries))
    assert found(issues) == [("saturated_image", (path("control", "rep1", 0),), "C0")]
    assert issues[0].message == (
        f"Image {path('control', 'rep1', 0)}, channel C0: 5.08 % of its pixels are at the maximum "
        "of its pixel type, 255 (uint8), above the limit of 1 %."
    )
    issues = warnings_of(
        intensity_checks(summaries, IntensityCheckSettings(saturation_limit=0.001))
    )
    assert [i.items[0] for i in issues] == [path("control", "rep1", 0), path("control", "rep1", 1)]
    issues = intensity_checks(summaries, IntensityCheckSettings(saturation_limit=0.06))
    assert found(issues) == [few_repeats("control", ["rep1"])]


def test_constant_images_have_no_spread():
    design = {("control", "rep1"): [np.full(SHAPE, 7, np.uint8), np.zeros(SHAPE, np.uint8)]}
    design["control", "rep1"].append(image(100, np.random.default_rng(3)))
    issues = warnings_of(intensity_checks(summaries_of(design)))
    assert found(issues) == [
        ("no_intensity_spread", (path("control", "rep1", 0),), "C0"),
        ("no_intensity_spread", (path("control", "rep1", 1),), "C0"),
    ]
    assert issues[0].message == (
        f"Image {path('control', 'rep1', 0)}, channel C0: its 1st and 99.8th percentiles are "
        "both 7, so this channel has no intensity spread and cannot be normalized at the fov "
        "scope with a percentile method."
    )


def test_each_channel_is_checked_separately():
    design = {key: [(level, level / 2) for level in levels] for key, levels in balanced().items()}
    first, second = design["treated", "2024_05_02"][4]
    design["treated", "2024_05_02"][4] = (first, second * 0.4)  # only channel 1 is dimmer
    issues = intensity_checks(summaries_of(design))
    shifted = path("treated", "2024_05_02", 4)
    assert found(issues) == [("image_intensity_outlier", (shifted,), "C1")] * 2
    assert all(", channel C1: " in issue.message for issue in issues)


def test_warnings_come_in_the_contract_order():
    design = balanced()
    design["control", "2024_05_01"][0] *= 1.6
    design["treated", "2024_05_03"] = [level * 1.4 for level in design["treated", "2024_05_03"]]
    rng = np.random.default_rng(4)
    saturated = image(60, rng)
    saturated.flat[:100] = 255
    design["control", "2024_05_02"][2] = saturated
    design["control", "2024_05_03"][5] = np.full(SHAPE, 60, np.uint8)
    codes = [issue.code for issue in intensity_checks(summaries_of(design))]
    assert codes == sorted(
        codes,
        key=[
            "image_intensity_outlier",
            "repeat_intensity_shift",
            "saturated_image",
            "no_intensity_spread",
        ].index,
    )
    assert set(codes) == {
        "image_intensity_outlier",
        "repeat_intensity_shift",
        "saturated_image",
        "no_intensity_spread",
    }


def test_checks_match_a_direct_implementation():
    # Summaries with random values, heavy tails and ties, compared with contract
    # §7.2 written out with NumPy.
    rng = np.random.default_rng(5)
    settings = IntensityCheckSettings(outlier_limit=2.5, saturation_limit=0.02, min_images=4)
    shifted = 0
    for number in range(40):
        base = 4.0 * (number % 3)  # 0: values of 0 and below, whose ratio is not assessable
        summaries = []
        for condition in ("a", "b"):
            for repeat in ("r1", "r2", "r3", "r4", "r5", "r6")[: rng.integers(1, 7)]:
                for index in range(rng.integers(1, 8)):
                    noise = rng.standard_t(2, size=2) / (1 + base)
                    median = np.round(base + noise + 3 * (repeat == "r2"), 1)
                    high = median + np.round(np.abs(rng.standard_t(2, size=2)), 1)
                    low = np.where(rng.random(2) < 0.1, high, median - 1)
                    summaries.append(
                        ImageSummary(
                            path(condition, repeat, index),
                            condition,
                            repeat,
                            SINGLE,
                            np.dtype(np.uint16),
                            (1.0, 99.8),
                            ("C0", "C1"),
                            tuple(map(float, median)),
                            tuple(map(float, low)),
                            tuple(map(float, high)),
                            tuple(map(float, rng.choice([0.0, 0.01, 0.05], size=2))),
                            (True, True),
                        )
                    )
        expected = direct_checks(summaries, settings)
        assert found(intensity_checks(summaries, settings)) == expected
        shifted += sum(code == "repeat_intensity_shift" for code, _, _ in expected)
    assert shifted > 10


def direct_checks(summaries, settings):
    def beyond(value, others):
        if others and min(others) == max(others):
            return "zero"  # exactly equal: np.std of them may round to about 1e-17 (L39)
        reference = np.median(others)
        deviation = NORMAL_CONSISTENCY * np.median(np.abs(np.subtract(others, reference)))
        if not deviation > 0:  # issue #22: the SD where the MAD is 0, else not assessable
            deviation = np.std(others, ddof=1) if len(others) > 1 else 0.0
        if deviation == 0:
            return "zero"
        return abs(value - reference) / deviation > settings.outlier_limit

    outliers, saturated, spread = [], [], []
    image_notes = {}
    for s in summaries:
        group = [
            o
            for o in summaries
            if (o.condition, o.biological_repeat) == (s.condition, s.biological_repeat)
        ]
        for c in range(2):
            for statistic, order in (("median", 0), ("p_high", 1)):
                others = [getattr(o, statistic)[c] for o in group if o is not s]
                if len(group) < settings.min_images:
                    continue
                result = beyond(getattr(s, statistic)[c], others)
                if result == "zero":
                    key = (s.condition, s.biological_repeat, c, order)
                    image_notes.setdefault(key, []).append(s.source_relative_path)
                elif result:
                    outliers.append(((s.source_relative_path, c, order), s.source_relative_path, c))
            if s.saturated_fraction[c] > settings.saturation_limit:
                saturated.append(("saturated_image", (s.source_relative_path,), c))
            if s.p_low[c] == s.p_high[c]:
                spread.append(("no_intensity_spread", (s.source_relative_path,), c))
    outliers = [("image_intensity_outlier", (p,), c) for _, p, c in sorted(outliers)]
    notes = [
        ("image_outlier_not_assessable", tuple(paths), c)
        for (_, _, c, _), paths in sorted(image_notes.items())
    ]
    repeat_shifts, repeat_notes = direct_repeats(summaries, settings)
    notes += repeat_notes
    shifts = [("repeat_intensity_shift", items, c) for items, c in repeat_shifts]
    return [
        (code, items, f"C{c}") for code, items, c in outliers + shifts + saturated + spread + notes
    ]


def direct_repeats(summaries, settings):
    """The repeat check of contract §7.2 written out: ``(shifts, notes)``."""
    shifts, notes = [], []
    for condition in ("a", "b"):
        repeats = sorted({s.biological_repeat for s in summaries if s.condition == condition})
        for c in range(2):
            items = tuple(f"{condition}/{r}" for r in repeats)
            if len(repeats) < 2:
                notes.append(("repeat_shift_not_assessable", items, c))
                continue
            for statistic in ("median", "p_high"):
                values = [
                    np.mean(
                        [
                            getattr(s, statistic)[c]
                            for s in summaries
                            if (s.condition, s.biological_repeat) == (condition, repeat)
                        ]
                    )
                    for repeat in repeats
                ]
                low, high = int(np.argmin(values)), int(np.argmax(values))
                if values[low] == values[high]:
                    continue
                if values[low] <= 0:
                    notes.append(("repeat_shift_not_assessable", items, c))
                elif values[high] / values[low] >= settings.repeat_fold_limit:
                    shifts.append(((items[low], items[high]), c))
    return shifts, notes


def test_settings_defaults_and_round_trip():
    settings = IntensityCheckSettings()
    assert (settings.outlier_limit, settings.saturation_limit, settings.min_images) == (
        3.0,
        0.01,
        5,
    )
    data = settings.to_dict()
    assert settings.repeat_fold_limit == 1.5
    assert set(data) == {
        "library_version",
        "outlier_limit",
        "saturation_limit",
        "min_images",
        "repeat_fold_limit",
    }
    assert IntensityCheckSettings.from_dict(data) == settings
    changed = IntensityCheckSettings(
        outlier_limit=4, saturation_limit=0, min_images=np.int64(8), repeat_fold_limit=2
    )
    assert IntensityCheckSettings.from_dict(changed.to_dict()) == changed
    assert changed.min_images == 8 and type(changed.min_images) is int
    assert IntensityCheckSettings.from_dict({}) == settings


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"outlier_limit": 0}, "outlier_limit must be a positive number"),
        ({"outlier_limit": "three"}, "outlier_limit must be a number"),
        ({"outlier_limit": float("inf")}, "outlier_limit must be a number"),
        ({"saturation_limit": 1}, "saturation_limit must be a fraction"),
        ({"saturation_limit": -0.1}, "saturation_limit must be a fraction"),
        ({"min_images": 1}, "min_images must be at least 2"),
        ({"min_images": 4.5}, "min_images must be a whole number"),
        ({"min_images": True}, "min_images must be a whole number"),
        ({"repeat_fold_limit": 1}, "repeat_fold_limit must be above 1"),
        ({"repeat_fold_limit": float("nan")}, "repeat_fold_limit must be a number"),
    ],
)
def test_invalid_settings_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        IntensityCheckSettings(**changes)


def test_unknown_settings_are_refused():
    with pytest.raises(ValueError, match="Unknown intensity check setting.*outlier_limt"):
        IntensityCheckSettings.from_dict({"outlier_limt": 3})


def test_other_warnings_have_no_channel():
    issue = Issue("warning", "repeat_missing_conditions", "message")
    assert issue.channel is None
    assert replace(issue, channel="DNA") != issue


def test_summary_with_mismatched_channel_tuples_is_refused():
    """Issue #56: per-channel tuples of different lengths name the image."""
    good = direct_summary("a.tif", 2)
    with pytest.raises(IncompatibleSummariesError, match=r"a\.tif.*p_high: 1"):
        replace(good, p_high=(1.0,))
    with pytest.raises(IncompatibleSummariesError, match=r"a\.tif"):
        replace(good, channels=(), median=(), p_low=(), p_high=(), saturated_fraction=(), exact=())
    with pytest.raises(IncompatibleSummariesError, match=r"a\.tif.*channels: 1"):
        replace(good, channels=("C0",))
    with pytest.raises(IncompatibleSummariesError, match="not in sorted order"):
        replace(good, channels=("C1", "C0"))


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_summaries_with_different_channels_are_compared_by_channel_id(order):
    """ADR 0003 replaces N43: a channel is compared among the images that have it."""
    summaries = []
    for i, n in enumerate(order * 3):
        s = direct_summary(f"img_{i}.tif", n)
        level = (10.0, 11.0, 12.0, 10.5, 11.5, 1000.0)[i]  # img_5 is far from the others in C0
        summaries.append(replace(s, median=(level,) * n, p_low=(level,) * n))
    found_ = found(warnings_of(intensity_checks(summaries)))
    # C1 is only in three images, below min_images: not compared, and never taken as zero.
    assert found_ == [("image_intensity_outlier", ("img_5.tif",), "C0")]


@pytest.mark.parametrize("odd_first", [True, False])
@pytest.mark.parametrize("odd", [(1.0, 95.0), (5.0, 99.8)])
def test_summaries_with_different_percentiles_are_refused(odd, odd_first):
    """Issue #55: a different high or low percentile is refused, in either order."""
    same = [direct_summary(f"img_{i}.tif", 1) for i in range(5)]
    other = direct_summary("odd.tif", 1, percentile=odd)
    summaries = [other, *same] if odd_first else [*same, other]
    with pytest.raises(IncompatibleSummariesError, match=r"percentile definitions.*odd\.tif"):
        intensity_checks(summaries)


def test_summaries_with_the_same_percentiles_are_accepted():
    summaries = [direct_summary(f"img_{i}.tif", 1, percentile=(5.0, 95.0)) for i in range(5)]
    assert warnings_of(intensity_checks(summaries)) == []


@pytest.mark.parametrize("seed", range(40))
def test_leave_one_out_equals_comparing_each_image_with_the_others(seed: int) -> None:
    # Issue #24: the O(N log N) route gives _compare's result with every other value, bit for bit.
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 60))
    values = [
        rng.normal(size=n),
        rng.integers(0, 4, size=n).astype(float),
        np.full(n, 7.0),
        rng.normal(size=n) * 1e300,
        np.round(rng.normal(size=n), 1),  # may hold -0.0: the direct route
        np.append(rng.normal(size=n - 1), np.inf),  # not finite: the direct route
    ][seed % 6].tolist()
    for limit in (0.0, 1.0, 3.5):
        direct = [
            checks._compare(v, values[:i] + values[i + 1 :], limit) for i, v in enumerate(values)
        ]
        assert repr(checks._leave_one_out(values, limit)) == repr(direct)


def test_a_distance_that_overflows_with_a_finite_deviation_is_beyond_the_limit() -> None:
    # |value - reference| and the deviation are finite, the deviation is above 0, but their
    # ratio is inf: the value is beyond the limit, as it was on main, not "not assessable".
    tiny = 5e-324
    values = [0, 0, 0, tiny, -tiny, tiny, -tiny, 1.0]
    last = checks._leave_one_out(values, 3.5)[-1]
    assert isinstance(last, checks._Beyond) and last.distance == float("inf")
    # A difference past float64 is still not assessable.
    assert checks._beyond(1.7e308, -1.7e308, 1.0, False, 3.5, list) == checks._OVERFLOW
