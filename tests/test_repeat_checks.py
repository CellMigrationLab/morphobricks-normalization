"""Biological repeats that differ (owner, 15 December 2026) and checks not made (#112)."""

import itertools
import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

from check_designs import (
    REPEATS,
    balanced,
    beyond_among,
    direct_summary,
    few_repeats,
    found,
    judged_among,
    records_of,
    repeats_of,
    summaries_of,
    warnings_of,
)
from morphobricks_normalization import (
    IntensityCheckSettings,
    RepeatComparison,
    compare_repeats,
    image_summaries,
    intensity_checks,
)


def shift(condition, low, high, channel="C0"):
    """``found`` of the warning that ``high`` is much brighter than ``low``."""
    return ("repeat_intensity_shift", (f"{condition}/{low}", f"{condition}/{high}"), channel)


def repeat_issues(issues):
    return [i for i in issues if i.code.startswith("repeat_")]


def with_high(values, high):
    """One image per repeat ``k``: its median ``values[k]``, its high percentile ``high[k]``."""
    return [replace(s, p_high=(float(h),)) for s, h in zip(repeats_of(values), high, strict=True)]


@pytest.mark.parametrize("n_repeats", [2, 3, 4])
def test_two_repeats_are_enough_and_only_the_condition_that_differs_is_reported(n_repeats):
    repeats = REPEATS[:n_repeats]
    design = balanced(repeats=repeats)
    assert intensity_checks(summaries_of(design)) == []  # a large treatment effect is no shift
    design["control", repeats[0]] = [level * 2 for level in design["control", repeats[0]]]
    issues = intensity_checks(summaries_of(design))
    assert {i.code for i in issues} == {"repeat_intensity_shift"}
    assert {i.items[1] for i in issues} == {f"control/{repeats[0]}"}
    assert all(i.items[0].startswith("control/") for i in issues)


def test_the_message_gives_the_fold_both_repeats_and_every_value():
    (issue,) = intensity_checks(with_high([100, 100, 100], [240, 674.4, 430]))
    assert issue.severity == "warning" and issue.channel == "C0"
    assert issue.items == ("c/r00", "c/r01")
    assert issue.message == (
        "Condition 'c', channel C0: the 99.8th percentile differs 2.81-fold between biological "
        "repeats, from 240 in 'r00' to 674.4 in 'r01' (limit 1.5-fold). Each is the mean of its "
        "images' values: 'r00' 240, 'r01' 674.4, 'r02' 430."
    )


def test_a_stain_that_is_mostly_background_is_compared_on_its_bright_pixels():
    # Nuclei: the median is background, the same in every repeat; only the 99.8th percentile says
    # that one day's stain was weaker (formin DAPI, 15 December 2026).
    issues = intensity_checks(with_high([108, 107, 108], [700, 250, 450]))
    assert found(issues) == [shift("c", "r01", "r00")]
    assert "99.8th percentile" in issues[0].message


@pytest.mark.parametrize(("ratio", "reported"), [(1.49, False), (1.5, True), (1.51, True)])
def test_the_limit_itself_is_reported(ratio, reported):
    issues = intensity_checks(with_high([100, 100 * ratio], [500, 500]))
    assert found(issues) == ([shift("c", "r00", "r01")] if reported else [])


def test_an_exact_limit_lost_to_rounding_is_reported():
    # Means 108.4 and 162.6: exactly 1.5, 1.4999999999999998 in float64 (review of #149).
    images = [
        replace(direct_summary(f"{r}/{i}.tif", 1), biological_repeat=r, median=(float(m),))
        for r, medians in (("r1", [107, 109, 99, 115, 112]), ("r2", [165, 162, 162, 162, 162]))
        for i, m in enumerate(medians)
    ]
    assert compare_repeats(images)[0].fold < 1.5
    assert found(repeat_issues(intensity_checks(images))) == [shift("c", "r1", "r2")]
    assert not compare_repeats(with_high([100, 149.9999], [9, 9]))[0].reaches(1.5)


def test_the_limit_can_be_changed():
    summaries = with_high([100, 180], [500, 500])
    assert found(intensity_checks(summaries)) == [shift("c", "r00", "r01")]
    assert intensity_checks(summaries, IntensityCheckSettings(repeat_fold_limit=2)) == []
    # It is a limit of its own: the image limit does not move it.
    assert found(intensity_checks(summaries, IntensityCheckSettings(outlier_limit=99))) == [
        shift("c", "r00", "r01")
    ]


def test_the_comparisons_are_given_as_data_whether_reported_or_not():
    summaries = with_high([100, 120, 110], [500, 250, 400])
    median, high = compare_repeats(reversed(summaries))
    assert (median.condition, median.channel, median.statistic) == ("c", "C0", "median")
    assert list(median.values.items()) == [("r00", 100), ("r01", 120), ("r02", 110)]
    assert (median.lowest, median.highest, median.fold) == ("r00", "r01", 1.2)
    assert (high.statistic, high.lowest, high.highest, high.fold) == ("p_high", "r01", "r00", 2.0)
    assert median.reason == high.reason == ""
    (issue,) = intensity_checks(summaries)  # the check reports the second only
    assert issue.items == (f"c/{high.lowest}", f"c/{high.highest}")


@pytest.mark.parametrize(
    ("values", "fold", "reason"),
    [
        ([5.0], None, "fewer than 2 biological repeats"),
        ([5.0, 5.0], 1.0, ""),
        ([0.0, -0.0], 1.0, ""),
        ([0.0, 5.0], None, "not above 0"),
        ([1.0, float("nan")], None, "overflow"),
    ],
)
def test_a_comparison_says_why_it_has_no_ratio(values, fold, reason):
    found = compare_repeats(with_high(values, [9.0] * len(values)))[0]
    assert (found.fold, found.reason) == (fold, reason)


def test_a_comparison_without_a_ratio_still_names_the_two_repeats():
    (found_, _) = compare_repeats(with_high([4.0, -2.0, 9.0], [9.0] * 3))
    assert (found_.lowest, found_.highest, found_.reason) == ("r01", "r02", "not above 0")


def test_summaries_of_different_percentiles_are_not_compared():
    first, second = with_high([1.0, 2.0], [9.0, 9.0])
    with pytest.raises(ValueError, match="percentile"):
        compare_repeats([first, replace(second, percentile=(2.0, 98.0))])


def test_tight_repeats_are_not_reported_however_small_their_spread():
    # Robust deviations flagged a repeat 1 % away when the two others agreed closely.
    assert intensity_checks(with_high([107.0, 107.01, 108.2], [300.0, 300.1, 304.0])) == []


def test_a_condition_with_one_repeat_cannot_be_compared_and_says_so():
    design = {
        key: levels
        for key, levels in balanced(n_images=20).items()
        if key[0] == "treated" or key[1] == "2024_05_01"
    }
    issues = intensity_checks(summaries_of(design))
    assert found(issues) == [few_repeats("control", ["2024_05_01"])]
    (note,) = issues
    assert note.severity == "info" and "reproducible" in note.action
    assert note.message == (
        "Condition 'control', channel C0: biological repeats cannot be compared (fewer than 2 "
        "biological repeats): only '2024_05_01' has values in this channel. The images of one "
        "repeat do not count as repeats."
    )


def test_the_repeat_check_does_not_weigh_repeats_by_their_images():
    """Issue #21: a repeat's value is the mean of its images, whatever their number."""
    images = [
        replace(
            direct_summary(f"{r}/{i}.tif", 1), biological_repeat=r, median=(m,), p_high=(500.0,)
        )
        for r, medians in (("r1", [100.0] * 30), ("r2", [100.0]), ("r3", [140.0, 200.0]))
        for i, m in enumerate(medians)
    ]
    issues = repeat_issues(intensity_checks(images, IntensityCheckSettings(min_images=50)))
    assert found(issues) == [shift("c", "r1", "r3")]
    assert "differs 1.7-fold" in issues[0].message


def test_repeats_without_the_channel_are_not_counted():
    """Issue #21: a repeat whose images lack a channel is neither compared nor counted for it."""
    summaries = [
        replace(direct_summary(f"{r}/img_{i}.tif", channels), biological_repeat=r)
        for r, channels in (("r1", 2), ("r2", 1), ("r3", 1))
        for i in range(2)
    ]
    assert found(intensity_checks(summaries)) == [few_repeats("c", ["r1"], "C1")]


@pytest.mark.parametrize("low", [0.0, -3.0])
def test_values_of_zero_or_below_have_no_ratio_and_say_so(low):
    (note,) = intensity_checks(with_high([low, 50], [500, 500]))
    assert (note.severity, note.code) == ("info", "repeat_shift_not_assessable")
    assert note.items == ("c/r00", "c/r01")
    assert "median intensity" in note.message and "(not above 0)" in note.message
    # The high percentile is still compared.
    issues = intensity_checks(with_high([low, 50], [100, 500]))
    assert [i.code for i in issues] == ["repeat_intensity_shift", "repeat_shift_not_assessable"]


def test_unknown_saturation_of_an_integer_image_is_said_not_assessable():
    """80 pixels at 0, 20 at the uint32 maximum: 20 % saturated, but its bin holds 65,536 values."""
    plane = np.zeros(100, np.uint32)
    plane[80:] = np.iinfo(np.uint32).max
    exact = np.zeros(100, np.uint16)
    exact[95:] = 65535
    summaries = image_summaries(records_of([plane]) + records_of([exact], repeat="rep2"))
    assert summaries[0].saturated_fraction == (None,)
    issues = intensity_checks(summaries)
    unknown = [i for i in issues if i.code == "saturation_not_assessable"]
    assert found(unknown) == [("saturation_not_assessable", ("control/rep1/img_00.tif",), "C0")]
    (note,) = unknown
    assert note.severity == "info" and note.action
    assert note.message == (
        "Image control/rep1/img_00.tif, channel C0: saturation cannot be assessed from this "
        "histogram, because the maximum of its pixel type, 4294967295 (uint32), shares a bin (or "
        "a robust-range tail) with lower values, so how many pixels are at it is not known. "
        "Exact histograms (one bin per value) make it assessable."
    )
    # The exact uint16 image is assessed: 5 % saturated, a warning, and no note.
    assert found(issues, "saturated_image") == [
        ("saturated_image", ("control/rep2/img_00.tif",), "C0")
    ]
    # Notes come after every warning.
    assert issues[-1] is note


def test_assessed_saturation_and_float_images_have_no_note():
    rng = np.random.default_rng(8)
    below = rng.integers(0, 60000, size=(16, 16)).astype(np.uint16)  # coarse bins, no maximum
    floats = rng.normal(100, 5, size=(16, 16)).astype(np.float32)
    summaries = image_summaries(records_of([below], bin_count=64))
    assert summaries[0].saturated_fraction == (0.0,)
    assert found(intensity_checks(summaries)) == [few_repeats("control", ["rep1"])]
    summaries = image_summaries(records_of([floats], bin_count=64))
    assert summaries[0].saturated_fraction == (None,)
    assert found(intensity_checks(summaries), "saturation_not_assessable") == []


def test_a_channel_without_finite_pixels_has_no_saturation_note():
    summary = replace(direct_summary("a.tif", 1), median=(None,), p_low=(None,), p_high=(None,))
    summary = replace(summary, saturated_fraction=(None,), exact=(None,))
    assert intensity_checks([summary]) == []  # nor a repeat note: no repeat has a median


def test_image_outlier_check_falls_back_to_the_sd_where_the_mad_is_zero():
    """Issue #22: the others mostly tied (MAD 0), one image far off: judged with their SD."""
    levels = [10.0] * 5 + [11.0, 100.0]
    summaries = [
        replace(direct_summary(f"img_{i}.tif", 1), median=(v,), p_high=(v + 5,))
        for i, v in enumerate(levels)
    ]
    issues = intensity_checks(summaries)
    assert found(warnings_of(issues)) == [("image_intensity_outlier", ("img_6.tif",), "C0")] * 2
    sd = np.std(levels[:6], ddof=1)
    assert (
        f"is {90 / sd:.3g} robust deviations from 10, the median of the other 6 images of "
        f"condition 'c', biological repeat 'r' (robust deviation {sd:.6g}, the standard "
        "deviation of the others, since their median absolute deviation is 0; limit 3)."
    ) in issues[0].message
    # Every image could be judged: no note but the repeat one (one repeat).
    assert found(issues, "image_outlier_not_assessable") == []


def test_mad_above_zero_keeps_the_mad_message():
    levels = [10.0, 10.5, 11.0, 11.5, 12.0, 40.0]
    summaries = [
        replace(direct_summary(f"img_{i}.tif", 1), median=(v,), p_high=(v + 5,))
        for i, v in enumerate(levels)
    ]
    issue = warnings_of(intensity_checks(summaries))[0]
    assert issue.code == "image_intensity_outlier"
    deviation = 1.482602218505602 * 0.5  # the MAD of 10 to 12 around 11
    assert issue.message.endswith(f"(robust deviation {deviation:.6g}; limit 3).")


@pytest.mark.parametrize("value", [10.0, 0.1, 0.0, -5.0, 1e308])
@pytest.mark.parametrize("n", [2, 3, 7])
def test_repeats_with_one_value_do_not_differ(value, n):
    assert repeat_issues(intensity_checks(with_high([value] * n, [value] * n))) == []


def test_repeat_means_near_the_float64_maximum_are_judged():
    """Review of #134: the mean of image medians near the float64 maximum overflowed to inf,
    the deviation became NaN and the repeat check said nothing at all. Two different images
    per repeat, so the mean is taken (equal medians are that median exactly, L39). The mean of
    finite values is finite (ChatGPT bz B1): it is computed, and the repeats are compared."""
    big = np.finfo(np.float64).max
    design = {
        ("c", f"r{k}"): [np.full((8, 8), big * f) for f in ((0.9, 0.95) if k < 4 else (0.1, 0.1))]
        for k in range(5)
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        issues = intensity_checks(summaries_of(design))
    assert [i.code for i in repeat_issues(issues)] == ["repeat_intensity_shift"] * 2
    assert repeat_issues(issues)[0].items[0] == "c/r4"


# L39 (bp B3): exact constants and non-finite distances are said, never judged by rounding.


def _repeats_with_images(counts, value, condition="c"):
    """Repeat ``r<k>`` holds ``counts[k]`` directly built images, each of median ``value``."""
    return [
        replace(
            direct_summary(f"r{k:02d}/img{i}.tif", 1),
            biological_repeat=f"r{k:02d}",
            condition=condition,
            median=(value,),
        )
        for k, count in enumerate(counts)
        for i in range(count)
    ]


def test_equal_image_medians_in_repeats_of_different_sizes_are_one_value():
    # np.mean([0.1] * 3) is 0.10000000000000002, one float step from 0.1: equal medians give that
    # median exactly, so no ratio is made of rounding.
    summaries = _repeats_with_images([3] + [2] * 15, 0.1)
    assert intensity_checks(summaries) == []
    assert set(compare_repeats(summaries)[0].values.values()) == {0.1}
    assert compare_repeats(summaries)[0].fold == 1.0


def test_an_image_among_exactly_equal_others_is_not_judged_by_rounding():
    # Six other images at 0.1 have an SD of 1.5e-17 from rounding; an image at 0.2 was
    # "6.6e15 robust deviations" away. Its others are one value: not assessable, said.
    summaries = [
        replace(direct_summary(f"img{i}.tif", 1), median=(0.1,), p_high=(5.0,)) for i in range(6)
    ]
    summaries.append(replace(direct_summary("img6.tif", 1), median=(0.2,), p_high=(5.0,)))
    issues = intensity_checks(summaries)
    assert warnings_of(issues) == []
    notes = [
        i
        for i in issues
        if i.code == "image_outlier_not_assessable" and "in their median intensity" in i.message
    ]
    assert [n.items for n in notes] == [("img6.tif",)]
    assert "(zero spread)" in notes[0].message


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_a_repeat_value_past_float64_is_said_not_compared(value):
    (note,) = intensity_checks(with_high([1.0, value, 2.0], [500] * 3))
    assert note.code == "repeat_shift_not_assessable" and "(overflow)" in note.message


def test_a_ratio_past_float64_is_beyond_any_limit():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        (issue,) = intensity_checks(with_high([1e-300, 1e300], [500, 500]))
    assert issue.code == "repeat_intensity_shift"


# ChatGPT bt B1: stable spread arithmetic; equality first; only unrepresentable gaps unassessed.


def test_a_tiny_nonzero_spread_is_measured_not_zero():
    # MAD 0; the SD of fifteen 0 and one 1e-200 is 2.5e-201, but np.std squares 1e-200 to 0.
    values = [0.0] * 15 + [1e-200]
    assert beyond_among(values) == [15]
    message = judged_among(1e-200, values).message
    assert "is 4 robust deviations from 0" in message
    assert "robust deviation 2.5e-201, the standard deviation" in message


def test_an_image_among_tiny_nonconstant_others_is_judged():
    medians = [0.0] * 15 + [1e-200, 1e-199]
    summaries = [
        replace(direct_summary(f"img{i:02d}.tif", 1), median=(m,), p_high=(5.0,))
        for i, m in enumerate(medians)
    ]
    issues = intensity_checks(summaries)
    assert [(i.code, i.items) for i in warnings_of(issues)] == [
        ("image_intensity_outlier", ("img16.tif",))
    ]
    assert "is 40 robust deviations from 0" in issues[0].message
    assert not [
        i
        for i in issues
        if i.code == "image_outlier_not_assessable" and "in their median intensity" in i.message
    ]


def test_one_overflowing_gap_does_not_hide_another_shifted_value():
    # The penultimate value is about 33.4 robust deviations from the median, its gap and the
    # scale finite; the last value's gap overflows.
    values = [
        -1e308, -1.0000001e308, -1.0000002e308, -0.9999999e308, -0.9999998e308, -0.99999e308,
        1.7e308,
    ]  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert beyond_among(values) == [5]
        assert "is 33.4 robust deviations" in judged_among(values[5], values).message


def test_an_image_among_exactly_equal_huge_others_is_zero_spread():
    medians = [1e308] * 4 + [1.0]
    summaries = [
        replace(direct_summary(f"img{i}.tif", 1), median=(m,), p_high=(5.0,))
        for i, m in enumerate(medians)
    ]
    notes = [
        i
        for i in intensity_checks(summaries)
        if i.code == "image_outlier_not_assessable" and "in their median intensity" in i.message
    ]
    assert [n.items for n in notes] == [("img4.tif",)] and "(zero spread)" in notes[0].message


def test_sample_sd_is_numpy_bit_for_bit_on_ordinary_values():
    from morphobricks_normalization.checks import _sample_sd
    from morphobricks_normalization.stable_spread import median as _median

    rng = np.random.default_rng(20261208)
    for _ in range(2000):
        size = int(rng.integers(2, 40))
        values = rng.normal(float(rng.uniform(-1e4, 1e4)), float(rng.uniform(1e-3, 1e3)), size)
        if rng.random() < 0.3:
            values = np.round(values)
        assert _sample_sd(values) == float(np.std(values, ddof=1))
        assert _median(values) == float(np.median(values))


def test_a_value_far_beyond_a_subnormal_deviation_is_flagged_not_unassessable():
    # The difference and the deviation are finite and the deviation is above 0, but their ratio
    # overflows to inf: beyond the limit, judged exactly (review of #140).
    tiny = 5e-324
    values = [tiny, -tiny, tiny, -tiny, tiny, -tiny, 1.0]
    assert beyond_among(values) == [6]
    assert "inf robust deviations" in judged_among(1.0, values).message


def test_an_image_spread_near_float64_is_measured_and_only_overflowing_gaps_said():
    # ChatGPT bt B1: the others' MAD is 0 and their SD, scaled by a power of two, is finite
    # (about 1.2e308): no "overflow" note for a spread float64 holds; nothing is beyond the limit.
    medians = [-1.7e308, 1.7e308, 0.0, 0.0, 0.0, 0.0]
    summaries = [
        replace(direct_summary(f"img{i}.tif", 1), median=(m,), p_high=(5.0,))
        for i, m in enumerate(medians)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no RuntimeWarning from NumPy either
        issues = intensity_checks(summaries)
    assert warnings_of(issues) == []
    assert not [i for i in issues if "(overflow)" in i.message]
    # A gap past float64 is said for that image only.
    medians = [-1.7e308, -1.69e308, -1.68e308, -1.67e308, -1.66e308, 1.7e308]
    summaries = [
        replace(direct_summary(f"img{i}.tif", 1), median=(m,), p_high=(5.0,))
        for i, m in enumerate(medians)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        issues = intensity_checks(summaries)
    overflow = [i for i in issues if "(overflow)" in i.message]
    assert [i.items for i in overflow] == [("img5.tif",)]


# Review fl (B1, B2): equal repeats never warn, a warning names two repeats, and a repeat's value
# does not depend on the order of its images.

LIMIT_JUST_ABOVE_1 = 1 + 1e-13  # within ROUNDING of a fold of 1.0


@pytest.mark.parametrize("n", [2, 3])
def test_identical_repeats_never_reach_a_limit_just_above_1(n):
    settings = IntensityCheckSettings(repeat_fold_limit=LIMIT_JUST_ABOVE_1)
    summaries = with_high([100.0] * n, [500.0] * n)
    for comparison in compare_repeats(summaries):
        assert comparison.fold == 1.0
        assert not comparison.reaches(LIMIT_JUST_ABOVE_1)
    assert repeat_issues(intensity_checks(summaries, settings)) == []


def test_a_warning_names_two_different_repeats_at_any_limit():
    rng = np.random.default_rng(0)
    for limit in (LIMIT_JUST_ABOVE_1, 1.01, 1.5):
        settings = IntensityCheckSettings(repeat_fold_limit=limit)
        for _ in range(50):
            values = rng.choice([50.0, 100.0, 100.0, 150.0], size=int(rng.integers(2, 5)))
            issues = intensity_checks(with_high(values, values[::-1]), settings)
            for issue in repeat_issues(issues):
                assert issue.items[0] != issue.items[1], (limit, values, issue.items)


def test_a_rounded_fold_at_the_limit_still_reaches_it():
    # The tolerance still covers distinct repeats whose ratio lost the limit to rounding.
    found = RepeatComparison("c", "C0", "median", {"a": 108.4, "b": 162.6}, "a", "b", 1.5 - 2e-16)
    assert found.reaches(1.5)


def _repeat_images(values_by_repeat, order):
    """One image per value, its median and high percentile the value; images ``order``-ed."""
    images = [
        replace(
            direct_summary(f"{repeat}/img{k}.tif", 1),
            biological_repeat=repeat,
            median=(value,),
            p_high=(value,),
        )
        for repeat, values in values_by_repeat.items()
        for k, value in enumerate(values)
    ]
    return [images[i] for i in order]


@pytest.mark.parametrize(
    "image_values",
    list(dict.fromkeys(itertools.permutations([1.0, 1.0, float("nan")])))
    + list(itertools.permutations([1.0, 2.0, float("nan")])),
)
def test_a_nan_image_makes_its_repeat_not_assessable_wherever_it_comes(image_values):
    # NaN first, in the middle or last among the files of a repeat: one rule, the repeat's value
    # is NaN and the comparison has no ratio ("overflow"), as for a NaN repeat value.
    values = {"r1": list(image_values), "r2": [3.0]}
    for order in itertools.permutations(range(4)):
        for comparison in compare_repeats(_repeat_images(values, order)):
            assert math.isnan(comparison.values["r1"]), (image_values, order)
            assert (comparison.fold, comparison.reason) == (None, "overflow")
        issues = repeat_issues(intensity_checks(_repeat_images(values, order)))
        assert [i.code for i in issues] == ["repeat_shift_not_assessable"] * 2


@pytest.mark.parametrize(
    "image_values", [[1.0, 1.0, 1.0], [1.0, 2.0, 4.0], [0.1, 0.2, 0.3], [float("inf"), 1.0, 1.0]]
)
def test_a_repeat_value_does_not_depend_on_the_order_of_its_images(image_values):
    reference = None
    for values in itertools.permutations(image_values):
        for order in itertools.permutations(range(4)):
            found = compare_repeats(_repeat_images({"r1": list(values), "r2": [3.0]}, order))
            result = [(c.values["r1"], c.fold, c.reason) for c in found]
            reference = result if reference is None else reference
            assert result == reference, (values, order)


@pytest.mark.parametrize(
    ("image_values", "sign"), [([0.0, -0.0, -0.0], 1.0), ([-0.0, -0.0], -1.0), ([0.0, 0.0], 1.0)]
)
def test_equal_zeros_of_both_signs_give_plus_zero_whatever_their_order(image_values, sign):
    for values in itertools.permutations(image_values):
        images = _repeat_images({"r1": list(values), "r2": [3.0]}, range(len(values) + 1))
        found = compare_repeats(images)
        assert [math.copysign(1.0, c.values["r1"]) for c in found] == [sign, sign], values
