"""Repeat shifts among biological repeats (#21, #22) and checks that cannot be made (#112)."""

import warnings
from dataclasses import replace

import numpy as np
import pytest

from check_designs import (
    REPEATS,
    balanced,
    direct_summary,
    few_repeats,
    found,
    records_of,
    repeats_of,
    summaries_of,
    warnings_of,
)
from morphobricks_normalization import IntensityCheckSettings, image_summaries, intensity_checks


def test_a_shifted_repeat_is_reported_for_its_condition_only():
    design = balanced()
    design["control", "2024_05_03"] = [level * 1.5 for level in design["control", "2024_05_03"]]
    issues = intensity_checks(summaries_of(design))
    assert found(issues) == [("repeat_intensity_shift", ("control/2024_05_03",), "C0")]
    assert issues[0].message.startswith(
        "Biological repeat '2024_05_03' of condition 'control', channel C0: the mean of its "
        "6 image medians, "
    )
    assert (
        "the median of the 4 biological repeats of 'control' with this channel, each the mean of "
        "its image medians (robust deviation " in issues[0].message
    )
    assert "image medians of the other" not in issues[0].message


def test_repeat_shift_message_gives_the_repeat_value_the_median_and_the_distance():
    """Issue #21: each repeat is the mean of its image medians, judged among all repeats."""
    design = balanced()
    design["treated", "2024_05_02"] = [level * 0.6 for level in design["treated", "2024_05_02"]]
    summaries = summaries_of(design)
    (issue,) = intensity_checks(summaries)
    values = {
        repeat: np.mean(
            [
                s.median[0]
                for s in summaries
                if (s.condition, s.biological_repeat) == ("treated", repeat)
            ]
        )
        for repeat in REPEATS
    }
    array = np.array(list(values.values()))
    median = np.median(array)
    deviation = 1.482602218505602 * np.median(np.abs(array - median))
    distance = abs(values["2024_05_02"] - median) / deviation
    assert distance > 3
    assert issue.message == (
        f"Biological repeat '2024_05_02' of condition 'treated', channel C0: the mean of its 6 "
        f"image medians, {values['2024_05_02']:.6g}, is {distance:.3g} robust deviations from "
        f"{median:.6g}, the median of the 4 biological repeats of 'treated' with this channel, "
        f"each the mean of its image medians (robust deviation {deviation:.6g}; limit 3)."
    )


def test_a_condition_with_one_repeat_has_no_repeat_check_and_says_so():
    design = {
        key: levels
        for key, levels in balanced(n_images=6).items()
        if key[0] == "treated" or key[1] == "2024_05_01"
    }
    design["control", "2024_05_01"] = [level * 0.5 for level in design["control", "2024_05_01"]]
    issues = intensity_checks(summaries_of(design))
    assert found(issues) == [few_repeats("control", ["2024_05_01"])]
    (note,) = issues
    assert note.severity == "info" and note.action
    assert note.message == (
        "Condition 'control', channel C0: whether a biological repeat is shifted cannot be "
        "assessed (fewer than 4 biological repeats): only 1 biological repeat of the condition "
        "has this channel. The biological repeat is the unit of replication; the images of one "
        "repeat do not count as repeats."
    )


@pytest.mark.parametrize("n_repeats", [2, 3])
def test_fewer_than_four_repeats_are_not_judged_and_said_so(n_repeats):
    """Issue #21: many images in few repeats are no replicates; one note per condition, channel."""
    repeats = REPEATS[:n_repeats]
    design = balanced(n_images=20, repeats=repeats)
    design["control", repeats[-1]] = [level * 2 for level in design["control", repeats[-1]]]
    for min_images in (2, 5):
        issues = intensity_checks(
            summaries_of(design), IntensityCheckSettings(min_images=min_images)
        )
        assert found(issues) == [
            few_repeats("control", repeats),
            few_repeats("treated", repeats),
        ]
        assert f"only {n_repeats} biological repeats of the condition have this channel" in (
            issues[0].message
        )


def test_the_repeat_check_does_not_weigh_repeats_by_their_images():
    """Issue #21: a repeat's value is the mean of its images, whatever their number."""
    design = balanced(n_images=4)
    design["control", "2024_05_04"] = [level * 1.5 for level in design["control", "2024_05_04"]]
    expected = [("repeat_intensity_shift", ("control/2024_05_04",), "C0")]
    assert found(intensity_checks(summaries_of(design))) == expected
    # Copying the images of an unrelated repeat ten times changes nothing.
    design["control", "2024_05_01"] = design["control", "2024_05_01"] * 10
    issues = intensity_checks(summaries_of(design), IntensityCheckSettings(min_images=50))
    assert found(issues) == expected
    # One image in a repeat, many in another: each is one repeat.
    design["control", "2024_05_02"] = design["control", "2024_05_02"][:1]
    issues = intensity_checks(summaries_of(design), IntensityCheckSettings(min_images=50))
    assert found(issues) == expected


def test_repeats_without_the_channel_are_not_counted():
    """Issue #21: a repeat whose images lack a channel is neither judged nor counted for it."""
    summaries = [
        replace(direct_summary(f"{r}/img_{i}.tif", channels), biological_repeat=r)
        for r, channels in (("r1", 2), ("r2", 2), ("r3", 2), ("r4", 1))
        for i in range(2)
    ]
    summaries = [
        replace(s, median=(10.0 + int(s.biological_repeat[1]), *s.median[1:])) for s in summaries
    ]
    issues = intensity_checks(summaries)
    assert found(issues) == [few_repeats("c", ["r1", "r2", "r3"], "C1")]


def test_repeat_check_falls_back_to_the_sd_where_the_mad_is_zero():
    """Issue #22, MorphoCoverage's detector rule: most repeats tied, one far off."""
    values = [10.0] * 9 + [11.0, 11.0, 40.0]
    issues = intensity_checks(repeats_of(values))
    assert found(issues) == [("repeat_intensity_shift", ("c/r11",), "C0")]
    sd = np.std(values, ddof=1)
    assert f"(robust deviation {sd:.6g}, the standard deviation of the repeats' values, since " in (
        issues[0].message
    )
    assert f"is {30 / sd:.3g} robust deviations from 10," in issues[0].message
    # MAD 0 again, but the values off the median are all within three SDs of it: none reported.
    assert intensity_checks(repeats_of([10.0] * 7 + [12.0, 14.0, 8.0, 6.0, 15.0])) == []


def test_mirrored_stands_out_matches_morphocoverage_on_randomrepeats_of():
    """The Hampel identifier of MorphoCoverage 3173588, written out from its source."""
    rng = np.random.default_rng(11)
    for _ in range(200):
        n = int(rng.integers(4, 12))
        values = np.round(rng.standard_t(2, size=n), int(rng.integers(0, 2)))
        mad = 1.482602218505602 * np.median(np.abs(values - np.median(values)))
        scale = mad if mad > 0 else np.std(values, ddof=1)
        flagged = np.abs(values - np.median(values)) > 3.0 * scale
        expected = [
            ("repeat_intensity_shift", (f"c/r{k:02d}",), "C0") for k in np.flatnonzero(flagged)
        ]
        assert found(warnings_of(intensity_checks(repeats_of(values)))) == expected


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


def test_repeats_with_one_value_are_said_not_assessable():
    """Issue #22: every repeat has the same value, so the SD is 0 too."""
    issues = intensity_checks(repeats_of([10.0] * 5))
    assert found(issues) == [
        ("repeat_shift_not_assessable", tuple(f"c/r{k:02d}" for k in range(5)), "C0")
    ]
    assert issues[0].severity == "info"
    assert issues[0].message == (
        "Condition 'c', channel C0: whether a biological repeat is shifted cannot be assessed "
        "(zero spread): the 5 biological repeats with this channel all have the value 10 (the "
        "mean of their image medians), so there is no spread to measure a shift in (median "
        "absolute deviation and standard deviation both 0)."
    )


def test_repeat_means_near_the_float64_maximum_are_judged():
    """Review of #134: the mean of image medians near the float64 maximum overflowed to inf,
    the deviation became NaN and the repeat check said nothing at all. Two different images
    per repeat, so the mean is taken (equal medians are that median exactly, L39). The mean of
    finite values is finite (ChatGPT bz B1): it is computed, and the repeats are judged; the
    last repeat is about 2.2 robust deviations away, within the limit 3."""
    big = np.finfo(np.float64).max
    design = {
        ("c", f"r{k}"): [np.full((8, 8), big * f) for f in ((0.9, 0.95) if k < 4 else (0.1, 0.1))]
        for k in range(5)
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        issues = intensity_checks(summaries_of(design))
    assert [i for i in issues if i.code.startswith("repeat_")] == []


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
    # np.mean([0.1] * 3) is 0.10000000000000002, one float step from 0.1: with 16 repeats the
    # SD of fifteen 0.1 and that one value made the three-image repeat 3.87 "robust deviations"
    # away, a shift that is only rounding. Equal medians give that median exactly: zero spread.
    issues = intensity_checks(_repeats_with_images([3] + [2] * 15, 0.1))
    assert warnings_of(issues) == []
    (note,) = issues
    assert note.code == "repeat_shift_not_assessable" and "(zero spread)" in note.message
    assert "all have the value 0.1 " in note.message


@pytest.mark.parametrize("n", [6, 7, 12, 13])
def test_exactly_equal_repeat_values_are_zero_spread_whatever_their_number(n):
    # np.std([0.1] * n, ddof=1) is about 1.5e-17 for these n (a rounded mean), not 0: before
    # L39 the check judged them against that rounding and said nothing. Exactly equal values
    # have no spread; the note says so.
    issues = intensity_checks(repeats_of([0.1] * n))
    (note,) = issues
    assert note.code == "repeat_shift_not_assessable" and "(zero spread)" in note.message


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


def test_a_repeat_distance_past_float64_is_said_not_judged():
    # The robust deviation is finite, but 1.7e308 - (-1e308) is not: that one distance is inf.
    # Only that repeat is not assessable (ChatGPT bt B1); the others are judged.
    values = [-1e308, -1.0000001e308, -1.0000002e308, -0.9999999e308, 1.7e308]
    issues = intensity_checks(repeats_of(values))
    assert warnings_of(issues) == []
    (note,) = issues
    assert note.code == "repeat_shift_not_assessable" and "(overflow)" in note.message
    assert note.items == ("c/r04",)
    assert "whether 1 of its 5 biological repeats is shifted" in note.message


# ChatGPT bt B1: stable spread arithmetic; equality first; only unrepresentable gaps unassessed.


def test_a_tiny_nonzero_repeat_spread_is_measured_not_zero():
    # MAD 0; the SD of fifteen 0 and one 1e-200 is 2.5e-201, but np.std squares 1e-200 to 0: the
    # note said every repeat had the value 0 and the repeat 4 SDs away was missed.
    issues = intensity_checks(repeats_of([0.0] * 15 + [1e-200]))
    assert [(i.code, i.items) for i in issues] == [("repeat_intensity_shift", ("c/r15",))]
    assert "is 4 robust deviations from 0" in issues[0].message
    assert "robust deviation 2.5e-201, the standard deviation" in issues[0].message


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


def test_one_overflowing_repeat_gap_does_not_hide_another_shifted_repeat():
    # The penultimate repeat is about 33.4 robust deviations from the median, its gap and the
    # scale finite; the last repeat's gap overflows. The whole group was skipped before.
    values = [
        -1e308, -1.0000001e308, -1.0000002e308, -0.9999999e308, -0.9999998e308, -0.99999e308,
        1.7e308,
    ]  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        issues = intensity_checks(repeats_of(values))
    assert [(i.code, i.items) for i in issues] == [
        ("repeat_intensity_shift", ("c/r05",)),
        ("repeat_shift_not_assessable", ("c/r06",)),
    ]
    assert "is 33.4 robust deviations" in issues[0].message
    assert (
        "(overflow)" in issues[1].message and "The other repeats are judged." in issues[1].message
    )


@pytest.mark.parametrize("n", [4, 6])
def test_exactly_equal_huge_repeat_values_are_zero_spread_not_overflow(n):
    # np.median of an even number of 1e308 is inf: equality is tested before any median.
    issues = intensity_checks(repeats_of([1e308] * n))
    (note,) = issues
    assert "(zero spread)" in note.message and "all have the value 1e+308" in note.message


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


def test_a_repeat_far_beyond_a_subnormal_deviation_is_flagged_not_unassessable():
    # The difference and the deviation are finite and the deviation is above 0, but their ratio
    # overflows to inf: the repeat is beyond the limit (as on main), not "not assessable".
    # The deviation (3 * 5e-324, rounded from 2.97 * 5e-324) is below float64's normal range:
    # the other repeats, whose distances it would give rounded, are not assessable (bz B1).
    tiny = 5e-324
    values = [tiny, -tiny, tiny, -tiny, tiny, -tiny, 1.0]
    issues = intensity_checks(repeats_of(values))
    assert [i.code for i in issues] == ["repeat_intensity_shift", "repeat_shift_not_assessable"]
    assert "inf robust deviations" in issues[0].message and issues[0].items == ("c/r06",)
    assert "(spread below float64 precision)" in issues[1].message
    assert issues[1].items == tuple(f"c/r{k:02d}" for k in range(6))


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
