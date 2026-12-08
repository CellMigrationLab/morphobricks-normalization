"""A spread below float64's normal range is not "all equal" (ChatGPT bz B1).

The smallest subnormal m = 2**-1074: fifteen 0 and one m are finite, distinguishable values whose
sample SD is m/4, which float64 cannot hold (it rounds to 0). Only exactly equal values may give
the "zero spread" note; a non-zero spread float64 cannot measure precisely is said to be not
assessable, for that reason.
"""

import math
import warnings
from dataclasses import replace

import pytest

from check_designs import direct_summary, repeats_of, warnings_of
from morphobricks_normalization import intensity_checks

M = math.ldexp(1.0, -1074)  # 5e-324, the smallest subnormal


def _images(medians):
    return [
        replace(direct_summary(f"img{i:02d}.tif", 1), median=(m,), p_high=(5.0,))
        for i, m in enumerate(medians)
    ]


def _median_notes(issues):
    return [
        i
        for i in issues
        if i.code == "image_outlier_not_assessable" and "in their median intensity" in i.message
    ]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_a_nonconstant_subnormal_repeat_spread_is_not_called_all_equal(k):
    # SD of [0]*15 + [k*m] is k*m/4: 0 in float64 for k = 1, 2; m for k = 3, which would put the
    # last repeat 3 (not 4) SDs away and miss it at the limit 3. Not assessable, never "zero".
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        issues = intensity_checks(repeats_of([0.0] * 15 + [k * M]))
    assert warnings_of(issues) == []
    assert not [i for i in issues if "(zero spread)" in i.message]
    (note,) = issues
    assert note.code == "repeat_shift_not_assessable"
    assert "(spread below float64 precision)" in note.message
    assert "not all equal" in note.message
    assert len(note.items) == 16


def test_the_review_example_is_not_all_equal():
    # ChatGPT bz B1, exactly: m = nextafter(0, 1), repeat values [0.0] * 15 + [m].
    issues = intensity_checks(repeats_of([0.0] * 15 + [math.nextafter(0.0, 1.0)]))
    assert ["(spread below float64 precision)" in i.message for i in issues] == [True]


def test_exactly_equal_subnormal_repeats_are_zero_spread():
    (note,) = intensity_checks(repeats_of([M] * 16))
    assert "(zero spread)" in note.message and "all have the value 4.94066e-324" in note.message


def test_an_image_among_nonconstant_subnormal_others_is_not_zero_spread():
    # Every image's others hold at least one m among zeros: their SD is below float64's range.
    issues = intensity_checks(_images([0.0] * 15 + [M, 2 * M]))
    notes = _median_notes(issues)
    assert not [n for n in notes if "(zero spread)" in n.message]
    (note,) = notes
    assert "(spread below float64 precision)" in note.message and len(note.items) == 17
    assert warnings_of(issues) == []


def test_images_among_exactly_equal_subnormal_others_are_zero_spread():
    # The last image's others are all m; every other image's others hold 1.0, a normal spread.
    issues = intensity_checks(_images([M] * 15 + [1.0]))
    notes = _median_notes(issues)
    assert [n.items for n in notes] == [("img15.tif",)] and "(zero spread)" in notes[0].message


def test_a_repeat_far_beyond_a_subnormal_deviation_is_still_flagged():
    # The ratio overflows whatever the rounding of the deviation: flagged, as before (bt).
    values = [M, -M, M, -M, M, -M, 1.0]
    issues = intensity_checks(repeats_of(values))
    assert [(i.code, i.items) for i in warnings_of(issues)] == [
        ("repeat_intensity_shift", ("c/r06",))
    ]


def test_a_finite_repeat_mean_whose_sum_overflows_is_judged():
    # ChatGPT bz B1 leftover: np.mean([1e308, 1.1e308]) is inf, the mean 1.05e308 is finite.
    summaries = repeats_of([1.05e308, 1.0500001e308, 1.0499999e308, 1.0500002e308])
    first = summaries[0]
    summaries[0:1] = [
        replace(first, source_relative_path="r00/a.tif", median=(1e308,)),
        replace(first, source_relative_path="r00/b.tif", median=(1.1e308,)),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        issues = intensity_checks(summaries)
    assert not [i for i in issues if "(overflow)" in i.message]
