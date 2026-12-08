"""A spread below float64's normal range is not "all equal" (ChatGPT bz B1).

The smallest subnormal m = 2**-1074: fifteen 0 and one m are finite, distinguishable values whose
sample SD is m/4, which float64 cannot hold (it rounds to 0). Only exactly equal values may give
the "zero spread" note. Where the robust deviation is below the smallest normal float64, the
comparison is judged in exact rational arithmetic (independent review of #140), never refused.
"""

import math
import random
import warnings
from dataclasses import replace
from fractions import Fraction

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
def test_a_nonconstant_subnormal_repeat_spread_is_judged_exactly(k):
    # SD of [0]*15 + [k*m] is k*m/4: 0 in float64 for k = 1, 2 (the false "all equal" note); m
    # for k = 3, which put the last repeat 3 (not 4) SDs away. Judged exactly: 4 SDs, flagged.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        issues = intensity_checks(repeats_of([0.0] * 15 + [k * M]))
    assert [(i.code, i.items) for i in issues] == [("repeat_intensity_shift", ("c/r15",))]
    assert "is 4 robust deviations from 0" in issues[0].message
    shown = {1: "1.23516e-324", 2: "2.47033e-324", 3: "3.70549e-324"}[k]  # k * m / 4, exactly
    assert f"robust deviation {shown}, the standard deviation" in issues[0].message


def test_the_review_example_is_not_all_equal():
    # ChatGPT bz B1, exactly: m = nextafter(0, 1), repeat values [0.0] * 15 + [m].
    issues = intensity_checks(repeats_of([0.0] * 15 + [math.nextafter(0.0, 1.0)]))
    assert [i.code for i in issues] == ["repeat_intensity_shift"]


def test_exactly_equal_subnormal_repeats_are_zero_spread():
    (note,) = intensity_checks(repeats_of([M] * 16))
    assert "(zero spread)" in note.message and "all have the value 4.94066e-324" in note.message


def test_an_image_among_nonconstant_subnormal_others_is_not_zero_spread():
    # img16 (2m) is 8 SDs (m/4) from its others [0]*15 + [m]; img15 (m) is 2 SDs (m/2) away.
    issues = intensity_checks(_images([0.0] * 15 + [M, 2 * M]))
    assert _median_notes(issues) == []
    assert [(i.code, i.items) for i in warnings_of(issues)] == [
        ("image_intensity_outlier", ("img16.tif",))
    ]
    assert "is 8 robust deviations" in issues[0].message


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


# Independent review of #140: a deviation below 2**-1022 still holds many significant digits.
# Values below the normal range are judged exactly (rational arithmetic), never refused.


def test_repeats_of_a_subnormal_mad_are_judged_exactly():
    # MAD 2e-310, robust deviation about 2.97e-310: the last repeat is about 3.4e9 of them away.
    issues = intensity_checks(repeats_of([1e-310, -1e-310] * 3 + [1e-300]))
    assert [(i.code, i.items) for i in issues] == [("repeat_intensity_shift", ("c/r06",))]
    assert "robust deviation 2.9652e-310" in issues[0].message


def test_an_image_among_subnormal_mad_others_is_judged_exactly():
    issues = intensity_checks(_images([1e-310, -1e-310] * 4 + [1e-300]))
    assert [(i.code, i.items) for i in warnings_of(issues)] == [
        ("image_intensity_outlier", ("img08.tif",))
    ]
    assert not [i for i in issues if "float64 precision" in i.message]


def test_a_subnormal_sd_is_judged_exactly():
    # Exact distance 4.1235 (float64 also gave 4.12): flagged at the limit 3.
    issues = intensity_checks(repeats_of([0.0] * 14 + [M, 2 * M, 1e-320]))
    assert [(i.code, i.items) for i in issues] == [("repeat_intensity_shift", ("c/r16",))]
    assert "is 4.12 robust deviations" in issues[0].message


def test_a_mad_of_one_subnormal_step_gives_the_exact_distance():
    # MAD = m; float64 rounds 1.4826 * m to m (distance 10), the exact distance is 6.74.
    issues = intensity_checks(repeats_of([0.0, M, -M, M, -M, 0.0, 0.0, 10 * M]))
    assert [(i.code, i.items) for i in issues] == [("repeat_intensity_shift", ("c/r07",))]
    assert "is 6.74 robust deviations" in issues[0].message


def test_a_mad_that_float64_rounds_to_0_is_judged_exactly():
    # Re-review of #140: the float MAD is (0 + m) / 2 = 0, the exact MAD m / 2 > 0; the SD
    # fallback hid the repeat at 1e-300, which the exact rule puts far beyond the limit.
    issues = intensity_checks(repeats_of([-0.0, -0.0, -M, 1e-300]))
    assert [(i.code, i.items) for i in issues] == [("repeat_intensity_shift", ("c/r03",))]


def _exact_beyond(value, values, limit=Fraction(3)):
    """The documented detector rule in exact rationals: None where all values are equal."""
    exact = sorted(Fraction(v) for v in values)
    if exact[0] == exact[-1]:
        return None

    def middle(xs):
        xs = sorted(xs)
        half, odd = divmod(len(xs), 2)
        return xs[half] if odd else (xs[half - 1] + xs[half]) / 2

    centre = middle(exact)
    gap = abs(Fraction(value) - centre)
    mad = middle([abs(x - centre) for x in exact])
    if mad > 0:
        return gap > limit * Fraction(1.482602218505602) * mad
    average = sum(exact) / len(exact)
    variance = sum((x - average) ** 2 for x in exact) / (len(exact) - 1)
    return gap * gap > limit * limit * variance


def _draw(rng):
    pool = [0.0, -0.0, M, -M, 2 * M, 3 * M, -5 * M, 1e-320, -1e-320, 1e-310, -1e-310, 1e-300]
    pool += [1.0, 2.2e-308]
    return [
        rng.choice(pool) if rng.random() < 0.85 else rng.uniform(-1e-308, 1e-308)
        for _ in range(rng.randint(4, 14))
    ]


def test_subnormal_and_mixed_cases_match_the_exact_rule():
    # Seeded fuzz (re-review of #140): every flag, repeat and image routes, equals the exact rule.
    rng = random.Random(20261208)
    for _ in range(300):
        values = _draw(rng)
        issues = intensity_checks(repeats_of(values))
        got = {i.items[0] for i in issues if i.code == "repeat_intensity_shift"}
        want = {f"c/r{j:02d}" for j, v in enumerate(values) if _exact_beyond(v, values)}
        assert got == want, values
        if len(values) >= 5:
            issues = intensity_checks(_images(values))
            got = {i.items[0] for i in issues if i.code == "image_intensity_outlier"}
            others = [values[:j] + values[j + 1 :] for j in range(len(values))]
            want = {f"img{j:02d}.tif" for j, v in enumerate(values) if _exact_beyond(v, others[j])}
            assert got == want, values
