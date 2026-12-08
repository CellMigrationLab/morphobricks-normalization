"""A spread below float64's normal range is not "all equal" (ChatGPT bz B1).

The smallest subnormal m = 2**-1074: fifteen 0 and one m are finite, distinguishable values whose
sample SD is m/4, which float64 cannot hold (it rounds to 0). Only exactly equal values may give
the "zero spread" note. Where the robust deviation is below the smallest normal float64, the
comparison is judged in exact rational arithmetic (independent review of #140), never refused.
"""

import math
import random
import sys
import warnings
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from check_designs import direct_summary, repeats_of, warnings_of
from morphobricks_normalization import IntensityCheckSettings, intensity_checks, stable_spread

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
    # Boundary constructions (ChatGPT ca B2): MADs either side of T / C, values near 3 * C * A.
    pool += [A, -A, A + M, -(A + M), A - M, TINY, -TINY, 3 * TINY, -3 * TINY]
    pool += _nearest_floats(3 * C * Fraction(A)) + _nearest_floats(3 * C * Fraction(A + M))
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


# ChatGPT ca review of #140. B1: the overflow fallback of the repeat mean lost a representable
# mean (it scaled the values down, which rounded 32 * m / 5 to 0). B2: a robust deviation whose
# exact value is just below 2**-1022 but which float64 rounds up to it skipped the exact rule.

BIG = sys.float_info.max
TINY = math.ldexp(1.0, -1022)  # the smallest normal float64, T
C = Fraction(1.482602218505602)  # NORMAL_CONSISTENCY, exactly
# The largest MAD whose exact robust deviation C * A is below T; float64 rounds C * A up to T.
A = 3037631787648292 * M
assert C * Fraction(A) < TINY <= C * Fraction(A + M) and 1.482602218505602 * A == TINY


def _repeats_of_images(groups):
    """One biological repeat per entry of ``groups``, one image per median of the entry."""
    return [
        replace(
            direct_summary(f"r{k:02d}/img{i}.tif", 1),
            biological_repeat=f"r{k:02d}",
            median=(float(v),),
        )
        for k, medians in enumerate(groups)
        for i, v in enumerate(medians)
    ]


def _shifted(issues):
    return [i.items[0] for i in issues if i.code == "repeat_intensity_shift"]


def _image_outliers(issues):
    return [i.items[0] for i in issues if i.code == "image_intensity_outlier"]


def test_ca_b1_a_cancelling_mean_of_huge_medians_is_not_zero():
    # Five medians in path order, the exact mean 32m/5, float64's 6m; fifteen repeats of 0.
    medians = [BIG, BIG, -BIG, -BIG, 32 * M]
    with np.errstate(over="ignore"):
        assert stable_spread.mean(medians) == 6 * M
    issues = intensity_checks(_repeats_of_images([[0.0]] * 15 + [medians]))
    assert not [
        i
        for i in issues
        if "(zero spread)" in i.message
        and i.channel == "C0"
        and i.code == "repeat_shift_not_assessable"
    ]
    assert _shifted(issues) == ["c/r15"]
    shift = next(i for i in issues if i.code == "repeat_intensity_shift")
    assert "the mean of its 5 image medians, 2.96439e-323, is 4 robust deviations" in shift.message


def test_ca_b1_the_images_of_that_repeat_are_said_to_overflow():
    # Images are judged by their medians, never averaged: the others of each image hold +-M,
    # whose robust deviation is past float64, so each is not assessable (overflow), as before.
    medians = [BIG, BIG, -BIG, -BIG, 32 * M]
    issues = intensity_checks(_images(medians))
    assert _median_notes(issues) and "(overflow)" in _median_notes(issues)[0].message
    assert _image_outliers(issues) == []


@pytest.mark.parametrize(
    "values",
    [
        [1e308, 1.1e308],  # the bz B1 case, unchanged
        [BIG, BIG, -BIG, -BIG, 32 * M],
        [BIG, BIG, -BIG, M],
        [BIG, BIG, -BIG, 1.0, -1.0],
        [BIG, BIG, BIG, -BIG, -BIG, -BIG, 3 * M],
        [BIG, BIG, -BIG, -BIG, -M],
        [BIG, BIG, -BIG, -BIG, 0.0],
        [-BIG, -BIG, BIG, BIG, -0.0, 5 * M, -2 * M],
    ],
)
def test_the_overflow_mean_is_the_exact_mean_rounded_once(values):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direct = float(np.mean(values))
        assert not math.isfinite(direct)
        assert stable_spread.mean(values) == float(sum(map(Fraction, values)) / len(values))


def test_a_finite_numpy_mean_is_kept_bit_for_bit():
    rng = random.Random(7)
    for _ in range(200):
        values = [rng.uniform(-1e3, 1e3) for _ in range(rng.randint(2, 9))]
        assert stable_spread.mean(values) == float(np.mean(values))
    assert stable_spread.mean([0.1] * 3) == float(np.mean([0.1] * 3))


def test_ca_b2_a_deviation_rounded_up_to_tiny_is_judged_exactly_repeats():
    # Median 0, MAD A, the exact deviation C * A just below T; float64 gives T and the ratio
    # exactly 3, so nothing was flagged. Exactly, 3T - 3 * C * A > 0: flagged.
    values = [-A, -A, -A, 0.0, A, A, 3 * TINY]
    assert _exact_beyond(3 * TINY, values)
    assert _shifted(intensity_checks(repeats_of(values))) == ["c/r06"]


def test_ca_b2_a_deviation_rounded_up_to_tiny_is_judged_exactly_images():
    # The others of the last image: median 0, MAD A (seven values, so no average rounds).
    medians = [-A, -A, -A, 0.0, A, A, A, 3 * TINY]
    others = medians[:-1]
    assert _exact_beyond(3 * TINY, others)
    assert _image_outliers(intensity_checks(_images(medians))) == ["img07.tif"]


def _nearest_floats(target):
    """The float64 just below, at (if any) and just above an exact rational ``target``."""
    below = float(target)
    if Fraction(below) >= target:
        below = math.nextafter(below, -math.inf)
    above = math.nextafter(below, math.inf)
    return [below, above] + ([above] if Fraction(above) == target else [])


@pytest.mark.parametrize("mad", [A - M, A, A + M, A + 2 * M])
def test_both_sides_of_tiny_and_close_strict_inequalities(mad):
    # Median 0 and MAD ``mad``: below T (A and less) the exact rule decides the floats nearest
    # 3 * C * mad on either side; from A + M up the deviation is normal, the float route as before.
    for x in _nearest_floats(3 * C * Fraction(mad)):
        values = [-mad, -mad, -mad, 0.0, mad, mad, x]
        array = np.array(values)
        got = _shifted(intensity_checks(repeats_of(values))) == ["c/r06"]
        if C * Fraction(mad) < TINY:
            assert got == bool(_exact_beyond(x, values)), (mad, x)
        else:
            deviation = 1.482602218505602 * mad
            assert (
                stable_spread.needs_exact(deviation, lambda a=array: a, 1.482602218505602) is False
            )
            assert got == (x / deviation > 3), (mad, x)


def test_needs_exact_is_decided_by_the_float_deviation_away_from_tiny():
    def never():
        raise AssertionError("the values are read only near 2**-1022")

    for deviation in (2 * TINY, 1e-300, 1.0, 1e300, math.inf):
        assert stable_spread.needs_exact(deviation, never, 1.482602218505602) is False
    for deviation in (M, TINY / 2, math.nextafter(TINY, 0.0), stable_spread.LOST):
        assert stable_spread.needs_exact(deviation, never, 1.482602218505602) is True


def test_an_sd_rounded_up_to_tiny_is_judged_exactly():
    # MAD 0 and an exact SD just below T that float64 may round to T: the SD's rule, exactly.
    for k in range(-3, 4):
        s = Fraction(TINY) * 4 + k * Fraction(M)  # [0] * 15 + [s]: the SD is s / 4
        values = [0.0] * 15 + [float(s)]
        for limit in (3.0, 4.0, math.nextafter(4.0, 0.0)):
            settings = IntensityCheckSettings(outlier_limit=limit)
            got = _shifted(intensity_checks(repeats_of(values), settings)) == ["c/r15"]
            assert got == _exact_beyond(values[-1], values, Fraction(limit)), (k, limit)


def test_exact_ties_are_not_beyond_the_limit():
    # [0] * 15 + [k * m]: the last repeat is exactly 4 SDs away; at the limit 4 it is a tie.
    for k in (1, 2, 3, 4):
        values = [0.0] * 15 + [k * M]
        at = IntensityCheckSettings(outlier_limit=4.0)
        assert _shifted(intensity_checks(repeats_of(values), at)) == []
        below = IntensityCheckSettings(outlier_limit=math.nextafter(4.0, 0.0))
        assert _shifted(intensity_checks(repeats_of(values), below)) == ["c/r15"]


def _repeat_value(medians):
    """The documented repeat value: equal medians exactly; np.mean where finite, else exact."""
    if min(medians) == max(medians):
        return medians[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direct = float(np.mean(medians))
    return direct if math.isfinite(direct) else float(sum(map(Fraction, medians)) / len(medians))


def test_mixed_sign_multi_image_repeats_with_cancellation_match_the_exact_rule():
    rng = random.Random(20261209)
    huge = [BIG, -BIG, 1e308, -1e308]
    small = [0.0, -0.0, M, -M, 3 * M, 32 * M, A, -A, TINY, 3 * TINY, 1e-300, -1e-300]
    for _ in range(150):
        groups = []
        for _ in range(rng.randint(4, 9)):
            if rng.random() < 0.4:  # cancelling huge medians around a small remainder
                pair = rng.choice(huge)
                group = [pair, -pair] * rng.randint(1, 2) + [rng.choice(small)]
                rng.shuffle(group)
            else:
                group = [rng.choice(small) for _ in range(rng.randint(1, 3))]
            groups.append(group)
        values = [_repeat_value(g) for g in groups]
        issues = intensity_checks(_repeats_of_images(groups))
        want = [f"c/r{j:02d}" for j, v in enumerate(values) if _exact_beyond(v, values)]
        assert _shifted(issues) == want, groups
