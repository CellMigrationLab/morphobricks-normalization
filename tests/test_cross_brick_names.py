"""The names the other bricks import from normalization are in its ``__all__`` (roadmap GR1).

The GR1 survey (Spec ``tools/public_imports.py``) found these names imported by the other bricks'
source from the submodules that define them while the package did not declare them public.
"""

import importlib

import pytest

import morphobricks_normalization as package

CROSS_BRICK = {
    "regions": ("EMPTY_REGION", "RegionMaskError", "check_region"),
    "contracts": ("ResolverVersionError", "refuse_resolver_version"),
    "rgb": ("RGB_CHANNELS", "check_rgb"),
    "dtypes": ("is_integer",),
    "ranges": ("DEFAULT_PERCENTILE",),
    "scope_words": ("canonical_scope",),
    "channels": ("CHANNEL_ID_PATTERN",),
}


@pytest.mark.parametrize(
    ("module", "name"), [(m, n) for m, names in CROSS_BRICK.items() for n in names]
)
def test_the_name_is_declared_public_and_is_the_submodules(module, name):
    assert name in package.__all__
    assert getattr(package, name) is getattr(
        importlib.import_module(f"morphobricks_normalization.{module}"), name
    )


def test_the_settings_route_gives_the_same_default_percentile():
    """The other bricks import ``DEFAULT_PERCENTILE`` from ``settings``: that route stays."""
    from morphobricks_normalization import settings

    assert settings.DEFAULT_PERCENTILE is package.DEFAULT_PERCENTILE


def test_the_package_lists_each_name_once():
    assert len(package.__all__) == len(set(package.__all__))
