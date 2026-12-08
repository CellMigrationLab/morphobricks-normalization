# Installing morphobricks-normalization

The plain tagged install is in the [entry guide](../usage.md#installation). The package is not on
a package index; it is installed from GitHub at a release tag.

## The `histology` extra

The image-to-scalar stain presets (`stain`: H&E, picrosirius red, trichrome; contract §3.4) need
scikit-image, through the optional extra `histology`:

```bash
python -m pip install "morphobricks-normalization[histology] @ git+https://github.com/CellMigrationLab/morphobricks-normalization.git@v0.11.0"
```

Upcoming release: v0.11.0 is not tagged yet.

## Development

For development, from a clone:

```bash
pip install -e ".[dev]"
python -m pytest
```

The rules for changing the repository are in [AGENTS.md](../../AGENTS.md); the developer
documentation is indexed in [docs/developer/README.md](../developer/README.md).
