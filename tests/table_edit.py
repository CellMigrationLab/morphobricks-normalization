"""Test helpers: change cells of a written ``plane_histograms.parquet`` (schema version 6)."""

import pyarrow as pa
import pyarrow.parquet as pq


def edit_table(path, changes, row=0):
    """Set ``changes`` (column -> value; None for null) in one row of a table, in place."""
    table = pq.read_table(path)
    for column, value in changes.items():
        index = table.column_names.index(column)
        field = table.schema.field(index)
        values = table.column(column).to_pylist()
        values[row] = value
        table = table.set_column(index, field, pa.array(values, type=field.type))
    pq.write_table(table, path)
    return path


def edit_rows(path, change):
    """Replace the table with ``change(columns)``: ``columns`` maps every name to its values."""
    table = pq.read_table(path)
    columns = {name: table.column(name).to_pylist() for name in table.column_names}
    change(columns)
    arrays = [pa.array(columns[f.name], type=f.type) for f in table.schema]
    pq.write_table(pa.Table.from_arrays(arrays, schema=table.schema), path)
    return path


def cell(path, column, row=0):
    """Return one cell of a table."""
    return pq.read_table(path).column(column)[row].as_py()
