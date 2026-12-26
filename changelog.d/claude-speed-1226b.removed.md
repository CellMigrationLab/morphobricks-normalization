- The old private names `pooling._merge`, `table_rows._TableState` and `table_rows._batch_records`,
  kept as aliases for programs that still read them. No program does; use `merge_counts`,
  `TableCheckState` and `check_batch_records`.
