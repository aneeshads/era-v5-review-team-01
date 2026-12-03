# Team 1 loader review: speed and test logs (3 Dec)

One laptop, CPU, Python 3.12.10, numpy 2.4.3. Cold start: each run writes its shards to a new temporary folder.

| File | What |
|---|---|
| `bench_before.log` | `tests/bench/bench_loader.py` run against `v5/` from main (fd76b8b) |
| `bench_after.log` | the same command on this branch |
| `tests.txt` | `PYTHONPATH=. python -m pytest -q tests/gates/` and the gate markers |

Command: `PYTHONPATH=. python tests/bench/bench_loader.py`. Shape: B=256, T=4096, extra=4, 6 groups, 24 memmap shards of 2M uint32 tokens each, 1% of documents skipped.

| Stage | main | this branch |
|---|---|---|
| construct | 22 ms | 21 ms |
| first batch | 92 ms | 11 ms |
| get_batch, world 1, mean of 50 | 83.1 ms (12.6M tokens/s) | 9.6 ms (109.4M tokens/s) |
| get_batch, rank 0 of 8, mean of 50 | 11.1 ms | 2.07 ms |
| next_batch_id, sync, mean of 10 | 98.4 ms | 1.17 ms |
| next_batch_id, rank 0 of 8 with prefetch, mean of 10 | 88.9 ms | 3.28 ms |
| state_dict | 45.2 ms | 45.7 ms |
| total wall, includes 3 s of sleeps | 17.4 s | 7.4 s |

On main, `np.searchsorted` takes 3.25 s of the 4.62 s that 50 batches cost (70%): it computes the document id of every position. On this branch the same 50 batches take 0.74 s, and the largest costs are `_fill_row` (0.23 s) and `cumsum` (0.18 s).

Batches are bit-identical to main. This was checked over 4,860 batches (worlds 1 and 4, with and without skipped documents, and the memmap shards above): tokens, doc_ids, mask, prev_slot, group, hash, state_dict and next_batch_id all match.

Sync check: not applicable. Neither file uses torch, so there are no device tensors and no host-device copies.
