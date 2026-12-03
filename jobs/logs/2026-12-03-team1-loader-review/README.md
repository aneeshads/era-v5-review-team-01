# Team 1 loader review: speed and test logs (3 Dec)

One laptop, CPU, Python 3.12.10, numpy 2.4.3. Cold start: each run writes its shards to a new temporary folder.

| File | What |
|---|---|
| `bench_before.log` | `tests/bench/bench_loader.py` run against `v5/` from main (fd76b8b) |
| `bench_after.log` | the same command on this branch; the manifest gives `payload_sha256` and `index_sha256` (the bench default) |
| `bench_after_without_shard_hashes.log` | the same with `--without-shard-hashes`, as current manifests are |
| `tests.txt` | pytest on `tests/gates/` and the marker of each of the 6 gates |

The bench logs come from 4d20be1. The commit after it changes only docstrings and a test, so the `loader.py` line numbers in the profile are 4 lower than in the current file.

Command: `PYTHONPATH=. python3 tests/bench/bench_loader.py`, plus `--without-shard-hashes` for the third log. Shape: B=256, T=4096, extra=4, 6 groups, 24 memmap shards of 2M uint32 tokens each, 1% of documents skipped.

| Stage | main | this branch | this branch, no shard hashes |
|---|---|---|---|
| construct | 22 ms | 19 ms | 18 ms |
| first batch | 92 ms | 11 ms | 10 ms |
| get_batch, world 1, mean of 50 | 83.1 ms (12.6M tokens/s) | 8.73 ms (120.2M tokens/s) | 8.70 ms (120.6M tokens/s) |
| get_batch, rank 0 of 8, mean of 50 | 11.1 ms | 1.90 ms | 1.93 ms |
| next_batch_id, sync, mean of 10 | 98.4 ms | 1.11 ms | 1.11 ms |
| next_batch_id, rank 0 of 8 with prefetch, mean of 10 | 88.9 ms | 1.27 ms | 1.24 ms |
| state_dict, first call | 45.2 ms | 46.3 ms | 170.9 ms |
| total wall, includes 3 s of sleeps | 17.4 s | 6.4 s | 6.4 s |

On main, `np.searchsorted` takes 3.25 s of the 4.62 s that 50 batches cost (70%): it computes the document id of every position. On this branch the same 50 batches take 0.56 s, and the largest costs are `cumsum` (0.17 s) and `_fill_row` (0.13 s).

Without shard hashes in the manifest, the first `state_dict` reads every shard once to fingerprint its contents: 125 ms more for these 192 MB. A `load_state_dict` of a new checkpoint does the same. Batch reads and `next_batch_id` do not trigger it.

Ordinary batches are bit-identical to main. f187cf5 matched main over 4,860 batches (worlds 1 and 4, with and without skipped documents, and the memmap shards above). This branch matches f187cf5 over 5,000 batches (worlds 1 and 4, with and without skipped documents). Both comparisons covered tokens, doc_ids, mask, prev_slot, group, hash and next_batch_id. Two outputs change on purpose:
- the first batch after `add_skip` has no memory links (`prev_slot` -1) and its own hash;
- `state_dict` carries `manifest_version` 3 and a fingerprint of the shard contents.

A `state_dict` saved by f187cf5 still loads and continues with the same batches. The comparison scripts are not in this folder.

Sync check: not applicable on CPU. Neither file imports torch, so there are no device tensors and no host-device copies. TODO on CUDA.
