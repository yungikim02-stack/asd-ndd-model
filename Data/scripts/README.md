# Running the data workflows

`data.py` is the shared command-line entry point. Listing jobs, displaying commands, and checking status require only system Python. Running a worker uses `.envs/data_qc/bin/python` automatically.

```bash
cd '/workspace/asd-ndd-model'
python3 Data/scripts/data.py list
python3 Data/scripts/data.py 00_status
python3 Data/scripts/data.py --dry-run 03_qc h5ad -- --max-libraries 1
```

Remove `--dry-run` to execute the selected job. Arguments after `--` are passed directly to the worker. Running without arguments displays help. The entry point runs the selected job, so use `00_status` to inspect an existing integration. A stage can be selected by its full name, number, or short name, for example `03_qc`, `03`, or `qc`.

| Order | Stage | Jobs | Purpose |
|---|---|---|---|
| 00 | `00_status` | Status | Summarize existing JSON status files in read-only mode |
| 01 | `01_acquisition` | `download`, `monitor` | Download public atlases, verify integrity, and record status |
| 02 | `02_metadata` | `audit-captures`, `audit-overlap` | Verify capture identities and document donor or barcode overlap |
| 03 | `03_qc` | `h5ad`, `parallel-h5ad`, `geo`, `non-geo`, `prepare-non-geo`, `validate-counts` | Convert formats, apply common QC and doublet screening, and validate counts |
| 04 | `04_integration` | `finalize`, `supervise` | Check completion criteria and merge raw counts across the union of genes |
| 05 | `05_maintenance` | `geo-retries`, `resolve-geo`, `recover-mathys`, `recover-metadata` | Retry failures, reconcile completion records, and recover historical runs |

`status` only reads existing JSON status files. `acquisition monitor` **updates** progress records. Select a historical recovery job explicitly when addressing its corresponding failure.

The entry point dispatches to the existing workers and shared modules. Their paths and filenames are preserved for running jobs and source hashes used in reproduction.

| Implementation area | Modules |
|---|---|
| Shared QC and gene alignment | `common_qc.py`, `gene_harmonization.py`, `frozen_gene_reference.py` |
| Source and capture metadata | `geo_sources.py`, `h5ad_sources.py`, `geo_capture_metadata.py`, `geo_h5ad_metadata.py`, `hwang_author_metadata.py`, `gse222494_reference.py` |
| Reading large inputs | `source_readers.py`, `source_read_mirrors.py`, `stream_10x_h5.py`, `stream_gene_csv.py`, `stream_mtx_prescreen.py` |
| Count merging | `merge_shards.py` (called by `integration finalize`) |
| Historical I/O recovery | `accelerate_h5ad_reads.py` (an administration tool that replaces a running coordinator, so it is called separately from the workflow) |

Pass `-- --help` to display the selected worker's own argument help. `audit-captures`, `audit-overlap`, `validate-counts`, and `resolve-geo` have fixed arguments and provide no separate argparse help. The entry point reports extra arguments such as `--help` for these jobs before dispatch.
