# Public release checklist

The refactoring is isolated on `release/public-v1`. Existing branches, worktrees,
research environments and remote jobs must not be reset or overwritten.

## Verification

The executed checks and their limits are recorded in [VERIFICATION.md](VERIFICATION.md).

```bash
uv sync --locked --extra cpu --extra all
uv run --no-sync ruff check src tests
uv run --no-sync pytest
uv run --no-sync python -m aftermath_kv.smoke
scripts/reproduce_paper.sh short --profile paper/short/qwen3_8b.toml --dry-run
uv build
```

Also install the wheel in a clean environment and run the smoke test and bundled
config dry run from outside the checkout. GPU tests and full multi-day campaigns
are a separate validation tier; a passing CPU suite does not establish GPU
throughput, memory capacity or exact paper scores. Keep the vLLM environment
separate from the Transformers calibration/evaluation environment.

## License and current citation

The maintainer selected MIT, recorded in `LICENSE` and package metadata. The
current citation is the supplied 2026 StiefAttention preprint (arXiv:2601.21686),
recorded in both citation files and the README. Its original title is retained;
the AfterMath-specific citation can be substituted later.

The public source repository is <https://github.com/eml-eda/aftermath>.

## Publication and maintenance

1. Commit the reviewed AfterMath release changes and create the new public
   repository from a source-only snapshot, with a fresh initial commit.
2. Verify the public repository URL in citation/package documentation when
   creating a fork or moving the project.
3. Confirm which protocol cohorts/table rows form the final paper and publish
   immutable model/token/result manifests at approved archive URLs if desired.
4. Complete third-party notice review, including derived Transformers code and
   runtime-fetched PALU/ReCalKV kernels and their original license headers.
5. Revoke any previously exposed credentials. Historical token-like literals
   were detected in older branches; the release does not test or repeat them.

## Do not publish the existing Git history

An ordinary release branch still includes old ancestors. Deleting a file at the
tip, or making an orphan branch in the same publicly accessible repository, does
not remove reachable old refs or revoke a credential. No history rewrite or
force-push was performed during this cleanup.

After reviewing and committing the release snapshot:

```bash
python scripts/export_public_snapshot.py --output /tmp/aftermath-kv-public-v1.tar.gz
```

The exporter requires a clean tree, checks tracked source for obvious credential
literals and rejects checkpoints/datasets/generated logs. It archives **files
only**, never `.git`, and writes a SHA-256 sidecar. Extract into a separate new
directory/repository if you want a history-free public root commit. Preserve this
research repository privately. Publishing is a separate, explicit maintainer action.

This snapshot procedure does not claim to purge copies, caches, existing remote
history or credential exposure. Do not push all branches/tags to the public repo.
