# Release migration

The release was prepared in an isolated `release/public-v1` worktree based on
`weekend-short-campaign` at `7c9b0e42709f68b56653b0a807b0fba4dea7e93e`.
Two audited `explo` commits (`a08f725`, `c8914b0`) carried corrected Phi/Qwen
campaign configurations. Relevant unpublished source fixes and numerical tests
were copied from the research checkout; its files, branches, environments and
running experiments were not changed.

## Branch consolidation

The audited refs are the local and `origin/*` refs present in the research clone;
no remote history was rewritten or pushed. Relative to the chosen base:

| Branch | Disposition |
|---|---|
| `weekend-short-campaign` (`7c9b0e4`) | Primary retained-checkpoint experiment branch; release base |
| `vllm_support` (`9da4a5f`) | Already an ancestor; preserve its optional, separately locked runtime and audited newer source fixes |
| `main` (`71f2d69`), `multigpu` (`49da51d`) | Already ancestors; no additional merge needed |
| `explo` (`c8914b0`) | Cherry-picked its two non-ancestor Phi/Qwen campaign-config commits |
| `luca` (`4f29f7c`) | Older divergent training/evaluation/plot changes, including Transformers 4.57 and old fallback behavior; no blanket merge into the newer runtime |
| `qwen3-support` (`a845581`) | Older divergent setup/images/policy plotting; current Qwen runtime and retained plot tools supersede it |
| `origin/main-backup` (`75dd540`) | Historical backup, not a release source; contains legacy hygiene/history concerns |

The release also imports explicitly audited numerical fixes/tests from the
primary research worktree that had not yet been committed. The original dirty
worktree remains available; this is not a reset, stash, or blanket branch merge.
The source inventory below identifies those retained files. Fresh public runs
are hash-pinned to the actual installed source, not to a required branch name.

## Canonical imports

### AfterMath naming

The public method is **AfterMath** (formerly PALU++ / BeyondAttention), installed
as `aftermath-kv` and imported as `aftermath_kv`. New CLI commands are
`aftermath-kv`, `aftermath-evaluate`, and `aftermath-paper`. The three old
`stief-*` entry points remain aliases; `stief_attention.*` imports lazily resolve
to the same canonical module/class objects rather than registering methods twice.
This also covers the relocated modules recorded in `source_modules.json`.

Use `--methods aftermath` with the short-paper runner or `--method aftermath`
with cache-composition runs. The experiment storage identifiers remain
`palu_plus_plus` / `palu_decoder_refined`; original manifests, filenames and
checkpoint layouts are not rewritten. Ordinary PALU, MLP+QR and DirectQR retain
their own method identities. The generic pipeline continues to select the
`palu` adapter with `decoder_finetune = true`, as before.

Environment options now use `AFTERMATH_*`, with `STIEF_*` as fallback aliases.
The new spelling wins when both are set. Install in a separate environment from
an actively running research job. Source-hash guards intentionally detect the
rename: use a fresh output root for a new release run, or finish an existing run
with its original checkout. Naming compatibility is not permission to edit
provenance or bypass source-change checks.

| Former path | Public package |
|---|---|
| `models/` | `aftermath_kv.models` |
| `decompose/` | `aftermath_kv.decomposition` |
| `decompose/training.py` | `aftermath_kv.training.stief` |
| `decompose/training_utils.py` | `aftermath_kv.training.losses` |
| `plots/datautils.py` | `aftermath_kv.data.calibration` |
| `eval/datautils.py` | `aftermath_kv.data.evaluation` |
| `palu.py`, `recalkv.py` | `aftermath_kv.decomposition` |
| `palu_finetune.py` | `aftermath_kv.training.palu` |
| Root training/build scripts | `aftermath_kv.commands` |
| `eval/evaluate.py` | `aftermath_kv.evaluation.evaluate` / `aftermath-evaluate` |
| `plots/` | `aftermath_kv.reporting` |
| Quantization/eviction | `aftermath_kv.cache` |
| Phi diagnosis tools | `aftermath_kv.research` |

`source_migration.json` records the detailed initial relocation inventory.
Subprocesses now use installed Python modules, not source-file paths or
`sys.path` edits. Configs are authored once under `configs/` and bundled in wheels.
Experiment outputs remain relative to the caller, never inside site-packages.

## Removed from the release, recoverable in research history

- Machine-specific shell launchers and one-off recovery/scheduling wrappers.
- Pre-fix Phi campaign configs superseded by corrected SDPA/absolute-RoPE profiles.
- Local atlas ingestion lists, handoff/export prompts, personal result-directory
  priorities, and scripts that assumed uploaded ZIPs in the checkout root.
- Unused QAT/PTB/local-disk evaluation loaders; the public PPL path is WT2/C4.
- Binary C4 sampling-index files, replaced losslessly by
  `resources/c4_windows.json` (256 document IDs and token offsets).
- Standalone unvalidated reasoning scheduling experiments.

Numerical helpers formerly hidden inside retired Phi runners were extracted to
`research/common.py`; numerical tests remain. The two decoder-refinement loops
were **not** silently fused: their minibatch scheduling/protocols differ, and
the paired objective ablation needs both candidate and selected states.

No result archives, checkpoints, datasets, notebooks or generated paper images
were copied into the release. No research Git history was rewritten. Old
artifact readers and the `stief_attention` namespace remain supported. The old
top-level `models`/`decompose` packages and machine-specific shell commands are
not installed as a second public API. Resume an old campaign with
its original checkout, or start a fresh release run rather than editing its
provenance records.
