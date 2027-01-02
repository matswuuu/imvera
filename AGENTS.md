# Imvera

Local-first, CLI-only tool for cataloging large image collections (the first use case is cosplay photos). It scans, hashes, dedupes, ranks, tags, describes and searches images. All AI runs locally, except that the AI duplicate check (`duplicates ai-check`), the best-copy assessment (`duplicates rank`) and AI tagging (`tag`, method `ai`) talk to whatever OpenAI-compatible server the user configures, which can be OpenAI's cloud API, and web tagging (`tag`, method `web`) uploads pictures to Google Cloud Vision.

The 0.1 packages (and `trash`, `quality`, `workers`) exist; `search` doesn't yet. If a file or command below doesn't exist yet, create it to match this file instead of choosing an alternative, and update this file once it exists.

## Stack (settled; don't substitute or add alternatives without asking)
- Python 3.14+, **uv** (commit `uv.lock`), src layout `src/imvera/`.
- Typer CLI; YAML config validated by Pydantic (defaults in `config/default.yaml`).
- SQLite via SQLAlchemy 2; schema changes only through Alembic migrations in `migrations/`, never `create_all` in app code.
- Pillow, OpenCV, ImageHash; ONNX Runtime for inference. PyTorch is for model experimentation only, not a runtime dependency.
- The `openai` SDK (Chat Completions API) for models behind an API server: OpenAI, or local servers (Ollama, LM Studio, llama.cpp, vLLM) through `base_url`. API keys come from an environment variable named in the config, never from the config or the catalog.
- Reverse image search: Google Cloud Vision Web Detection over its REST API with stdlib `urllib`; no Google SDK.
- ExifTool (external binary) for all EXIF/XMP reads and writes.
- watchdog for file-change notifications (`imvera watch`).
- Logging: stdlib `logging`, not Loguru.
- Tests: pytest.

## Environment and commands
- Docker is the supported way to run Imvera; users don't install it on the host. `Dockerfile` builds a slim image (locked deps from `uv.lock` via `uv sync --frozen --no-dev --no-editable`, plus ExifTool) that runs as non-root with entrypoint `imvera`. In the container the catalog lives on the `/data` volume, photo folders are mounted under `/photos/<name>`, and `$IMVERA_CONFIG=/etc/imvera/config.yaml` (baked from `docker/config.yaml`). New runtime needs (system packages, native libs for OpenCV/ONNX Runtime, model dirs) must be added to the image, and user-facing run instructions go in `README.md` as Docker/Compose examples. Check with `docker build -t imvera .`. `.dockerignore` is an allowlist: add new top-level paths the build needs.
- Dev env is a Nix flake: run `nix develop` first. It provides Python, uv, exiftool and the native libs OpenCV/ONNX Runtime need. On NixOS, wheels with native code can fail to load outside the devShell.
- `uv sync`, then run everything through `uv run ...` (the CLI: `uv run imvera --help`).
- Before committing: `uv run ruff format`, `uv run ruff check --fix`, `uv run mypy` (strict), `uv run basedpyright`, `uv run pytest`. Or run everything with `pre-commit run --all-files`.
- Single test: `uv run pytest tests/path/test_x.py::test_name`.
- Migrations: `uv run alembic revision --autogenerate -m "..."`, then `uv run alembic upgrade head`. Alembic targets the configured `catalog.database` (honours `$IMVERA_CONFIG`); pass `-x db=.dev/catalog.db` to use a scratch catalog. `tests/test_storage.py::test_migrations_match_the_models` fails when a model changed without a migration. The app applies migrations itself (`imvera init`, or automatically before any write).

## Architecture
- Modular monolith with three strict boundaries. Each feature is its own package under `src/imvera/`:
  - **Catalog** (what exists and where): `scanner`, `catalog`, `metadata`, `hashing`, `storage`
  - **Intelligence** (content and quality): `tagging`, `quality`
  - **Management** (grouping, search, organizing): `deduplication`, `trash`, `search`, `workers`
  - Cross-cutting: `config` (Pydantic settings; a leaf every package may import) and `cli` (Typer; one module per feature, the only place that wires packages together).
- The catalog must keep working with every AI model removed. Catalog code must not import tagging/quality or onnxruntime/torch/openai. Import heavy ML deps and `openai` lazily. `tests/test_architecture.py` and ruff's `banned-module-level-imports` enforce this.
- Each package declares its own tables in `<package>/schema.py` on `storage.Base`; `migrations/env.py` imports every schema module (add new ones there).
- `images` holds one row per distinct content (SHA-256), `files` one row per path. Exact duplicates are files sharing an image; tags attach to images, so they follow moved or copied files. When a file's bytes change, the indexer reports a `ContentChange` through its hook and `cli/scan.py` copies the manual tags to the new content (catalog must not import tagging).
- Scans never hold the SQLite write lock while hashing or decoding; only each batch's short read and write steps do.
- `migrations/` and `config/default.yaml` are bundled into the wheel (`force-include` in `pyproject.toml`); `imvera.resources` locates them in both a checkout and an install.
- Every model implements the common interface `load(config)` / `process(image)` / `unload()` (see `tagging/models`); models that compare two images implement `PairModel`, the same lifecycle with `process(pair)`. Add new models through those interfaces, not by editing core code.
- Duplicate detection (exact SHA-256, perceptual pHash/dHash, a vision model's verdict, embedding similarity) is independent of best-image ranking. Keep them in separate modules.
- AI duplicate check: `deduplication/ai_judge.py` is the OpenAI-compatible `PairModel` (bump `JUDGE_VERSION` when the prompt or answer format changes); `deduplication/ai_check.py` picks candidate pairs from the perceptual hashes (looser distances), stores verdicts per model and judge version in `ai_duplicate_checks`, and rebuilds the `ai` groups. `duplicates find` replaces only exact and near groups. Import both modules directly, never from `deduplication/__init__`: migrations import that package, and must not load models. No network request holds the SQLite write lock; dry runs send nothing.
- Best-copy ranking: `quality/ai_assessor.py` is the OpenAI-compatible `ImageModel` that reports a picture's watermark, hidden parts (spoiler blur, mosaic, bars, stickers) and technical quality 1-10 (bump `ASSESSOR_VERSION` when the prompt or answer format changes); `quality/assessment.py` runs it over the pictures the CLI passes in (members of near and ai groups) and stores results per model and version in `image_assessments`; `quality/ranking.py` (`KeeperRanking`) orders copies by `deduplication.keeper.order`, skipping AI criteria until every candidate is assessed. `deduplication` never imports `quality`: the CLI passes `KeeperRanking.rank` into `removal` as `rank`. `quality/__init__` exports only the schema and ranking; import the assessor and the run directly. All three AI models share the client in `tagging/models/openai_vision.py`; the single-picture runs (assessment, tagging) send pictures through `tagging/models/batch.py` (`ask_in_waves`).
- AI tagging: `tagging/ai_tagger.py` is the OpenAI-compatible `ImageModel` that tags a picture in the namespaces of `tagging.namespaces` (bump `TAGGER_VERSION` when the prompt or answer format changes); `tagging/ai_tagging.py` runs it over the pictures the CLI passes in, stores tags at or above `tagging.min_confidence` as `image_tags` rows whose source is the model name (through `replace_model_tags`, so manual tags stay untouched), and records each tagged picture per model and version in `image_taggings`, also when no tag was kept. It uses the `deduplication.ai` connection; `tagging.model` may name another model. `tagging/__init__` exports only the schema and manual-tag service; import the tagger and the run directly.
- Web tagging (`imvera tag --method web`): `tagging/web_search.py` (`GoogleWebSearch`, an `ImageModel`) uploads a picture and returns `WebClues`; `tagging/web_tagger.py` lets the AI tagging model read them as text (bump `WEB_TAGGER_VERSION` when the prompt or answer format changes); `tagging/web_tagging.py` runs both. Searches cost money: commit every result to `web_searches` before using it, never search a picture that has one, never retry a request automatically, and count failed searches towards `tagging.web.monthly_limit`. Pictures with a manual `character` tag are skipped. Tags have the source `google-web-detection`. Pictures go to Google only through `--method web`, or when `tagging.order` lists `web` (not by default).
- Cosplay tagging (`imvera tag --method cosplay`): `tagging/cosplay_tagger.py` (`CosplayTagger`, an `ImageModel`) runs GwenRB/cosplay-characters with ONNX Runtime on the CPU and fills only `character`. The file in `tagging.cosplay.model` is made by `tools/export_cosplay_model.py` (needs PyTorch, so it runs outside imvera; normalisation, softmax, names and revision are in the file). Tags have the source `cosplay-characters`; the version combines `_COSPLAY_VERSION` (bump when the picture is prepared differently) and the weights' revision. It shares `run_tagging` with `ai`.
- Tagging command: `imvera tag [PATHS]` is the default subcommand (`run`) of the `tag` group (`_TagGroup` in `cli/tags.py`), next to `add`, `remove` and `list`; `--method` runs one method instead of the order. Don't add a command per method.
- Tagging order: `tagging.order` (`cosplay`, `web`, `ai`; default `[ai]`) ranks the automatic methods, and `tag` and `watch` run them in that order. In each namespace only the first listed method with a tag counts. That is decided when tags are read (`tagging.service.outranked_tags`), never by deleting tags, so anything that reads tags for users (search, export) must apply it. A later method skips pictures whose namespaces are all filled (`filled_namespaces`). Methods not listed and manual tags are not ranked. A new method gets its own `TaggingMethod` value and stays off by default if it uploads pictures.
- Background automation: `imvera watch` (`cli/watch.py`) runs scan, then the steps switched on in the `watch` config (`tag`, `duplicates find`/`ai-check`/`rank`/`remove`), at start, after file changes (debounced) and every `watch.interval`. `workers` only decides when (`WatchLoop`, `ChangeWatcher` over watchdog) and imports no feature package; the CLI passes the run in and reuses each command's `run_*` helper, so commands and watch share one code path. A failed scan skips the rest of the run; a change-triggered run stops after a scan that found nothing; `remove` is skipped when `find` failed, and near/ai groups are left out of it (only exact and approved removals) until `rank` has assessed every copy.
- Removing duplicates is split in two: `deduplication/removal.py` decides (which copies go, which keeper stays, approvals in `duplicate_approvals`), `trash` moves the files; `cli/duplicates.py` wires them. Approvals are per file and survive `duplicates find` rebuilding the groups; they lapse when the file's or keeper's content changes.
- Files imvera removed keep their `files` row with status `trashed`, then `deleted` after a purge. Scans skip the trash directory and only mark such a path present again if a file reappears there.
- Perceptual hashes are only comparable when computed the same way. `images.perceptual_params` records how (`hashing.perceptual_params`); bump `PERCEPTUAL_VERSION` in `hashing/perceptual.py` whenever a change alters the hashes. Scans re-hash images whose params differ, and near-duplicate detection skips them until then.
- SQLite is the authoritative catalog. XMP sidecars (`photo.jpg.xmp`) are portable copies. Write into the image files themselves only when `metadata.embedded_write: true`.
- Tags are `namespace:name` (e.g. `character:Raiden Shogun`). Each image-tag row records confidence and source (model + version, or manual).
- Embeddings live in their own table (`image_embeddings`), not with ordinary metadata. Text search starts with SQLite FTS5.

## Safety rules (mandatory; the tool acts on users' original photos)
- Removing a file only ever moves it to the trash (`trash.directory`, default `trash/` next to the catalog), from which `imvera restore` brings it back. Only `imvera trash purge` deletes files for good, and only after `trash.retention` has passed and while another copy of the picture (the keeper's content) is present in the catalog.
- Every file move, rename, restore or purge writes an `audit_log` row and verifies the SHA-256 before and after (before, for a purge). A file that changed since it was cataloged is left alone.
- Never overwrite originals; preserve timestamps.
- Automated tagging never modifies or removes manual tags.
- Every mutating command supports `--dry-run`. Operations are idempotent and incremental (skip unchanged files). Commands must run non-interactively (cron/systemd).
- Duplicates are removed without approval only for the match methods listed in `deduplication.auto_remove` (`exact`, `near`, `mirrored`, `ai`; default `[exact]`); everything else needs `imvera duplicates approve`. New detection methods get their own `auto_remove` value and stay off by default.
- Every removal names a keeper that must still exist as cataloged; a plan never removes a file another removal keeps, nor other paths (hardlinks) to the keeper. Exact groups keep the oldest copy; near and ai groups the best copy by `deduplication.keeper.order` (default: no watermark, no spoiler, AI quality, most pixels, largest file), which is the largest picture until `duplicates rank` has assessed every copy. Different poses are always kept: near-duplicate thresholds must not group them.

## Repo hygiene
- Never commit model weights (the top-level `/models/` is gitignored) or sample/real photos. Tests generate images in `tmp_path` with Pillow.
- Default branch `main`; commit messages follow Conventional Commits (`feat:`, `fix:`, `chore:` ...).

## Scope
The current target is 0.1 (Image Catalog): CLI, config, SQLite catalog, recursive scanner, SHA-256 and perceptual hashes, dimensions/EXIF, duplicate grouping, duplicate removal into the trash (approval, restore, purge after retention), an AI duplicate check through an OpenAI-compatible API, basic tag tables, incremental indexing, dry-run reports.
Also in scope: choosing which duplicate to keep by `deduplication.keeper.order`, with a vision model's per-picture assessment (`duplicates rank`).
Also in scope: tagging pictures with a vision model (`tag`, method `ai`).
Also in scope: tagging cosplay characters with a local classifier (`tag`, method `cosplay`).
Also in scope: tagging pictures from a reverse image search (`tag`, method `web`).
Also in scope: running scan, tagging and deduplication automatically (`imvera watch`).
Postponed; don't build unless asked: AI descriptions, semantic/vector search.
