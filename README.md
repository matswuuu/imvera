# Imvera

Imvera is a local-first CLI that catalogs large image collections: it finds and removes duplicates, keeps the best copy, and tags pictures.
The optional AI features send pictures to a vision model server you configure (Ollama, LM Studio, llama.cpp, vLLM or OpenAI).
The optional cosplay character tagger runs inside Imvera itself.
The optional web search uploads pictures to Google.

1. **Scan**: index every image into a SQLite catalog with its metadata/EXIF, SHA-256 and
   perceptual hashes. Scans are incremental, and tags follow a picture's content when it
   is moved or copied.
2. **Find duplicates**: exact (same SHA-256), near (similar hashes) and, optionally,
   confirmed by a vision model ([details](#duplicate-detection-and-ranking)).
3. **Remove**: keep the oldest or best copy and move the rest to a trash folder, with
   SHA-256 checks and an audit log. Files can be restored until the retention period
   ends.
4. **Tag**: with a vision model, a local cosplay classifier or a reverse image search ([details](#tagging)).
5. **Automate**: `imvera watch` runs all of this on file changes and on a schedule.

## Quick start


| Path                      | Purpose                                                                                   |
|---------------------------|-------------------------------------------------------------------------------------------|
| `/data`                   | The SQLite catalog (`/data/catalog.db`) and the trash (`/data/trash`). Keep it on a volume. |
| `/photos/<name>`          | Photo folders, one mount each. `imvera scan` with no arguments scans all of `/photos`.     |
| `/etc/imvera/config.yaml` | The config file (`$IMVERA_CONFIG`). Mount your own over it to change settings.            |

```yaml
# compose.yaml
x-imvera: &imvera
  build: .
  image: imvera
  extra_hosts: ["host.docker.internal:host-gateway"]   # reach an AI server on the host (Linux)
  environment:
    OPENAI_API_KEY: ${OPENAI_API_KEY:-}                # only needed for cloud APIs
    GOOGLE_VISION_API_KEY: ${GOOGLE_VISION_API_KEY:-}  # only needed for the `web` tagging method
  volumes:
    - imvera-data:/data                                # catalog and trash
    # Photo folders, one mount each. Scanning only reads them; folders that
    # `duplicates remove` / `restore` should change must be writable (no `:ro`).
    - /mnt/photos/cosplay:/photos/cosplay
    - /mnt/photos/events:/photos/events:ro
    - nas-archive:/photos/archive:ro
    - ./imvera.yaml:/etc/imvera/config.yaml:ro         # your settings (see Configuration)

services:
  # One-off commands: `docker compose run --rm imvera <command>`.
  imvera:
    <<: *imvera
    command: scan

  # Long-running: scans, tags and deduplicates after changes and every watch.interval.
  imvera-watch:
    <<: *imvera
    command: watch
    restart: unless-stopped
    stop_grace_period: 2m                              # SIGTERM lets the current step finish

volumes:
  imvera-data:
  nas-archive:                                         # a NAS share mounted over NFS
    driver: local
    driver_opts:
      type: nfs
      o: addr=192.168.1.10,ro,nfsvers=4
      device: ":/volume1/photos"
```

```sh
docker compose build
docker compose run --rm imvera scan                          # index every folder under /photos
docker compose run --rm imvera scan /photos/events --dry-run # report what would change
docker compose run --rm imvera stats
docker compose run --rm imvera duplicates find
docker compose run --rm imvera duplicates list
docker compose run --rm imvera duplicates remove --dry-run
docker compose run --rm imvera tag --dry-run                 # needs a vision model
docker compose run --rm imvera config show                   # the effective configuration
docker compose run --rm imvera --help

docker compose up -d imvera-watch                            # or keep everything current
docker compose logs -f imvera-watch
docker compose run --rm imvera watch --once --dry-run        # what one watch run would do
```

## Duplicate detection and ranking

Finding duplicates and choosing which copy to keep are separate steps. Each group records
how it was found, and that method decides whether removal needs your approval.

### Detection methods

| Method     | Command                  | How it works                                                                                                  |
|------------|--------------------------|---------------------------------------------------------------------------------------------------------------|
| `exact`    | `duplicates find`        | Files with the same SHA-256, i.e. identical bytes. Hardlinks to one file are aliases, not copies.           |
| `near`     | `duplicates find`        | 64-bit pHash **and** dHash both within `phash_max_distance` / `dhash_max_distance` (Hamming distance).        |
| `mirrored` | `duplicates find`        | Near-duplicates that only match against the other picture's *mirrored* hashes (flipped selfies, reposts).    |
| `ai`       | `duplicates ai-check`    | A vision model judged a pair of similar pictures to be the *same photo*.                                     |

**Perceptual hashes.** pHash (DCT of a downscaled greyscale picture) survives
re-compression, resizing and colour shifts. dHash (gradients between neighbouring pixels)
catches structural changes. Requiring both to be close keeps false matches low. Hashes
are taken with the EXIF orientation applied, and optionally after trimming plain borders
(`hashing.perceptual.trim_borders`), so a letterboxed or padded copy still matches.
Matching pairs are merged with union-find: A~B and B~C put A, B and C in one group.
Identical hashes are collapsed first. For large collections the comparison uses a
pigeonhole block index: split the hash into `t + 1` blocks, and two hashes at most `t`
bits apart must share one block exactly, so only those candidates are compared. The
thresholds are strict enough that different poses from a burst are not grouped.

**AI check.** Hashes cannot tell an edited copy from a burst shot with a slightly
different pose. `duplicates ai-check` takes pairs within *looser* distances
(`candidate_phash_max_distance` / `candidate_dhash_max_distance`), most similar first,
and asks the vision model whether the two are the same photo (resized, re-compressed,
cropped, mirrored, filtered, watermarked) or only similar shots (another pose, expression
or moment). "Same photo" verdicts with at least `min_confidence` form `ai` groups.
Verdicts are stored per model and prompt version, so later runs only ask about new pairs,
and changing `min_confidence` regroups without asking again. Pairs already connected
through other verdicts are skipped. `duplicates find` rebuilds only the exact and near
groups; `ai-check` rebuilds the `ai` groups.

### Choosing the copy to keep

- **Exact groups** keep the oldest copy (earliest modification time, then the shortest
  path). The bytes are identical, so only the location differs.
- **Near and ai groups** keep the best copy by `deduplication.keeper.order`. Each criterion
  keeps only the best candidates by its measure, and the next one decides among those:

| Criterion      | Prefers                                                                      | Source           |
|----------------|------------------------------------------------------------------------------|------------------|
| `no_watermark` | copies without a watermark, logo, signature or username overlaid             | `duplicates rank` |
| `no_spoiler`   | copies with nothing hidden: spoiler blur, mosaic, black bars, stickers/emoji | `duplicates rank` |
| `quality`      | the best technical quality (sharpness, noise, compression), rated 1-10. Scores within `quality_tolerance` of the best count as equal | `duplicates rank` |
| `resolution`   | the most pixels                                                              | catalog          |
| `file_size`    | the largest file (the least compressed)                                      | catalog          |

Remaining ties go to the most pixels, then the largest file, then the oldest copy.
`duplicates rank` sends each picture in near and ai groups to the vision model and
stores its assessment per model and version. Until *every* copy in a group is assessed,
the AI criteria are skipped for that group, so without `rank` the largest picture stays.

### Removing

```sh
docker compose run --rm imvera duplicates rank                 # assess copies (optional, AI)
docker compose run --rm imvera duplicates list                 # `keep` marks the chosen copy
docker compose run --rm imvera duplicates approve 12           # accept the suggested keeper
docker compose run --rm imvera duplicates approve 14 --keep /photos/cosplay/best.jpg
docker compose run --rm imvera duplicates unapprove 14
docker compose run --rm imvera duplicates remove --dry-run
docker compose run --rm imvera duplicates remove
docker compose run --rm imvera trash list
docker compose run --rm imvera restore /photos/events/copy.jpg # or --id 7, or --all
docker compose run --rm imvera trash purge                     # delete what is past retention
```

Groups whose method is listed in `deduplication.auto_remove` (default `[exact]`) are
removed without approval. All other groups wait for `duplicates approve`. Approvals are
per file, survive `duplicates find`, and lapse when the file's or keeper's content
changes. A removal never touches the keeper or other paths to it, and skips files that
changed since they were cataloged.

## Tagging

Tags have the form `namespace:name`, e.g. `character:Raiden Shogun`,
`series:Genshin Impact`, `general:katana`. They attach to the picture's content, not the
path, so copies share them. If a file's bytes change, its manual tags are copied to the new
content. Each tag records its source (`manual`, or the model and prompt version) and a
confidence (1.0 for manual tags).

```sh
docker compose run --rm imvera tag add -t "character:Raiden Shogun" /photos/cosplay/shot.jpg
docker compose run --rm imvera tag remove -t "character:Raiden Shogun" /photos/cosplay/shot.jpg
docker compose run --rm imvera tag list /photos/cosplay/shot.jpg
docker compose run --rm imvera tag --dry-run           # how many pictures it would send
docker compose run --rm imvera tag                     # every method in tagging.order
docker compose run --rm imvera tag /photos/events      # only these files or folders
docker compose run --rm imvera tag --method ai         # only the vision model (or: cosplay, web)
docker compose run --rm imvera tag --method ai --retag # ask again, replacing this model's tags
docker compose run --rm imvera tag run --help          # all options
```

**Order of methods.** `tagging.order` lists the automatic methods, the most trusted first:
`ai` (vision model), `cosplay` (local character classifier) and `web` (reverse image search). `tag` and `watch` run them in that
order. Each namespace is filled by the first method that finds something for it. With
`order: [web, ai]`, a character found on the web replaces the model's guess, while the model
still adds `general` tags and the characters the web didn't know.

- The default is `[ai]`. Listing `web` makes `tag` and `watch` upload pictures to Google.
- A later method skips pictures whose namespaces are all filled, so `[ai, web]` only pays for
  searches where the model found no character or no series.
- Overruled tags stay in the catalog. `tag list` hides them, `tag list --all` shows them, and
  changing the order applies at once.
- `tag --method ai` (or `cosplay`, `web`) runs one method on its own, whatever the order.
  Tags from a method that isn't listed are always shown.

**AI tagging (`ai`).** This method sends each picture to the vision model configured in
`deduplication.ai`. `tagging.model` can name a different model on that server. The model
is told which namespaces exist and what belongs in each. Those descriptions are part of the
prompt, so you can add namespaces (e.g. `event`) or drop defaults in the config. Tags below
`tagging.min_confidence` are dropped, and at most `max_tags` are kept per picture, most
confident first.

- Model tags are stored next to manual tags and never change or remove them. `tag remove`
  only removes manual tags.
- Each picture is tagged once per model and prompt version, also when nothing was found.
  After changing `namespaces` or `min_confidence`, `--retag` asks again. A different model
  tags again, and its tags are kept separately.
- An edited file (new content) is tagged again on the next run.

**Cosplay tagging (`cosplay`).** A small classifier,
[GwenRB/cosplay-characters](https://huggingface.co/GwenRB/cosplay-characters) (Apache-2.0),
names the character a cosplayer is dressed as. It runs on the CPU inside Imvera, so no picture
leaves the machine and no server is needed. It is published as PyTorch weights; convert it
once to ONNX, outside the container:

```sh
rev=3a5257b45e77b82268cd33e3cca86898d577c348   # the version to use
mkdir -p weights models
for f in config.json model.safetensors; do
  curl -Lo weights/$f https://huggingface.co/GwenRB/cosplay-characters/resolve/$rev/$f
done
uv run --no-project --with torch --with timm --with onnx --with onnxscript \
  python tools/export_cosplay_model.py weights models/cosplay-characters.onnx --revision $rev
```

Mount it (`./models:/models:ro` under `volumes:`) and name it in your config:

```yaml
tagging:
  order: [cosplay, ai]
  cosplay:
    model: /models/cosplay-characters.onnx
```

- It knows [about 600 characters](https://huggingface.co/GwenRB/cosplay-characters/blob/main/LABELS.md)
  and names one of them for every picture, even when none fits. Answers below
  `tagging.cosplay.min_confidence` are not stored, but a confident wrong answer is possible.
- It only fills `character`. List `ai` after it for the other namespaces and for characters
  it doesn't know.
- Its tags have the source `cosplay-characters`. Each picture is tagged once per version of
  the model; `--retag` applies a changed `min_confidence`.

**Web tagging (`web`).** Local vision models often don't know anime and game characters. This
method looks pictures up with a reverse image search (Google Cloud Vision Web Detection) instead.
The model that `ai` uses then turns the page titles and labels found into `character` and
`series` tags. It only reads text for this, so a text-only model works too.

> **Privacy:** this method uploads your pictures to Google (scaled down, without EXIF, location
> or file name). Nothing is uploaded unless you run it or list `web` in `tagging.order`.

1. In the Google Cloud console, create a project, set up billing and enable the *Cloud
   Vision API*.
2. Create an API key, restrict it to that API, and put it in `GOOGLE_VISION_API_KEY` (e.g. in
   the `.env` file next to `compose.yaml`).
3. Configure a model as for `ai` (above), then try a few pictures:

```sh
docker compose run --rm imvera tag --method web --dry-run   # how many pictures it would upload
docker compose run --rm imvera tag --method web --limit 20
docker compose run --rm imvera tag --method web --retag     # read the stored results again, e.g. with another model
```

- It works best for pictures that are already online, or that resemble some that are.
  Private photos often find nothing and then get no tags.
- Google's first 1000 searches a month were free in January 2027, then about $3.50 per 1000
  ([pricing](https://cloud.google.com/vision/pricing)). `tagging.web.monthly_limit` (default
  1000) caps the searches this catalog sends per calendar month (UTC).
- Each picture is searched once. The result is kept in the catalog, so `--retag` never pays
  again. A failed search is retried on the next run, and counts towards the limit.
- Pictures with a manual `character` tag are skipped. Character tags from a vision model don't
  count, because they may be wrong.
- Web tags have the source `google-web-detection` and are kept next to manual and model tags.

## Configuration

```yaml
catalog:
  database: /data/catalog.db   # SQLite catalog, the authoritative record (default ~/.local/share/imvera/catalog.db)
  workers: 0                   # threads for hashing/analysis; 0 = one per CPU core
  batch_size: 256              # files per batch (1-10000); each batch commits on its own, so an interrupted scan keeps its progress

scanner:
  roots: [/photos]             # folders `imvera scan` / `watch` use when given no paths
  extensions: [.jpg, .jpeg, .png, .webp, .tif, .tiff, .bmp, .gif]   # case-insensitive
  exclude: ["@eaDir", ".thumbnails", "$RECYCLE.BIN", "System Volume Information"]
                               # fnmatch patterns against a name or the path relative to the root, e.g. "drafts/*"
  include_hidden: false        # also scan names starting with a dot
  follow_symlinks: false       # descend into symlinked folders and index symlinked files

hashing:
  chunk_size: 1048576          # SHA-256 read size in bytes (>= 4096)
  perceptual:                  # changing anything here re-hashes every image on the next scan
    trim_borders: false        # trim plain-coloured frames/letterboxing before hashing (can also trim plain backdrops)
    border_tolerance: 14       # a row/column is border if brightest and darkest pixels differ by at most this (0-255)
    max_border_fraction: 0.35  # never trim more than this fraction from one side (max 0.45)

metadata:
  read_exif: true              # read EXIF with ExifTool; a missing binary is then an error
  exiftool: exiftool           # ExifTool executable name or path

deduplication:
  near:
    enabled: true              # group near-duplicates in `duplicates find`
    phash_max_distance: 6      # max Hamming distance of the 64-bit pHashes (0-64)
    dhash_max_distance: 8      # max Hamming distance of the 64-bit dHashes (0-64)
    match_mirrored: true       # also match pictures flipped left to right

  ai:                          # vision-model server, used by ai-check, rank and tag
    base_url: http://host.docker.internal:11434/v1
                               # any OpenAI-compatible server that accepts images:
                               # Ollama :11434/v1, LM Studio :1234/v1, llama.cpp :8080/v1,
                               # vLLM :8000/v1, OpenAI https://api.openai.com/v1 (cloud)
    model: ""                  # model name on that server, must accept images; required for the AI commands
    api_key_env: OPENAI_API_KEY  # env variable holding the API key (the key never goes in the config)
    response_format: json_schema # json_schema, json_object or none; try the others if every answer fails
    temperature: null          # sampling temperature 0-2; null = the server's default
    image_detail: auto         # OpenAI image detail: auto, low, high (local servers usually ignore it)
    max_image_size: 1024       # pictures are scaled so the longest side is at most this (64-4096 px)
    jpeg_quality: 85           # JPEG quality of the pictures sent (30-95)
    timeout: 120               # seconds per request
    max_retries: 2             # retries on rate limits / server errors (0-10)
    concurrency: 2             # requests in flight at once (1-64)
    candidate_phash_max_distance: 10  # pairs within both candidate distances are asked about;
    candidate_dhash_max_distance: 14  # keep them at or above the near distances
    min_confidence: 0.8        # "same photo" verdicts below this (0-1) don't group the pair
    max_pairs: 200             # new pairs asked per ai-check run, most similar first; 0 = no limit (--limit overrides)

  keeper:                      # which copy of a near or ai group stays
    order: [no_watermark, no_spoiler, quality, resolution, file_size]   # most important first
    quality_tolerance: 1       # quality scores this close to the best count as equal (0-9)
    max_images: 500            # new pictures assessed per `duplicates rank` run; 0 = no limit

  auto_remove: [exact]         # methods removed without approval: exact, near, mirrored (needs near), ai;
                               # [] = everything needs `duplicates approve`

tagging:
  order: [ai]                  # methods for `tag` and `watch`, most trusted first: ai, cosplay, web
                               # (web uploads pictures to Google), e.g. [cosplay, ai]
  model: ""                    # "" = deduplication.ai.model
  namespaces:                  # namespace -> what belongs in it (the model reads this); merged with the defaults
    character: The fictional character a person is dressed as, by official English name.
    series: The game, anime, manga, film or show that character comes from.
    general: What is visible, as short lowercase words (props, wig, outdoor, full body).
    # event: The convention the photo was taken at, if a sign or badge shows it.   # add your own
    # general: null                                                                  # or drop a default
  min_confidence: 0.5          # tags below this confidence (0-1) are not stored
  max_tags: 25                 # at most this many tags per picture (1-200), most confident first
  max_images: 500              # new pictures tagged by `ai` per run; 0 = no limit (--limit overrides)
  cosplay:                     # the `cosplay` method: local character classifier
    model: null                # its .onnx file, made by tools/export_cosplay_model.py
    min_confidence: 0.5        # answers below this (0-1) are not stored
  web:                         # the `web` method: reverse image search; UPLOADS PICTURES TO GOOGLE
    api_key_env: GOOGLE_VISION_API_KEY  # env variable holding the Google Cloud API key
    namespaces: [character, series]     # which of the namespaces above it may fill
    monthly_limit: 1000        # searches per calendar month (UTC), failed ones included; 0 = no limit
    max_images: 100            # new searches per run; 0 = no limit (--limit overrides)
    max_image_size: 1024       # pictures are scaled so the longest side is at most this (64-4096 px)
    timeout: 60                # seconds per search

trash:
  directory: null              # where removed files go; null = `trash` next to the catalog (/data/trash)
  retention: 30d               # how long removed files stay restorable before `trash purge` may delete them

watch:                         # `imvera watch`: scan, then the steps switched on below
  on_change: true              # run after files under the roots change (inotify)
  debounce: 30s                # wait until nothing changed for this long, so a folder copy causes one run
  interval: 6h                 # also run this often; 0 = only after changes
  tagging: true                # run `tag` (the methods in tagging.order)
  deduplication:
    find: true                 # run `duplicates find`
    ai_check: true             # run `duplicates ai-check`
    rank: true                 # run `duplicates rank`
    remove: true               # run `duplicates remove` (same rules as the command; near/ai groups
                               # wait until every copy is ranked)

logging:
  level: INFO                  # DEBUG, INFO, WARNING or ERROR; -v / -q override it
```
