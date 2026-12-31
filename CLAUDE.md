# CLAUDE.md

heatmap_tiler_durden: raster map tiles of a corpus of Volight flights (README.md).

- `src/`: Rust, `heatmap-tiler`; modules `path` (flight in Web Mercator pixels), `stats` (statistics per
  pixel), `colour` (modes and palettes), `main` (commands `stats` and `render`). `volight-core` is a git
  dependency pinned to a revision.
- `web/`: test page, static, no build step (`index.html`, `tiles.js`, Leaflet in `vendor/`).
- `GIVEN_README.md`: the README put in the archive of `make archive`.
- `doc/`: screenshots of the README, one per layer, taken from the tiles of `make archive` (no lone track).
- `data/` (tiles by region) and `dist/` (archives): outputs, git-ignored. `regions.toml`: the regions.
- Docker only for running: `make tiles`, `make up` (port 8091), `make test` (cargo, local).

Conventions: documents, code and comments in English; commit messages in French; no reference to
Claude or Anthropic in commits. `tiles.json` is the contract between `render`, the page and those who
receive the tiles: change them, README.md and GIVEN_README.md together.

Input: a third-party Volight corpus (path in the git-ignored `.env`), never named in committed files.
Never fetch data from here. Never send tiles to anyone without the user's agreement.
