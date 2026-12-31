# heatmap_tiler_durden

Raster map tiles of a whole corpus of paragliding flights, in the way of the
[skyways of kk7](https://thermal.kk7.ch/) (every flight stacked), but with the colour free to show
something else than the traffic: heading, progression, altitude, climb, hour. They are plain files:
any web server gives them. A test page (Leaflet) compares the modes.

The flights are [Volight](https://github.com/jujumo/volight) files (`.vlt`).

## The layers

The northern Alps, 91,831 flights, on the test page. Pixels with fewer than 3 flights are left empty here.

| | |
|---|---|
| **traffic**: number of different flights<br>![traffic](doc/traffic.jpg) | **heading**: mean direction of flight<br>![heading](doc/heading.jpg) |
| **progression**: share of the flight time elapsed<br>![progression](doc/progression.jpg) | **altitude**: mean altitude<br>![altitude](doc/altitude.jpg) |
| **climb**: mean vertical speed<br>![climb](doc/climb.jpg) | **hour**: mean local solar time<br>![hour](doc/hour.jpg) |

## Quick start

```sh
make tiles                 # data/alpes_nord/, from the corpus
make tiles STATS=0         # colours only, from the statistics already there
make up                    # http://<host>:8091, on every network interface
make archive               # dist/tiles_alpes_nord.tar.gz, to give away
```

The flight corpus comes from a third party and is not distributed here: put its path in a local
`.env` file (git-ignored, read by `docker compose`), `VLT_DIR=/path/to/volight` (default:
`../third_party/volight`).

Other regions go in `regions.toml` (`make tiles REGION=<name>`). Options of the tool go in
`STATS_ARGS` and `RENDER_ARGS`, for example `make tiles STATS=0 RENDER_ARGS="--modes heading"`.
`PORT` and `BIND` change where `make up` listens. The server has no authentication.

## How it works

- `stats` draws every flight as a line one pixel wide at every zoom (5 to 13), and keeps for each
  pixel the number of different flights and the mean over them of the direction, share of the flight
  time elapsed, altitude, vertical speed and local solar time. A flight counts once per pixel, however
  long it stays. Pixels outside the region are empty. Each zoom is drawn from the flights, not from
  the zoom below. Files: `stats/{z}/{x}/{y}.zst`.
- `render` colours them: `<mode>/{z}/{x}/{y}.png`, 256 px, transparent, y from the north, and
  `tiles.json` (address of the tiles, zooms, bounds, colours of the legends). In `traffic` the colour
  is the number of flights, log scale, up to the number that one occupied pixel in a thousand exceeds
  at that zoom. In the other modes the opacity shows the traffic.
- `heading` turns grey where the flights disagree: a mean of opposite directions means nothing.
  Thermals have no direction. `progression` is a mean too: near a site it mixes the flights that start
  there with those that end there.
- `make archive` leaves empty the pixels with fewer than `MIN_FLIGHTS` flights (3), so that a lone
  track does not show. It counts flights, not pilots: three flights of one person pass.

## Development

```sh
make test                  # unit tests (needs the Rust toolchain)
cargo run --release -- --help
```

`web/` has no build step; Leaflet is vendored in `web/vendor/leaflet/`.
