# heatmap_tiler_durden

Raster map tiles of a whole corpus of paragliding flights, in the way of the
[skyways of kk7](https://thermal.kk7.ch/) (every flight stacked), but with the colour free to show
something else than the traffic: heading, progression, altitude, climb, hour. They are plain files:
any web server gives them. A test page (Leaflet) compares the modes.

The flights are [Volight](https://github.com/jujumo/volight) files (`.vlt`).

## The layers

The northern Alps on the test page. Pixels with fewer than 3 flights are left empty here.

| | |
|---|---|
| **traffic**: number of different flights<br>![traffic](doc/traffic.jpg) | **heading**: mean direction of flight<br>![heading](doc/heading.jpg) |
| **progression**: share of the flight time elapsed<br>![progression](doc/progression.jpg) | **altitude**: mean altitude<br>![altitude](doc/altitude.jpg) |
| **climb**: mean vertical speed<br>![climb](doc/climb.jpg) | **hour**: mean local solar time<br>![hour](doc/hour.jpg) |

## Quick start

```sh
make tiles                 # data/, from the corpus
make tiles STATS=0         # colours only, from the statistics already there
make up                    # http://<host>:8091, on every network interface
make archive               # dist/tiles.tar.gz, to give away
```

`PORT` and `BIND` change where `make up` listens. The server has no authentication.

## Preparing the corpus

The input is a folder of [Volight](https://github.com/jujumo/volight) files, one `.vlt` per flight. It is
read recursively: the names and the sub-folders do not matter, and there is no list or index to write.

```
volight/
  2023/<id>.vlt
  2024/<id>.vlt
```

1. **Get the IGC files** in one folder, with any sub-folders. If they are packed, unpack them first.
2. **Remove the duplicates.** The tool does not look for them: a flight present twice counts twice, and
   passes `--min-flights` more easily.
3. **Convert them** with the `volight` tool (Rust, see its README to install it):

   ```sh
   volight convert igc/ -d volight/ --no-pilot
   ```

   It uses every core (about 4 ms per flight and per core), keeps the sub-folders, skips what is already
   converted, so it can be stopped and run again after adding flights, and lists the files it cannot read.
   A flight takes about 2 kB per hour. `--no-pilot` leaves the pilot's name out; the tiles never use it.
   Keep the default tolerances (25 m across the track): a pixel of zoom 13 is about 14 m wide in the Alps.
4. **Check the count**: `find volight -name '*.vlt' | wc -l` against the number of IGC files.
5. **Say where it is**, in a `.env` file beside `compose.yaml` (git-ignored, read by `docker compose`):

   ```sh
   VLT_DIR=/path/to/volight        # default: ../third_party/volight
   ```

The corpus is mounted read-only. No flight comes with this repository.

What the tool does with the flights: it draws the airborne part only, nothing across the gaps of the
recording nor the jumps faster than 45 m/s. A file it cannot read is
counted (`not readable` in the first line printed) and left out.

## Making the tiles

`make tiles` makes them for the whole world, zooms 0 to 13. Options of the two steps go in `STATS_ARGS`
(`--min-zoom`, `--max-zoom`) and `RENDER_ARGS` (`--modes`, `--min-flights`, `--attribution`), for example
`make tiles STATS=0 RENDER_ARGS="--modes heading"`.

## What comes out

```
data/
  stats/{z}/{x}/{y}.zst     what was measured; only `render` reads it
  stats/meta.json
  traffic/{z}/{x}/{y}.png   one folder per mode: traffic, heading, progression, altitude, climb, hour
  ...
  tiles.json                what a map needs to show them
dist/
  tiles/                    the tiles to give away (`make archive`), with a README, without `stats/`
  tiles.tar.gz
```

- **Tiles**: PNG, 256 × 256 px, transparent, Web Mercator, `{z}/{x}/{y}` with y from the north (XYZ, not
  TMS). A tile nobody flew over is not written: the server answers 404, which a map must accept.
- **`tiles.json`**, close to TileJSON:

  | Field | |
  |---|---|
  | `attribution` | credit given by `--attribution` |
  | `tiles`, `scheme` | address pattern, relative to the file; `{mode}` is the `id` of a mode |
  | `minzoom`, `maxzoom`, `bounds` | zooms made, and `[west, south, east, north]`: the whole map |
  | `flights` | flights drawn |
  | `min_flights` | pixels with fewer flights are empty |
  | `traffic_max` | for each zoom, number of flights at the end of the `traffic` scale |
  | `modes` | for each mode: `id`, `colours` of its legend from `min` to `max`, and `unit` |

- **`stats/`** is the slow part. Keep it to change the colours without reading the flights again
  (`STATS=0`); it can be deleted once the tiles are good. Each file is a zstd stream of 256 × 256 pixels
  of 12 bytes, stored byte by byte (first byte of every pixel, then the second...), little-endian: number
  of flights `u32`, mean direction east and south `i16` (32767 = 1), progression `u8` (255 = landing),
  altitude `u8` (20 m), vertical speed `i8` (0.05 m/s), local solar time `u8` (0.1 h). Altitudes stop at
  5100 m.
- **`data/` shows lone tracks**, `dist/` does not: give away the archive, not `data/`. `make up` serves `data/`.

A run replaces the previous tiles.

## Example

201,926 flights, on a machine with 16 threads and 32 GB of memory. Corpus prepared and `VLT_DIR` set as above:

```sh
# 1. measure and colour
make tiles
# 2. look at it: http://<host>:8091/
make up
# 3. optional: the version without lone tracks, to give away
make archive
```

| | Time | Result |
|---|---|---|
| `stats` | 3 min 33 s, of which 57 s to read the flights | 4.7 GB, up to 11 GB of memory |
| `render` | 2 min 41 s | 6.3 GB, 82,708 tiles in each of the 6 modes |

- Memory grows with the number of flights, disk with the area flown over: two tiles out of
  three are at zoom 13. `--max-zoom 12` in `STATS_ARGS` saves them.
- The end of the `traffic` scale is set for the whole map: at zoom 13 it is 283 flights here.
- Where the corpus has few flights, `make archive` leaves little: it needs 3 flights in the same pixel.

## How it works

- `stats` draws every flight as a line one pixel wide at every zoom (0 to 13), and keeps for each
  pixel the number of different flights and the mean over them of the direction, share of the flight
  time elapsed, altitude, vertical speed and local solar time. A flight counts once per pixel, however
  long it stays. Each zoom is drawn from the flights, not from
  the zoom below. Only the blocks of tiles where something flew are visited.
- `render` colours them. In `traffic` the colour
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
