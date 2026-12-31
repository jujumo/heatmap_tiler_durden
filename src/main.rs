//! Raster map tiles of a corpus of Volight flights (README.md).
//!
//! `stats` measures what the flights do in every pixel, `render` colours it.

mod colour;
mod path;
mod stats;

use std::collections::BTreeMap;
use std::fs;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use colour::Mode;
use path::{mercator, SUB, TILE, Z_REF};
use stats::{stats_path, Block, Path2d, TileStats};

/// A block is shared between threads when it holds more than one flight in `PARTS` (each share takes 130 MB).
const PARTS: usize = 12;

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Measure the flights in every pixel of every tile of a region: `<out>/<region>/stats/`.
    Stats(StatsArgs),
    /// Colour the tiles from the statistics: `<mode>/{z}/{x}/{y}.png` and `tiles.json`.
    Render(RenderArgs),
}

#[derive(Args)]
struct StatsArgs {
    /// Regions: a table per region with `bbox = [west, south, east, north]`.
    #[arg(long)]
    regions: PathBuf,
    #[arg(long, default_value = "alpes_nord")]
    region: String,
    /// Volight corpus (`.vlt` files, any depth).
    #[arg(long)]
    vlt: PathBuf,
    /// Directory of the tiles of every region.
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value_t = 5)]
    min_zoom: u32,
    /// At most 13 (about 14 m per pixel in the Alps).
    #[arg(long, default_value_t = 13)]
    max_zoom: u32,
}

#[derive(Args)]
struct RenderArgs {
    #[arg(long, default_value = "alpes_nord")]
    region: String,
    /// Directory of the tiles of every region.
    #[arg(long)]
    out: PathBuf,
    /// Write the tiles there instead of `<out>/<region>/`.
    #[arg(long)]
    to: Option<PathBuf>,
    #[arg(long, value_enum, value_delimiter = ',', default_values_t = Mode::value_variants().to_vec())]
    modes: Vec<Mode>,
    /// Pixels crossed by fewer flights stay empty: 3 hides a lone track (flights are counted, not pilots).
    #[arg(long, default_value_t = 1)]
    min_flights: u32,
    /// Credit written in `tiles.json`.
    #[arg(long, default_value = "")]
    attribution: String,
}

#[derive(Deserialize)]
struct RegionDef {
    title: Option<String>,
    bbox: [f64; 4],
}

/// `stats/meta.json`.
#[derive(Serialize, Deserialize)]
struct StatsMeta {
    title: String,
    bbox: [f64; 4],
    min_zoom: u32,
    max_zoom: u32,
    flights: usize,
}

/// `tiles.json`: where the tiles are, and what a legend needs.
#[derive(Serialize)]
struct TilesMeta {
    name: String,
    /// `{mode}` is the `id` of one of `modes`.
    tiles: [&'static str; 1],
    scheme: &'static str,
    minzoom: u32,
    maxzoom: u32,
    bounds: [f64; 4],
    attribution: String,
    flights: usize,
    min_flights: u32,
    /// Flights per pixel at the end of the traffic scale, for each zoom.
    traffic_max: BTreeMap<u32, u32>,
    modes: Vec<ModeMeta>,
}

#[derive(Serialize)]
struct ModeMeta {
    id: Mode,
    colours: Vec<String>,
    min: f64,
    max: f64,
    unit: &'static str,
}

/// Stack of a worker thread. The default 2 MB overflow on the 50,000 tiles of a zoom of the whole world:
/// a worker that waits takes other tiles on top of its stack.
const STACK: usize = 64 << 20;

fn main() -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .stack_size(STACK)
        .build_global()?;
    match Cli::parse().command {
        Command::Stats(a) => measure(&a),
        Command::Render(a) => render(&a),
    }
}

fn vlt_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| dir.display().to_string())? {
        let path = entry?.path();
        if path.is_dir() {
            vlt_files(&path, out)?;
        } else if path.extension().is_some_and(|e| e == "vlt") {
            out.push(path);
        }
    }
    Ok(())
}

/// Replaces `dir` by an empty directory. Refuses one this tool did not write.
fn fresh_dir(dir: &Path, marker: &str) -> Result<()> {
    if dir.exists() {
        let ours = dir.join(marker).exists() || fs::read_dir(dir)?.next().is_none();
        ensure!(ours, "{} exists and holds something else", dir.display());
    }
    fs::create_dir_all(dir)?;
    // written first and never removed, so that an interrupted run can be started again
    fs::write(dir.join(marker), "{}")?;
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            fs::remove_dir_all(&path)?;
        } else if path.file_name() != Some(marker.as_ref()) {
            fs::remove_file(&path)?;
        }
    }
    Ok(())
}

fn measure(args: &StatsArgs) -> Result<()> {
    ensure!(
        args.min_zoom <= args.max_zoom && args.max_zoom <= Z_REF,
        "zooms: 0 <= min <= max <= {Z_REF}"
    );
    let text = fs::read_to_string(&args.regions)?;
    let mut regions: BTreeMap<String, RegionDef> = toml::from_str(&text)?;
    let region = regions
        .remove(&args.region)
        .with_context(|| format!("no region {}", args.region))?;
    let scale = (TILE << Z_REF) as f64 * SUB;
    let corner = |lon, lat| {
        let (x, y) = mercator(lon, lat);
        ((x * scale) as i32, (y * scale) as i32)
    };
    let [west, south, east, north] = region.bbox;
    let ((x0, y0), (x1, y1)) = (corner(west, north), corner(east, south));

    let start = Instant::now();
    let mut files = Vec::new();
    vlt_files(&args.vlt, &mut files)?;
    files.sort();
    let inside = [x0, y0, x1, y1];
    let decoded: Vec<Option<Path2d>> = files
        .par_iter()
        .map(|f| {
            let flight = volight_core::decode_flight(&fs::read(f).ok()?).ok()?;
            Some(Path2d::new(path::flight_points(&flight)).simplified())
        })
        .filter(|p| p.as_ref().is_none_or(|p| p.crosses(&inside)))
        .collect();
    let failed = decoded.iter().filter(|p| p.is_none()).count();
    let paths: Vec<Path2d> = decoded.into_iter().flatten().collect();
    let flights = paths.len();
    println!(
        "{} files, {failed} not readable, {flights} flights in the region, {} points ({:.1} s)",
        files.len(),
        paths.iter().map(|p| p.points.len()).sum::<usize>(),
        start.elapsed().as_secs_f64()
    );

    let dir = args.out.join(&args.region).join("stats");
    // before anything is replaced: a wrong folder must not wipe good statistics
    ensure!(
        flights > 0,
        "{}: no flight crosses {}",
        args.vlt.display(),
        args.region
    );
    fresh_dir(&dir, "meta.json")?;
    for z in (args.min_zoom..=args.max_zoom).rev() {
        let shift = |v: i32| (v as u32 / SUB as u32 / TILE as u32) >> (Z_REF - z);
        let (tx, ty) = (shift(x0)..=shift(x1), shift(y0)..=shift(y1));
        // whole pixels, as `clip` does: those on the edge of the region are kept
        let unit = (SUB as i32) << (Z_REF - z);
        let (low, high) = (|v: i32| v / unit * unit, |v: i32| (v / unit + 1) * unit - 1);
        let edge = [low(x0), low(y0), high(x1), high(y1)];
        let blocks = flights_by_block(&paths, z, &edge);
        // most flights may be in a few blocks: share those between the threads
        let share = paths.len().div_ceil(PARTS);
        let written: usize = blocks
            .par_iter()
            .map(|((bx, by), inside_block)| -> Result<usize> {
                let block = inside_block
                    .par_chunks(share)
                    .map(|part| {
                        let mut block = Block::new(z, *bx, *by);
                        part.iter().for_each(|&i| block.draw(&paths[i as usize]));
                        block
                    })
                    .reduce_with(Block::merge);
                let Some(mut block) = block else { return Ok(0) };
                block.clip(&inside);
                let mut n = 0;
                for (x, y, tile) in block.tiles() {
                    if tx.contains(&x) && ty.contains(&y) {
                        tile.write(&stats_path(&dir, z, x, y))?;
                        n += 1;
                    }
                }
                Ok(n)
            })
            .sum::<Result<usize>>()?;
        println!(
            "zoom {z}: {written} tiles ({:.1} s)",
            start.elapsed().as_secs_f64()
        );
    }
    let meta = StatsMeta {
        title: region.title.unwrap_or_else(|| args.region.clone()),
        bbox: region.bbox,
        min_zoom: args.min_zoom,
        max_zoom: args.max_zoom,
        flights,
    };
    fs::write(dir.join("meta.json"), serde_json::to_vec_pretty(&meta)?)?;
    Ok(())
}

/// The blocks of zoom `z` where something flew inside `[x0, y0, x1, y1]`, each with the numbers of its
/// flights, in order. A region as large as the world has a million blocks at zoom 13, nearly all empty.
fn flights_by_block(paths: &[Path2d], z: u32, inside: &[i32; 4]) -> Vec<((u32, u32), Vec<u32>)> {
    let mut pairs: Vec<((u32, u32), u32)> = paths
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, p)| p.blocks(z, inside).into_iter().map(move |b| (b, i as u32)))
        .collect();
    pairs.par_sort_unstable();
    pairs
        .chunk_by(|a, b| a.0 == b.0)
        .map(|same| (same[0].0, same.iter().map(|p| p.1).collect()))
        .collect()
}

/// The tiles `(x, y)` of zoom `z` that have statistics.
fn list_tiles(dir: &Path, z: u32) -> Result<Vec<(u32, u32)>> {
    let mut out = Vec::new();
    let zoom = dir.join(z.to_string());
    if !zoom.exists() {
        return Ok(out);
    }
    for col in fs::read_dir(zoom)? {
        let col = col?.path();
        let number = |p: &Path| p.file_stem().and_then(|s| s.to_str()?.parse::<u32>().ok());
        for tile in fs::read_dir(&col)? {
            if let (Some(x), Some(y)) = (number(&col), number(&tile?.path())) {
                out.push((x, y));
            }
        }
    }
    Ok(out)
}

/// Number of flights that one occupied pixel in a thousand exceeds.
fn traffic_max(dir: &Path, z: u32, tiles: &[(u32, u32)]) -> Result<u32> {
    let counts = tiles
        .par_iter()
        .map(|&(x, y)| -> Result<BTreeMap<u32, u64>> {
            let mut h = BTreeMap::new();
            for p in TileStats::read(&stats_path(dir, z, x, y))?.pixels {
                if p.n > 0 {
                    *h.entry(p.n).or_default() += 1;
                }
            }
            Ok(h)
        })
        .try_reduce(BTreeMap::new, |mut a, b| {
            for (n, k) in b {
                *a.entry(n).or_default() += k;
            }
            Ok(a)
        })?;
    let total: u64 = counts.values().sum();
    let mut above = 0;
    for (&n, &k) in counts.iter().rev() {
        above += k;
        if above * 1000 >= total {
            return Ok(n.max(2));
        }
    }
    Ok(2)
}

fn write_png(path: &Path, rgba: &[u8]) -> Result<()> {
    fs::create_dir_all(path.parent().unwrap())?;
    let file = BufWriter::new(fs::File::create(path)?);
    let mut png = png::Encoder::new(file, TILE as u32, TILE as u32);
    png.set_color(png::ColorType::Rgba);
    png.set_depth(png::BitDepth::Eight);
    png.set_compression(png::Compression::Default);
    png.set_filter(png::FilterType::NoFilter);
    png.write_header()?.write_image_data(rgba)?;
    Ok(())
}

fn render(args: &RenderArgs) -> Result<()> {
    let start = Instant::now();
    let home = args.out.join(&args.region);
    let dir = home.join("stats");
    let text = fs::read(dir.join("meta.json"))
        .with_context(|| format!("{}: run `stats` first", dir.display()))?;
    let meta: StatsMeta =
        serde_json::from_slice(&text).context("incomplete statistics: run `stats` again")?;
    let to = args.to.as_ref().unwrap_or(&home);
    for m in &args.modes {
        fresh_dir(&to.join(m.name()), "mode.json")?;
    }
    let mut tops = BTreeMap::new();
    for z in meta.min_zoom..=meta.max_zoom {
        let tiles = list_tiles(&dir, z)?;
        let top = traffic_max(&dir, z, &tiles)?;
        tops.insert(z, top);
        let bytes: u64 = tiles
            .par_iter()
            .map(|&(x, y)| -> Result<u64> {
                let tile = TileStats::read(&stats_path(&dir, z, x, y))?;
                let shown = |n: u32| n > 0 && n >= args.min_flights;
                if !tile.pixels.iter().any(|p| shown(p.n)) {
                    return Ok(0);
                }
                let mut bytes = 0;
                for m in &args.modes {
                    let rgba: Vec<u8> = tile
                        .pixels
                        .iter()
                        .flat_map(|p| {
                            if shown(p.n) {
                                m.rgba(p, top as f64)
                            } else {
                                [0; 4]
                            }
                        })
                        .collect();
                    let path = to.join(m.name()).join(format!("{z}/{x}/{y}.png"));
                    write_png(&path, &rgba)?;
                    bytes += fs::metadata(&path)?.len();
                }
                Ok(bytes)
            })
            .sum::<Result<u64>>()?;
        println!(
            "zoom {z}: {} tiles × {} modes, {:.1} MB, scale up to {top} flights ({:.1} s)",
            tiles.len(),
            args.modes.len(),
            bytes as f64 / 1e6,
            start.elapsed().as_secs_f64()
        );
    }
    // a run on some modes only leaves the others in place
    let modes = Mode::value_variants()
        .iter()
        .filter(|m| to.join(m.name()).join("mode.json").exists())
        .map(|&id| {
            let (colours, min, max, unit) = id.legend();
            ModeMeta {
                id,
                colours,
                min,
                max,
                unit,
            }
        })
        .collect();
    let out = TilesMeta {
        name: meta.title,
        tiles: ["{mode}/{z}/{x}/{y}.png"],
        scheme: "xyz",
        minzoom: meta.min_zoom,
        maxzoom: meta.max_zoom,
        bounds: meta.bbox,
        attribution: args.attribution.clone(),
        flights: meta.flights,
        min_flights: args.min_flights,
        traffic_max: tops,
        modes,
    };
    fs::write(to.join("tiles.json"), serde_json::to_vec_pretty(&out)?)?;
    Ok(())
}
