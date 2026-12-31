//! What the flights do in every pixel of a block of tiles, and the files that keep it.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};

use crate::path::{Point, MOVE, SPIRAL, SUB, TILE, Z_REF};

/// Tiles along the side of a block, the unit of work.
pub const BLOCK: usize = 8;
/// Points of a flight sharing one bounding box.
const CHUNK: usize = 64;

/// A flight and the bounding boxes `[x0, y0, x1, y1]` of its chunks; each chunk starts at the last
/// point of the previous one.
pub struct Path2d {
    pub points: Vec<Point>,
    boxes: Vec<[i32; 4]>,
}

impl Path2d {
    pub fn new(points: Vec<Point>) -> Path2d {
        let boxes = (0..points.len())
            .step_by(CHUNK)
            .map(|i| {
                let part = &points[i.saturating_sub(1)..(i + CHUNK).min(points.len())];
                part.iter()
                    .fold([i32::MAX, i32::MAX, i32::MIN, i32::MIN], |b, p| {
                        [b[0].min(p.x), b[1].min(p.y), b[2].max(p.x), b[3].max(p.y)]
                    })
            })
            .collect();
        Path2d { points, boxes }
    }

    /// Forgets the points less than one pixel of zoom `Z_REF` away from the previous one kept. The
    /// ends of the thermals and of the holes stay. Not to be done again at the lower zooms: a
    /// thermal would shrink to its drift and no longer weigh in the means.
    pub fn simplified(&self) -> Path2d {
        Path2d::new(simplify(&self.points, SUB))
    }

    pub fn crosses(&self, area: &[i32; 4]) -> bool {
        self.boxes.iter().any(|b| overlap(b, area))
    }

    /// The blocks of zoom `z` that the drawn stretches may touch inside `[x0, y0, x1, y1]`, each once.
    /// Stretch by stretch: the box of a chunk with a jump in it can cover a continent.
    pub fn blocks(&self, z: u32, inside: &[i32; 4]) -> Vec<(u32, u32)> {
        let side = ((SIDE as i64) << (Z_REF - z)) * SUB as i64;
        let block = |v: i32| (v as i64 / side) as u32;
        let mut out = Vec::new();
        for pair in self.points.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let own = [a.x.min(b.x), a.y.min(b.y), a.x.max(b.x), a.y.max(b.y)];
            if b.flags & MOVE != 0 || !overlap(&own, inside) {
                continue;
            }
            let (x0, y0) = (own[0].max(inside[0]), own[1].max(inside[1]));
            let (x1, y1) = (own[2].min(inside[2]), own[3].min(inside[3]));
            for by in block(y0)..=block(y1) {
                for bx in block(x0)..=block(x1) {
                    if out.last() != Some(&(bx, by)) {
                        out.push((bx, by));
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Drops the points closer than `gap` to the previous one kept, and gives the stretch that replaces
/// several ones their mean properties, weighted by length.
fn simplify(points: &[Point], gap: f64) -> Vec<Point> {
    let mut out: Vec<Point> = Vec::new();
    let (mut len, mut sums) = (0.0, [0.0; 4]);
    for (i, p) in points.iter().enumerate() {
        if p.flags & MOVE != 0 || i == 0 {
            out.push(*p);
            (len, sums) = (0.0, [0.0; 4]);
            continue;
        }
        let before = &points[i - 1];
        let w = ((p.x - before.x) as f64).hypot((p.y - before.y) as f64) + 1e-3;
        len += w;
        let values = [
            p.progression as f64,
            p.alt as f64,
            p.vz as f64,
            p.hour as f64,
        ];
        (0..4).for_each(|k| sums[k] += w * values[k]);
        let last = out[out.len() - 1];
        let near = ((p.x - last.x) as f64).hypot((p.y - last.y) as f64) < gap;
        if near && points.get(i + 1).is_some_and(|n| n.flags == p.flags) {
            continue;
        }
        let m = sums.map(|v| (v / len).round());
        out.push(Point {
            progression: m[0] as u8,
            alt: m[1] as u8,
            vz: m[2] as i8,
            hour: m[3] as u8,
            ..*p
        });
        (len, sums) = (0.0, [0.0; 4]);
    }
    out.shrink_to_fit();
    out
}

fn overlap(a: &[i32; 4], b: &[i32; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

/// Sums over the flights of a pixel: every flight counts once, with its mean in the pixel.
#[derive(Clone, Copy, Default)]
struct Cell {
    n: u32,
    /// East and south components of the direction. Thermals bring nothing here.
    dir: [f32; 2],
    progression: f32,
    alt: f32,
    vz: f32,
    hour: f32,
}

/// What one flight does in one pixel, before its mean is taken.
#[derive(Clone, Copy)]
struct Visit {
    pixel: u32,
    steps: f32,
    dir: [f32; 2],
    glides: f32,
    progression: f32,
    alt: f32,
    vz: f32,
    hour: f32,
}

impl Visit {
    fn add(&mut self, o: &Visit) {
        self.steps += o.steps;
        self.dir[0] += o.dir[0];
        self.dir[1] += o.dir[1];
        self.glides += o.glides;
        self.progression += o.progression;
        self.alt += o.alt;
        self.vz += o.vz;
        self.hour += o.hour;
    }
}

/// The pixels of `BLOCK × BLOCK` tiles of zoom `z`; `bx, by` count the blocks.
pub struct Block {
    pub z: u32,
    pub bx: u32,
    pub by: u32,
    cells: Vec<Cell>,
    visits: Vec<Visit>,
}

const SIDE: usize = BLOCK * TILE;

impl Block {
    pub fn new(z: u32, bx: u32, by: u32) -> Block {
        Block {
            z,
            bx,
            by,
            cells: vec![Cell::default(); SIDE * SIDE],
            visits: Vec::new(),
        }
    }

    /// Bounding box of a block in the unit of the points.
    pub fn area(z: u32, bx: u32, by: u32) -> [i32; 4] {
        let side = ((SIDE as i64) << (Z_REF - z)) * SUB as i64;
        let lo = |b: u32| (b as i64 * side).min(i32::MAX as i64) as i32;
        let hi = |b: u32| ((b as i64 + 1) * side - 1).min(i32::MAX as i64) as i32;
        [lo(bx), lo(by), hi(bx), hi(by)]
    }

    /// Adds one flight, drawn as a line one pixel wide.
    pub fn draw(&mut self, path: &Path2d) {
        let area = Block::area(self.z, self.bx, self.by);
        let unit = SUB * (1u64 << (Z_REF - self.z)) as f64;
        let origin = [
            (self.bx as usize * SIDE) as f64,
            (self.by as usize * SIDE) as f64,
        ];
        let px = |p: &Point| [p.x as f64 / unit - origin[0], p.y as f64 / unit - origin[1]];
        let mut visits = std::mem::take(&mut self.visits);
        visits.clear();
        for (c, bbox) in path.boxes.iter().enumerate() {
            if !overlap(bbox, &area) {
                continue;
            }
            let first = (c * CHUNK).max(1);
            for i in first..((c + 1) * CHUNK).min(path.points.len()) {
                let (a, b) = (&path.points[i - 1], &path.points[i]);
                let own = [a.x.min(b.x), a.y.min(b.y), a.x.max(b.x), a.y.max(b.y)];
                if b.flags & MOVE != 0 || !overlap(&own, &area) {
                    continue;
                }
                stretch(px(a), px(b), b, &mut visits);
            }
        }
        visits.sort_unstable_by_key(|v| v.pixel);
        for same in visits.chunk_by(|a, b| a.pixel == b.pixel) {
            let mut v = same[0];
            same[1..].iter().for_each(|o| v.add(o));
            let cell = &mut self.cells[v.pixel as usize];
            cell.n += 1;
            if v.glides > 0.0 {
                // a flight that thermals here too brings less direction
                cell.dir[0] += v.dir[0] / v.steps;
                cell.dir[1] += v.dir[1] / v.steps;
            }
            cell.progression += v.progression / v.steps;
            cell.alt += v.alt / v.steps;
            cell.vz += v.vz / v.steps;
            cell.hour += v.hour / v.steps;
        }
        self.visits = visits;
    }

    /// Adds what other flights did in the same block.
    pub fn merge(mut self, other: Block) -> Block {
        for (a, b) in self.cells.iter_mut().zip(&other.cells) {
            a.n += b.n;
            a.dir[0] += b.dir[0];
            a.dir[1] += b.dir[1];
            a.progression += b.progression;
            a.alt += b.alt;
            a.vz += b.vz;
            a.hour += b.hour;
        }
        self
    }

    /// Empties the pixels out of `[x0, y0, x1, y1]`, in the unit of the points.
    pub fn clip(&mut self, inside: &[i32; 4]) {
        let unit = (SUB as i64) << (Z_REF - self.z);
        let origin = [self.bx, self.by].map(|b| b as i64 * SIDE as i64);
        let [x0, y0, x1, y1] = inside.map(|v| v as i64 / unit);
        let (cols, rows) = (
            x0 - origin[0]..=x1 - origin[0],
            y0 - origin[1]..=y1 - origin[1],
        );
        for (i, cell) in self.cells.iter_mut().enumerate() {
            let (c, r) = ((i % SIDE) as i64, (i / SIDE) as i64);
            if !cols.contains(&c) || !rows.contains(&r) {
                *cell = Cell::default();
            }
        }
    }

    /// The tiles where something flew, as `(x, y, statistics)`.
    pub fn tiles(&self) -> Vec<(u32, u32, TileStats)> {
        let mut out = Vec::new();
        for ty in 0..BLOCK {
            for tx in 0..BLOCK {
                let mut tile = TileStats::default();
                for row in 0..TILE {
                    let start = (ty * TILE + row) * SIDE + tx * TILE;
                    tile.pixels
                        .extend(self.cells[start..start + TILE].iter().map(Pixel::from_cell));
                }
                if tile.pixels.iter().any(|p| p.n > 0) {
                    let at = |b: u32, t: usize| b * BLOCK as u32 + t as u32;
                    out.push((at(self.bx, tx), at(self.by, ty), tile));
                }
            }
        }
        out
    }
}

/// Visits of the pixels from `a` to `b` (pixels of the block), one per step along the longer axis.
fn stretch(a: [f64; 2], b: [f64; 2], p: &Point, out: &mut Vec<Visit>) {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dy);
    let glide = p.flags & SPIRAL == 0 && len > 0.0;
    let n = dx.abs().max(dy.abs()).ceil().max(1.0);
    // the weight of a step is its length, so that a pixel cut by a corner is shared fairly
    let w = (len / n).max(1e-3) as f32;
    let dir = if glide {
        [w * (dx / len) as f32, w * (dy / len) as f32]
    } else {
        [0.0; 2]
    };
    for k in 0..n as usize {
        let u = (k as f64 + 0.5) / n;
        let (c, r) = ((a[0] + u * dx).floor(), (a[1] + u * dy).floor());
        if c < 0.0 || r < 0.0 || c >= SIDE as f64 || r >= SIDE as f64 {
            continue;
        }
        let v = Visit {
            pixel: (r as usize * SIDE + c as usize) as u32,
            steps: w,
            dir,
            glides: if glide { w } else { 0.0 },
            progression: w * p.progression as f32,
            alt: w * p.alt as f32,
            vz: w * p.vz as f32,
            hour: w * p.hour as f32,
        };
        match out.last_mut() {
            Some(last) if last.pixel == v.pixel => last.add(&v),
            _ => out.push(v),
        }
    }
}

/// Means over the flights of a pixel, in the units of `Point`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pixel {
    /// Different flights through the pixel.
    pub n: u32,
    /// Mean direction, east then south, ±32767: its length is 1 when every flight goes the same way.
    pub dir: [i16; 2],
    pub progression: u8,
    pub alt: u8,
    pub vz: i8,
    pub hour: u8,
}

impl Pixel {
    const BYTES: usize = 12;

    fn from_cell(c: &Cell) -> Pixel {
        if c.n == 0 {
            return Pixel::default();
        }
        let n = c.n as f32;
        let dir = |v: f32| (v / n * 32767.0).round().clamp(-32767.0, 32767.0) as i16;
        Pixel {
            n: c.n,
            dir: [dir(c.dir[0]), dir(c.dir[1])],
            progression: (c.progression / n).round() as u8,
            alt: (c.alt / n).round() as u8,
            vz: (c.vz / n).round() as i8,
            hour: (c.hour / n).round() as u8,
        }
    }

    fn to_bytes(self) -> [u8; Pixel::BYTES] {
        let mut b = [0; Pixel::BYTES];
        b[..4].copy_from_slice(&self.n.to_le_bytes());
        b[4..6].copy_from_slice(&self.dir[0].to_le_bytes());
        b[6..8].copy_from_slice(&self.dir[1].to_le_bytes());
        b[8..].copy_from_slice(&[self.progression, self.alt, self.vz as u8, self.hour]);
        b
    }

    fn from_bytes(b: &[u8]) -> Pixel {
        Pixel {
            n: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            dir: [
                i16::from_le_bytes([b[4], b[5]]),
                i16::from_le_bytes([b[6], b[7]]),
            ],
            progression: b[8],
            alt: b[9],
            vz: b[10] as i8,
            hour: b[11],
        }
    }
}

/// `TILE × TILE` pixels, row by row from the north-west corner.
#[derive(Clone, Debug, Default)]
pub struct TileStats {
    pub pixels: Vec<Pixel>,
}

pub fn stats_path(dir: &Path, z: u32, x: u32, y: u32) -> PathBuf {
    dir.join(format!("{z}/{x}/{y}.zst"))
}

impl TileStats {
    pub fn write(&self, path: &Path) -> Result<()> {
        // byte planes: zstd does better on them than on whole pixels
        let mut planes = vec![0u8; self.pixels.len() * Pixel::BYTES];
        for (i, p) in self.pixels.iter().enumerate() {
            for (k, b) in p.to_bytes().into_iter().enumerate() {
                planes[k * self.pixels.len() + i] = b;
            }
        }
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, zstd::encode_all(&planes[..], 1)?)?;
        Ok(())
    }

    pub fn read(path: &Path) -> Result<TileStats> {
        let raw = fs::read(path).with_context(|| path.display().to_string())?;
        let planes = zstd::decode_all(&raw[..])?;
        let n = TILE * TILE;
        ensure!(
            planes.len() == n * Pixel::BYTES,
            "{}: wrong size",
            path.display()
        );
        let pixel = |i: usize| {
            let b: [u8; Pixel::BYTES] = std::array::from_fn(|k| planes[k * n + i]);
            Pixel::from_bytes(&b)
        };
        Ok(TileStats {
            pixels: (0..n).map(pixel).collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Point at pixel `(x, y)` of zoom 13, from the north-west corner of the world.
    fn at(x: f64, y: f64, flags: u8) -> Point {
        Point {
            x: (x * SUB) as i32,
            y: (y * SUB) as i32,
            progression: 100,
            alt: 50,
            vz: -20,
            hour: 130,
            flags,
        }
    }

    fn pixel(b: &Block, x: usize, y: usize) -> Pixel {
        let tiles = b.tiles();
        let want = ((x / TILE) as u32, (y / TILE) as u32);
        let tile = tiles.iter().find(|t| (t.0, t.1) == want);
        tile.map_or(Pixel::default(), |t| {
            t.2.pixels[(y % TILE) * TILE + x % TILE]
        })
    }

    #[test]
    fn a_flight_counts_once_per_pixel() {
        let mut b = Block::new(13, 0, 0);
        // east then back west over the same pixels
        let there_and_back = vec![at(10.5, 5.5, MOVE), at(20.5, 5.5, 0), at(10.5, 5.5, 0)];
        b.draw(&Path2d::new(there_and_back));
        let p = pixel(&b, 15, 5);
        assert_eq!(
            (p.n, p.progression, p.alt, p.vz, p.hour),
            (1, 100, 50, -20, 130)
        );
        assert!(
            p.dir[0].abs() < 10,
            "opposite directions cancel: {:?}",
            p.dir
        );
        assert_eq!(pixel(&b, 15, 6).n, 0);
    }

    #[test]
    fn direction() {
        let mut b = Block::new(13, 0, 0);
        b.draw(&Path2d::new(vec![at(10.5, 5.5, MOVE), at(20.5, 5.5, 0)]));
        b.draw(&Path2d::new(vec![at(15.5, 0.5, MOVE), at(15.5, 9.5, 0)]));
        assert_eq!(pixel(&b, 12, 5).dir, [32767, 0]); // east
        assert_eq!(pixel(&b, 15, 2).dir, [0, 32767]); // south
        let cross = pixel(&b, 15, 5);
        assert_eq!((cross.n, cross.dir), (2, [16384, 16384]));
    }

    #[test]
    fn thermals_have_no_direction() {
        let mut b = Block::new(13, 0, 0);
        b.draw(&Path2d::new(vec![
            at(10.5, 5.5, MOVE),
            at(20.5, 5.5, SPIRAL),
        ]));
        let p = pixel(&b, 15, 5);
        assert_eq!((p.n, p.dir), (1, [0, 0]));
    }

    #[test]
    fn no_line_across_a_move() {
        let mut b = Block::new(13, 0, 0);
        b.draw(&Path2d::new(vec![at(10.5, 5.5, MOVE), at(20.5, 5.5, MOVE)]));
        assert!(b.tiles().is_empty());
    }

    /// A line over several tiles, blocks and chunks has no hole and no double count.
    #[test]
    fn seams() {
        let n = 3 * CHUNK;
        let y = SIDE as f64 + 3.5;
        let points = (0..n)
            .map(|i| at(1000.5 + 10.0 * i as f64, y, if i == 0 { MOVE } else { 0 }))
            .collect();
        let path = Path2d::new(points);
        let mut covered = 0;
        for bx in 0..2 {
            let mut b = Block::new(13, bx, 1);
            b.draw(&path);
            for (_, ty, t) in b.tiles() {
                assert_eq!(ty as usize, BLOCK);
                covered += t.pixels.iter().map(|p| p.n).sum::<u32>();
                assert!(t.pixels.iter().all(|p| p.n <= 1));
            }
        }
        assert_eq!(covered as usize, 10 * (n - 1));
    }

    #[test]
    fn simplified_paths() {
        let mut points: Vec<Point> = (0..=80)
            .map(|i| at(10.5 + i as f64 / 4.0, 5.5, 0))
            .collect();
        points[0].flags = MOVE;
        points[41].flags = SPIRAL;
        points[60].progression = 200;
        let s = simplify(&points, SUB);
        assert!(s.len() < 25, "{} points", s.len());
        assert_eq!((s[0], s[s.len() - 1].x), (points[0], points[80].x));
        let spiral: Vec<&Point> = s.iter().filter(|p| p.flags == SPIRAL).collect();
        assert_eq!((spiral.len(), spiral[0].x), (1, points[41].x));
        assert!(s.iter().any(|p| p.progression == 125)); // one of four stretches at 200, the rest at 100
        assert!(s.iter().all(|p| (p.alt, p.vz, p.hour) == (50, -20, 130)));
    }

    #[test]
    fn clipped_to_the_region() {
        let mut b = Block::new(12, 0, 0);
        b.draw(&Path2d::new(vec![at(10.5, 5.5, MOVE), at(90.5, 5.5, 0)]));
        // pixels 20 to 60 of zoom 13 are pixels 10 to 30 of zoom 12
        b.clip(&[20.5, 0.0, 60.5, 100.0].map(|v| (v * SUB) as i32));
        let seen: Vec<usize> = (0..60).filter(|&x| pixel(&b, x, 2).n > 0).collect();
        assert_eq!(seen, (10..=30).collect::<Vec<_>>());
    }

    #[test]
    fn merged_blocks() {
        let path = |y: f64| Path2d::new(vec![at(10.5, y, MOVE), at(20.5, y, 0)]);
        let mut both = Block::new(13, 0, 0);
        let mut parts = [Block::new(13, 0, 0), Block::new(13, 0, 0)];
        for (part, y) in parts.iter_mut().zip([5.2, 5.8]) {
            part.draw(&path(y));
            both.draw(&path(y));
        }
        let [a, b] = parts;
        let merged = a.merge(b);
        assert_eq!(pixel(&merged, 15, 5).n, 2);
        assert_eq!(pixel(&merged, 15, 5), pixel(&both, 15, 5));
    }

    #[test]
    fn files_give_the_same_pixels() {
        let mut b = Block::new(12, 0, 0);
        b.draw(&Path2d::new(vec![at(10.0, 5.0, MOVE), at(300.0, 200.0, 0)]));
        let (_, _, tile) = b.tiles().remove(0);
        let path = std::env::temp_dir().join(format!("tile_{}.zst", std::process::id()));
        tile.write(&path).unwrap();
        let back = TileStats::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert_eq!(tile.pixels, back.pixels);
    }

    #[test]
    fn blocks_follow_the_stretches_and_skip_the_jumps() {
        let side = SIDE as f64;
        let path = Path2d::new(vec![
            at(10.0, 10.0, MOVE),
            at(side + 10.0, 20.0, 0),
            // recording error: a jump far away, not drawn
            at(50.0 * side + 10.0, 50.0 * side + 10.0, MOVE),
            at(50.0 * side + 20.0, 50.0 * side + 10.0, 0),
        ]);
        let world = [0, 0, i32::MAX, i32::MAX];
        assert_eq!(path.blocks(13, &world), [(0, 0), (1, 0), (50, 50)]);
        assert_eq!(path.blocks(12, &world), [(0, 0), (25, 25)]);
        let west = [0, 0, (side * SUB) as i32 - 1, i32::MAX];
        assert_eq!(path.blocks(13, &west), [(0, 0)]);
    }
}
