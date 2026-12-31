//! A flight as a polyline in Web Mercator pixels, with what the tiles show along it.

use std::f64::consts::PI;

use volight_core::geo::{from_igc_units, Projection};
use volight_core::model::{Kind, Piece, Timeline};
use volight_core::Flight;

/// Side of a tile, pixels.
pub const TILE: usize = 256;
/// Zoom of the pixels in which the points are stored.
pub const Z_REF: u32 = 13;
/// Points per pixel of `Z_REF`.
pub const SUB: f64 = 64.0;

/// Moves faster than this are recording errors and are not drawn, m/s.
const SPEED_MAX: f64 = 45.0;
const VZ_MAX: f64 = 15.0;

/// Points per quarter turn of a spiral, and per rounded corner.
const SPIRAL_STEPS: i64 = 3;
const CORNER_STEPS: usize = 6;

/// Metres of altitude, m/s and hours per unit of the bytes of a `Point`.
pub const ALT_UNIT: f64 = 20.0;
pub const VZ_UNIT: f64 = 0.05;
pub const HOUR_UNIT: f64 = 0.1;

pub const MOVE: u8 = 1;
pub const SPIRAL: u8 = 2;

/// End of a stretch, and the properties of that stretch, which starts at the previous point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    /// Web Mercator, east then south, `1 / SUB` pixel of zoom `Z_REF`.
    pub x: i32,
    pub y: i32,
    /// Share of the flight time elapsed, 0 to 255.
    pub progression: u8,
    /// `ALT_UNIT` m.
    pub alt: u8,
    /// `VZ_UNIT` m/s.
    pub vz: i8,
    /// Local solar time, `HOUR_UNIT` h.
    pub hour: u8,
    /// `MOVE`: nothing is drawn from the previous point; `SPIRAL`: the stretch is in a thermal.
    pub flags: u8,
}

/// Longitude and latitude to `[0, 1]`, east then south.
pub fn mercator(lon: f64, lat: f64) -> (f64, f64) {
    let s = lat.to_radians().sin();
    (
        lon / 360.0 + 0.5,
        0.5 - ((1.0 + s) / (1.0 - s)).ln() / (4.0 * PI),
    )
}

/// The polyline of the airborne part of `flight`.
pub fn flight_points(flight: &Flight) -> Vec<Point> {
    let tl = Timeline::new(flight);
    let mut air: Option<(i64, i64)> = None;
    let mut times: Vec<f64> = Vec::new();
    let mut spirals: Vec<(f64, f64)> = Vec::new();
    // spans without a path: nothing is drawn across them
    let mut holes: Vec<(f64, f64)> = Vec::new();
    for p in &tl.pieces {
        let (ta, tb) = p.span();
        match p {
            Piece::Ground { .. } | Piece::Gap { .. } => {
                holes.push((ta as f64, tb as f64));
                continue;
            }
            Piece::Spiral(s) => {
                let n = (s.quarter_turns().abs() * SPIRAL_STEPS).max(2);
                times.extend((1..n).map(|k| ta as f64 + (tb - ta) as f64 * k as f64 / n as f64));
                spirals.push((ta as f64, tb as f64));
            }
            Piece::Raw { t, .. } => times.extend(&t[1..t.len().saturating_sub(1).max(1)]),
            Piece::Segment { .. } => {}
        }
        times.push(ta as f64);
        times.push(tb as f64);
        air = Some(air.map_or((ta, tb), |(a, b)| (a.min(ta), b.max(tb))));
    }
    let Some((start, end)) = air else {
        return Vec::new();
    };
    for c in &tl.corners {
        let step = (c.tb - c.ta) / CORNER_STEPS as f64;
        times.extend((0..=CORNER_STEPS).map(|k| c.ta + step * k as f64));
    }
    times.sort_by(f64::total_cmp);
    times.dedup();

    let ev = tl.evaluate(&times, false, true);
    let proj = Projection::new(from_igc_units(flight.lat0), from_igc_units(flight.lon0));
    let scale = (TILE << Z_REF) as f64 * SUB;
    let duration = (end - start).max(1) as f64;
    let within = |spans: &[(f64, f64)], cursor: &mut usize, t: f64| {
        while *cursor < spans.len() && spans[*cursor].1 <= t {
            *cursor += 1;
        }
        *cursor < spans.len() && spans[*cursor].0 <= t
    };
    let (mut in_hole, mut in_spiral) = (0, 0);
    let mut prev: Option<(f64, [f64; 3])> = None;
    let mut out: Vec<Point> = Vec::with_capacity(times.len());
    for (i, &t) in times.iter().enumerate() {
        if ev.kind[i] == Kind::None {
            prev = None;
            continue;
        }
        let p = [ev.x[i], ev.y[i], ev.z[i]];
        let (lat, lon) = proj.inverse(p[0], p[1]);
        let (x, y) = mercator(lon, lat);
        let mut point = Point {
            x: (x * scale).round() as i32,
            y: (y * scale).round() as i32,
            progression: 0,
            alt: 0,
            vz: 0,
            hour: 0,
            flags: MOVE,
        };
        if let Some((tp, a)) = prev {
            let (dt, mid) = (t - tp, (t + tp) / 2.0);
            let (dh, dz) = ((p[0] - a[0]).hypot(p[1] - a[1]), p[2] - a[2]);
            let hole = within(&holes, &mut in_hole, mid);
            let spiral = within(&spirals, &mut in_spiral, mid);
            // the synthesised glider may jump a little where a spiral starts or ends
            let sane =
                dh <= SPEED_MAX * dt.max(1.0) + 50.0 && dz.abs() <= VZ_MAX * dt.max(1.0) + 20.0;
            if !hole && sane {
                point.flags = if spiral { SPIRAL } else { 0 };
                point.progression = (255.0 * (mid - start as f64) / duration).round() as u8;
                let alt = (p[2] + a[2]) / 2.0;
                point.alt = (alt / ALT_UNIT).round().clamp(0.0, 255.0) as u8;
                point.vz = (dz / dt / VZ_UNIT).round().clamp(-127.0, 127.0) as i8;
                let hour = ((flight.t0 as f64 + mid) / 3600.0 + lon / 15.0).rem_euclid(24.0);
                point.hour = ((hour / HOUR_UNIT).round() as u32 % 240) as u8;
            }
        }
        prev = Some((t, p));
        out.push(point);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mercator_corners() {
        let (x, y) = mercator(0.0, 0.0);
        assert!((x - 0.5).abs() < 1e-12 && (y - 0.5).abs() < 1e-12);
        let (x, y) = mercator(-180.0, 85.051_128_779_806_59);
        assert!(x.abs() < 1e-12 && y.abs() < 1e-9);
    }
}
