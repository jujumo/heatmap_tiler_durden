//! Colours of the tiles.

use clap::ValueEnum;
use serde::Serialize;

use crate::path::{ALT_UNIT, HOUR_UNIT, VZ_UNIT};
use crate::stats::Pixel;

/// What the hue of a pixel shows. In every mode but `Traffic`, the opacity shows the traffic.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Number of flights, as a rainbow.
    Traffic,
    /// Mean direction; grey where the directions disagree and in thermals.
    Heading,
    /// Share of the flight time elapsed.
    Progression,
    Altitude,
    /// Vertical speed.
    Climb,
    /// Local solar time.
    Hour,
}

type Rgb = [f64; 3];

const TRAFFIC: &[u32] = &[
    0x0000a0, 0x0030ff, 0x00a0ff, 0x30e8d0, 0xa0f060, 0xffe000, 0xff8800, 0xff2000, 0xb00000,
    0x400000,
];
const PROGRESSION: &[u32] = &[
    0x1a9850, 0x35b8c8, 0x3a6fe0, 0x8a3fd0, 0xe0389a, 0xf0452a, 0xffb000,
];
const ALTITUDE: &[u32] = &[0x2640e6, 0x1abfd9, 0x4ce64c, 0xffd926, 0xff4033];
const CLIMB: &[u32] = &[0x1a4dff, 0x4d99ff, 0x999999, 0xff8c33, 0xff1a1a];
const HOUR: &[u32] = &[0x4066ff, 0x33d9cc, 0xf2e05a, 0xff8c26, 0xd92680];

impl Mode {
    pub fn name(self) -> String {
        self.to_possible_value().unwrap().get_name().to_string()
    }

    /// Colours at regular steps, range and unit of the colour bar.
    pub fn legend(self) -> (Vec<String>, f64, f64, &'static str) {
        let hex = |c: &u32| format!("#{c:06x}");
        match self {
            Mode::Traffic => (
                TRAFFIC.iter().map(hex).collect(),
                0.0,
                1.0,
                "traffic, log scale",
            ),
            Mode::Heading => {
                // from north, clockwise
                let wheel = |k: i32| {
                    let c = heading_colour((90.0 - 30.0 * k as f64).to_radians(), 1.0).map(byte);
                    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
                };
                (
                    (0..=12).map(wheel).collect(),
                    0.0,
                    360.0,
                    "degrees from north",
                )
            }
            Mode::Progression => (
                PROGRESSION.iter().map(hex).collect(),
                0.0,
                1.0,
                "share of the flight time",
            ),
            Mode::Altitude => (ALTITUDE.iter().map(hex).collect(), ALT_MIN, ALT_MAX, "m"),
            Mode::Climb => (CLIMB.iter().map(hex).collect(), -VZ_MAX, VZ_MAX, "m/s"),
            Mode::Hour => (
                HOUR.iter().map(hex).collect(),
                HOUR_MIN,
                HOUR_MAX,
                "h, local solar time",
            ),
        }
    }

    /// Colour of a pixel. `top` is the number of flights at the end of the traffic scale.
    pub fn rgba(self, p: &Pixel, top: f64) -> [u8; 4] {
        // 0 for one flight, 1 for `top` flights and more
        let traffic = ((p.n as f64).ln() / top.max(2.0).ln()).clamp(0.0, 1.0);
        let traffic = (traffic * 63.0).round() / 63.0;
        let span = |v: f64, lo: f64, hi: f64| (v - lo) / (hi - lo);
        let colour = match self {
            Mode::Traffic => ramp(TRAFFIC, traffic),
            Mode::Heading => {
                let (e, n) = (p.dir[0] as f64 / 32767.0, -(p.dir[1] as f64) / 32767.0);
                heading_colour(n.atan2(e), e.hypot(n).min(1.0))
            }
            Mode::Progression => ramp(PROGRESSION, p.progression as f64 / 255.0),
            Mode::Altitude => ramp(ALTITUDE, span(p.alt as f64 * ALT_UNIT, ALT_MIN, ALT_MAX)),
            Mode::Climb => ramp(CLIMB, span(p.vz as f64 * VZ_UNIT, -VZ_MAX, VZ_MAX)),
            Mode::Hour => ramp(HOUR, span(p.hour as f64 * HOUR_UNIT, HOUR_MIN, HOUR_MAX)),
        };
        let alpha = match self {
            Mode::Traffic => 0.35 + 0.65 * (traffic / 0.25).min(1.0),
            _ => 0.25 + 0.75 * (traffic / 0.7).min(1.0),
        };
        let c = colour.map(byte);
        // 16 levels of opacity: not visible, and the files are smaller
        [c[0], c[1], c[2], byte((alpha * 15.0).round() / 15.0)]
    }
}

const ALT_MIN: f64 = 500.0;
const ALT_MAX: f64 = 3500.0;
const VZ_MAX: f64 = 2.0;
const HOUR_MIN: f64 = 10.0;
const HOUR_MAX: f64 = 18.0;

fn byte(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn ramp(stops: &[u32], t: f64) -> Rgb {
    let t = t.clamp(0.0, 1.0) * (stops.len() - 1) as f64;
    let i = (t as usize).min(stops.len() - 2);
    let rgb = |c: u32| [c >> 16 & 255, c >> 8 & 255, c & 255].map(|v| v as f64 / 255.0);
    let (a, b, u) = (rgb(stops[i]), rgb(stops[i + 1]), t - i as f64);
    std::array::from_fn(|k| a[k] + u * (b[k] - a[k]))
}

/// Cyclic: east red, north green, west cyan-blue, south violet, as in the 3D viewer. `angle` is
/// counter-clockwise from east; `agreement` is 1 when every flight goes that way, 0 gives grey.
fn heading_colour(angle: f64, agreement: f64) -> Rgb {
    // constant lightness in OKLCH, so that no direction looks stronger than another
    let (l, c, h) = (0.68, 0.17 * agreement.sqrt(), angle + 29f64.to_radians());
    let (a, b) = (c * h.cos(), c * h.sin());
    let cone = [
        l + 0.396_337_777_4 * a + 0.215_803_757_3 * b,
        l - 0.105_561_345_8 * a - 0.063_854_172_8 * b,
        l - 0.089_484_177_5 * a - 1.291_485_548 * b,
    ]
    .map(|v| v.powi(3));
    let linear = [
        4.076_741_662_1 * cone[0] - 3.307_711_591_3 * cone[1] + 0.230_969_929_2 * cone[2],
        -1.268_438_004_6 * cone[0] + 2.609_757_401_1 * cone[1] - 0.341_319_396_5 * cone[2],
        -0.004_196_086_3 * cone[0] - 0.703_418_614_7 * cone[1] + 1.707_614_700_9 * cone[2],
    ];
    linear.map(|v| {
        let v = v.clamp(0.0, 1.0);
        if v <= 0.003_130_8 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heading(e: i16, s: i16) -> [u8; 4] {
        let p = Pixel {
            n: 10,
            dir: [e, s],
            ..Pixel::default()
        };
        Mode::Heading.rgba(&p, 100.0)
    }

    #[test]
    fn headings() {
        let [r, g, b, _] = heading(32767, 0);
        assert!(r > g && r > b, "east is red");
        let [r, g, b, _] = heading(0, -32767);
        assert!(g > r && g > b, "north is green");
        let [r, g, b, _] = heading(-32767, 0);
        assert!(b > r && g > r, "west is cyan-blue");
        let [r, g, b, _] = heading(0, 32767);
        assert!(b > g && r > g, "south is violet");
        let [r, g, b, _] = heading(0, 0);
        assert!(
            r.abs_diff(g) < 3 && g.abs_diff(b) < 3,
            "no agreement is grey"
        );
    }

    #[test]
    fn traffic_scale() {
        let at = |n| {
            Mode::Traffic.rgba(
                &Pixel {
                    n,
                    ..Pixel::default()
                },
                1000.0,
            )
        };
        assert_eq!(at(1)[..3], [0, 0, 0xa0]);
        assert_eq!(at(1000), [0x40, 0, 0, 255]);
        assert_eq!(at(50_000), at(1000));
    }
}
