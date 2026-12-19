//! Turning a field into pixels.

use crate::field::Field;

/// Light to dark blue for a magnitude t in 0..=1.
fn sequential(t: f64) -> [u8; 3] {
    let stops = [[247.0, 251.0, 255.0], [158.0, 202.0, 245.0], [37.0, 125.0, 224.0], [12.0, 52.0, 110.0]];
    blend(&stops, t)
}

/// Blue through neutral grey to orange for a signed value t in -1..=1: the midpoint carries no hue.
fn diverging(t: f64) -> [u8; 3] {
    let stops = [[37.0, 125.0, 224.0], [150.0, 190.0, 235.0], [235.0, 235.0, 235.0], [248.0, 180.0, 140.0], [244.0, 114.0, 48.0]];
    blend(&stops, (t + 1.0) / 2.0)
}

fn blend(stops: &[[f64; 3]], t: f64) -> [u8; 3] {
    let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) } * (stops.len() - 1) as f64;
    let i = (t.floor() as usize).min(stops.len() - 2);
    let w = t - i as f64;
    std::array::from_fn(|c| (stops[i][c] * (1.0 - w) + stops[i + 1][c] * w).round() as u8)
}

pub enum Quantity {
    Speed,
    Vorticity,
}

/// RGB pixels, top row first (the field's last row), each cell `scale` pixels wide. Solid nodes are grey.
pub fn pixels(field: &Field, quantity: &Quantity, solid: Option<&[bool]>, scale: usize) -> (usize, usize, Vec<u8>) {
    let values = match quantity {
        Quantity::Speed => field.speed(),
        Quantity::Vorticity => field.vorticity(),
    };
    let is_solid = |i: usize| solid.map(|s| s[i]).unwrap_or(false);
    // Scale by the 99.5th percentile of fluid values, so that one extreme corner does not flatten the rest.
    let mut magnitudes: Vec<f64> = (0..values.len()).filter(|i| !is_solid(*i)).map(|i| values[i].abs()).collect();
    magnitudes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let top = magnitudes.get(((magnitudes.len() as f64 * 0.995) as usize).min(magnitudes.len().saturating_sub(1))).copied().unwrap_or(0.0);
    let top = if top > 0.0 { top } else { 1.0 };
    let (w, h) = (field.nx * scale, field.ny * scale);
    let mut rgb = vec![0u8; w * h * 3];
    for py in 0..h {
        let y = field.ny - 1 - py / scale;
        for px in 0..w {
            let i = y * field.nx + px / scale;
            let colour = if is_solid(i) {
                [102, 102, 102]
            } else {
                match quantity {
                    Quantity::Speed => sequential(values[i] / top),
                    Quantity::Vorticity => diverging(values[i] / top),
                }
            };
            rgb[(py * w + px) * 3..(py * w + px) * 3 + 3].copy_from_slice(&colour);
        }
    }
    (w, h, rgb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::sample;

    #[test]
    fn colour_scales_have_the_right_ends_and_a_neutral_middle() {
        assert_eq!(sequential(0.0), [247, 251, 255]);
        assert_eq!(sequential(1.0), [12, 52, 110]);
        assert_eq!(sequential(7.0), sequential(1.0));
        assert_eq!(diverging(0.0), [235, 235, 235]);
        assert_eq!(diverging(-1.0), [37, 125, 224]);
        assert_eq!(diverging(1.0), [244, 114, 48]);
        assert_eq!(sequential(f64::NAN), sequential(0.0));
    }

    #[test]
    fn the_picture_is_upright_scaled_and_marks_solids() {
        // Speed grows with y, so the top of the picture must be the dark end.
        let field = sample(3, 4, |_, y| (1.0, 0.01 * y, 0.0));
        let mut solid = vec![false; 12];
        solid[0] = true; // bottom-left node
        let (w, h, rgb) = pixels(&field, &Quantity::Speed, Some(&solid), 2);
        assert_eq!((w, h, rgb.len()), (6, 8, 6 * 8 * 3));
        let pixel = |x: usize, y: usize| [rgb[(y * w + x) * 3], rgb[(y * w + x) * 3 + 1], rgb[(y * w + x) * 3 + 2]];
        assert_eq!(pixel(5, 0), [12, 52, 110]);
        assert_eq!(pixel(4, 1), pixel(5, 0));
        assert_eq!(pixel(0, 7), [102, 102, 102]);
        assert_eq!(pixel(2, 7), [247, 251, 255]);
    }

    #[test]
    fn opposite_vorticity_gets_opposite_colours() {
        let field = sample(16, 16, |x, y| (1.0, 0.01 * ((y - 8.0).abs()), 0.0 * x));
        let (w, _, rgb) = pixels(&field, &Quantity::Vorticity, None, 1);
        let pixel = |x: usize, y: usize| [rgb[(y * w + x) * 3], rgb[(y * w + x) * 3 + 1], rgb[(y * w + x) * 3 + 2]];
        assert_eq!(pixel(5, 2), [37, 125, 224]); // upper half: du/dy > 0, vorticity negative
        assert_eq!(pixel(5, 13), [244, 114, 48]);
    }
}
