//! The solver's two file formats (docs/method.md, "Files") and what can be computed from a field.

use std::fs;

#[derive(Debug)]
pub struct Field {
    pub nx: usize,
    pub ny: usize,
    pub steps: u64,
    pub rho: Vec<f64>,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
}

/// Splits a file into its first line and the bytes after it.
fn header(data: &[u8]) -> Result<(Vec<String>, &[u8]), String> {
    let end = data.iter().position(|b| *b == b'\n').ok_or("no header line")?;
    let line = std::str::from_utf8(&data[..end]).map_err(|_| "the header is not text")?;
    Ok((line.split_whitespace().map(String::from).collect(), &data[end + 1..]))
}

fn doubles(bytes: &[u8]) -> Vec<f64> {
    bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

impl Field {
    pub fn parse(data: &[u8]) -> Result<Field, String> {
        let (fields, body) = header(data)?;
        if fields.len() != 4 || fields[0] != "LBMFIELD1" {
            return Err("not a field file".into());
        }
        let number = |i: usize| fields[i].parse::<u64>().map_err(|_| "bad number in the header".to_string());
        let (nx, ny, steps) = (number(1)? as usize, number(2)? as usize, number(3)?);
        let n = nx.checked_mul(ny).filter(|n| *n > 0 && *n <= 1 << 28).ok_or("bad size in the header")?;
        if body.len() != 3 * 8 * n {
            return Err(format!("the header says {nx} x {ny} but the file holds {} bytes of data", body.len()));
        }
        Ok(Field { nx, ny, steps, rho: doubles(&body[..8 * n]), ux: doubles(&body[8 * n..16 * n]), uy: doubles(&body[16 * n..]) })
    }

    pub fn read(path: &str) -> Result<Field, String> {
        Field::parse(&fs::read(path).map_err(|e| format!("{path}: {e}"))?).map_err(|e| format!("{path}: {e}"))
    }

    pub fn speed(&self) -> Vec<f64> {
        self.ux.iter().zip(&self.uy).map(|(u, v)| (u * u + v * v).sqrt()).collect()
    }

    /// d(uy)/dx - d(ux)/dy by central differences, one-sided at the edges of the grid.
    pub fn vorticity(&self) -> Vec<f64> {
        let (nx, ny) = (self.nx, self.ny);
        let at = |x: usize, y: usize| y * nx + x;
        let mut out = vec![0.0; nx * ny];
        for y in 0..ny {
            for x in 0..nx {
                let (x0, x1) = (x.saturating_sub(1), (x + 1).min(nx - 1));
                let (y0, y1) = (y.saturating_sub(1), (y + 1).min(ny - 1));
                let dvdx = if x1 > x0 { (self.uy[at(x1, y)] - self.uy[at(x0, y)]) / (x1 - x0) as f64 } else { 0.0 };
                let dudy = if y1 > y0 { (self.ux[at(x, y1)] - self.ux[at(x, y0)]) / (y1 - y0) as f64 } else { 0.0 };
                out[at(x, y)] = dvdx - dudy;
            }
        }
        out
    }

    pub fn mass(&self) -> f64 {
        self.rho.iter().sum()
    }

    pub fn kinetic_energy(&self) -> f64 {
        (0..self.rho.len()).map(|i| 0.5 * self.rho[i] * (self.ux[i] * self.ux[i] + self.uy[i] * self.uy[i])).sum()
    }

    /// The largest absolute difference in each of density, x velocity and y velocity.
    pub fn difference(&self, other: &Field) -> Result<[f64; 3], String> {
        if (self.nx, self.ny) != (other.nx, other.ny) {
            return Err(format!("sizes differ: {} x {} and {} x {}", self.nx, self.ny, other.nx, other.ny));
        }
        let worst = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        Ok([worst(&self.rho, &other.rho), worst(&self.ux, &other.ux), worst(&self.uy, &other.uy)])
    }
}

/// The solid mask of a case file: true where a node is solid.
pub fn read_solid(path: &str) -> Result<(usize, usize, Vec<bool>), String> {
    let data = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let (fields, body) = header(&data)?;
    if fields.len() != 6 || fields[0] != "LBMCASE1" {
        return Err(format!("{path}: not a case file"));
    }
    let nx: usize = fields[1].parse().map_err(|_| "bad size")?;
    let ny: usize = fields[2].parse().map_err(|_| "bad size")?;
    if body.len() < nx * ny {
        return Err(format!("{path}: shorter than its header says"));
    }
    Ok((nx, ny, body[..nx * ny].iter().map(|b| *b != 0).collect()))
}

#[cfg(test)]
pub fn sample(nx: usize, ny: usize, f: impl Fn(f64, f64) -> (f64, f64, f64)) -> Field {
    let mut field = Field { nx, ny, steps: 7, rho: vec![], ux: vec![], uy: vec![] };
    for y in 0..ny {
        for x in 0..nx {
            let (r, u, v) = f(x as f64, y as f64);
            field.rho.push(r);
            field.ux.push(u);
            field.uy.push(v);
        }
    }
    field
}

#[cfg(test)]
pub fn to_bytes(f: &Field) -> Vec<u8> {
    let mut out = format!("LBMFIELD1 {} {} {}\n", f.nx, f.ny, f.steps).into_bytes();
    for a in [&f.rho, &f.ux, &f.uy] {
        a.iter().for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_field_survives_writing_and_reading() {
        let f = sample(5, 3, |x, y| (1.0 + 0.1 * x, 0.01 * y, -0.02 * x));
        let back = Field::parse(&to_bytes(&f)).unwrap();
        assert_eq!((back.nx, back.ny, back.steps), (5, 3, 7));
        assert_eq!(back.difference(&f).unwrap(), [0.0; 3]);
    }

    #[test]
    fn damaged_files_are_refused() {
        let good = to_bytes(&sample(4, 4, |_, _| (1.0, 0.0, 0.0)));
        assert!(Field::parse(&good[..good.len() - 1]).unwrap_err().contains("bytes of data"));
        assert!(Field::parse(b"LBMCASE1 4 4 1\n").is_err());
        assert!(Field::parse(b"LBMFIELD1 4 x 1\n").is_err());
        assert!(Field::parse(b"LBMFIELD1 0 4 1\n").is_err());
        assert!(Field::parse(b"no newline at all").is_err());
    }

    #[test]
    fn rigid_rotation_has_vorticity_twice_its_angular_speed() {
        let omega = 0.003;
        let f = sample(20, 16, |x, y| (1.0, -omega * (y - 8.0), omega * (x - 10.0)));
        assert!(f.vorticity().iter().all(|w| (w - 2.0 * omega).abs() < 1e-15));
    }

    #[test]
    fn shear_flow_has_the_vorticity_of_its_gradient_and_uniform_flow_none() {
        let shear = sample(8, 8, |_, y| (1.0, 0.01 * y, 0.0));
        assert!(shear.vorticity().iter().all(|w| (w + 0.01).abs() < 1e-15));
        let uniform = sample(8, 8, |_, _| (1.0, 0.05, -0.02));
        assert!(uniform.vorticity().iter().all(|w| *w == 0.0));
        assert!((uniform.speed()[0] - (0.05f64 * 0.05 + 0.02 * 0.02).sqrt()).abs() < 1e-17);
    }

    #[test]
    fn mass_energy_and_difference() {
        let a = sample(4, 2, |_, _| (2.0, 0.1, 0.0));
        assert_eq!(a.mass(), 16.0);
        assert!((a.kinetic_energy() - 8.0 * 0.5 * 2.0 * 0.01).abs() < 1e-15);
        let mut b = sample(4, 2, |_, _| (2.0, 0.1, 0.0));
        b.uy[3] = 1e-9;
        assert_eq!(a.difference(&b).unwrap(), [0.0, 0.0, 1e-9]);
        assert!(a.difference(&sample(2, 4, |_, _| (2.0, 0.1, 0.0))).is_err());
    }
}
