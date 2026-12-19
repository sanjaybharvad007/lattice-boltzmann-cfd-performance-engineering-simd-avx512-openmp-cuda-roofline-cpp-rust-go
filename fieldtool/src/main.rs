//! fieldtool stats FIELD                       one JSON line of totals and extremes
//! fieldtool diff A B [--tolerance T]          largest differences; exit 1 if any exceeds T (default 0)
//! fieldtool png FIELD OUT.png [--quantity speed|vorticity] [--case CASE] [--scale N]

mod field;
mod png;
mod render;

use field::Field;

fn fail(message: &str) -> ! {
    eprintln!("fieldtool: {message}");
    std::process::exit(2);
}

fn option(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let read = |path: &String| Field::read(path).unwrap_or_else(|e| fail(&e));
    match (args.first().map(String::as_str), args.len()) {
        (Some("stats"), 2) => {
            let f = read(&args[1]);
            let max = |v: Vec<f64>| v.into_iter().fold(0.0f64, |m, x| m.max(x.abs()));
            println!(
                "{{\"nx\": {}, \"ny\": {}, \"steps\": {}, \"mass\": {:e}, \"kinetic_energy\": {:e}, \"max_speed\": {:e}, \"max_vorticity\": {:e}}}",
                f.nx, f.ny, f.steps, f.mass(), f.kinetic_energy(), max(f.speed()), max(f.vorticity())
            );
        }
        (Some("diff"), n) if n >= 3 => {
            let tolerance: f64 = option(&args, "--tolerance").map(|t| t.parse().unwrap_or_else(|_| fail("bad tolerance"))).unwrap_or(0.0);
            let d = read(&args[1]).difference(&read(&args[2])).unwrap_or_else(|e| fail(&e));
            println!("{{\"rho\": {:e}, \"ux\": {:e}, \"uy\": {:e}, \"tolerance\": {:e}}}", d[0], d[1], d[2], tolerance);
            if d.iter().any(|x| !(*x <= tolerance)) {
                std::process::exit(1);
            }
        }
        (Some("png"), n) if n >= 3 => {
            let f = read(&args[1]);
            let quantity = match option(&args, "--quantity").as_deref() {
                None | Some("speed") => render::Quantity::Speed,
                Some("vorticity") => render::Quantity::Vorticity,
                Some(_) => fail("the quantity is speed or vorticity"),
            };
            let scale: usize = option(&args, "--scale").map(|s| s.parse().unwrap_or(0)).unwrap_or(1);
            if scale == 0 || scale > 64 {
                fail("the scale is 1 to 64");
            }
            let solid = option(&args, "--case").map(|path| {
                let (nx, ny, solid) = field::read_solid(&path).unwrap_or_else(|e| fail(&e));
                if (nx, ny) != (f.nx, f.ny) {
                    fail("the case and the field have different sizes");
                }
                solid
            });
            let (w, h, rgb) = render::pixels(&f, &quantity, solid.as_deref(), scale);
            std::fs::write(&args[2], png::encode(w, h, &rgb)).unwrap_or_else(|e| fail(&format!("{}: {e}", args[2])));
        }
        _ => fail("usage: fieldtool stats FIELD | diff A B [--tolerance T] | png FIELD OUT.png [--quantity speed|vorticity] [--case CASE] [--scale N]"),
    }
}
