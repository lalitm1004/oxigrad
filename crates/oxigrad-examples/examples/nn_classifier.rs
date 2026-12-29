//! Trains a small MLP to classify points into three concentric regions and
//! writes an animated GIF of the evolving decision boundaries.
//!
//! Points are drawn in the square `[-RANGE, RANGE]^2` and labeled by distance
//! from the origin: inside the inner circle (class 0), the annulus between the
//! two circles (class 1), or the exterior (class 2). A 2-16-16-3 MLP with tanh
//! activations learns these boundaries. A frame is rendered at regular
//! intervals (via `no_grad`, so it does not pollute the training graph) and
//! combined into `decision_boundaries.gif` with plotters.

use std::path::Path;

use plotters::prelude::*;
use plotters::style::ShapeStyle;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use oxigrad_core::autograd::no_grad;
use oxigrad_core::backend::cpu::CpuSequential;
use oxigrad_core::nn::{Linear, Module, Sequential, Tanh};
use oxigrad_core::optim::Sgd;
use oxigrad_core::tensor::Tensor;

/// Half-width of the plotted/rendered square.
const RANGE: f64 = 2.0;
/// Radii of the two concentric circles that define the classes.
const R1: f64 = 0.7;
const R2: f64 = 1.4;
/// Number of training points.
const N: usize = 300;
/// Grid resolution (cells per side) for the boundary fill.
const GRID: usize = 80;
/// Number of frames in the GIF.
const FRAMES: usize = 20;
/// Total training epochs.
const EPOCHS: usize = 5000;
/// Image size in pixels (square).
const SIZE: u32 = 600;
/// Per-frame GIF delay in milliseconds.
const FRAME_DELAY_MS: u32 = 100;
/// How long to hold the first and last frames, in milliseconds.
const PAUSE_MS: u32 = 2000;

/// Pastel region fill colors and their darker dot counterparts.
const REGION: [RGBColor; 3] = [
    RGBColor(0xF5, 0xC6, 0xC6),
    RGBColor(0xC6, 0xE3, 0xC6),
    RGBColor(0xC6, 0xD0, 0xF0),
];
const DOT: [RGBColor; 3] = [
    RGBColor(0xC0, 0x30, 0x30),
    RGBColor(0x20, 0x80, 0x20),
    RGBColor(0x20, 0x40, 0xC0),
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut rng = StdRng::seed_from_u64(7);

    // --- Data -------------------------------------------------------------
    let mut coords = Vec::with_capacity(N * 2);
    let mut labels = Vec::with_capacity(N);
    for _ in 0..N {
        let x = rng.gen_range(-RANGE..RANGE);
        let y = rng.gen_range(-RANGE..RANGE);
        coords.push(x);
        coords.push(y);
        let r = (x * x + y * y).sqrt();
        labels.push(if r < R1 {
            0
        } else if r < R2 {
            1
        } else {
            2
        });
    }
    let x_t = Tensor::<f64, CpuSequential>::new(&coords, &[N, 2], ()).unwrap();
    let mut one_hot = vec![0.0; N * 3];
    for (i, &l) in labels.iter().enumerate() {
        one_hot[i * 3 + l] = 1.0;
    }
    let y_t = Tensor::<f64, CpuSequential>::new(&one_hot, &[N, 3], ()).unwrap();

    // --- Model -------------------------------------------------------------
    let mut model = Sequential::<f64, CpuSequential>::new()
        .push(Linear::new(2, 16, (), &mut rng).unwrap())
        .push(Tanh)
        .push(Linear::new(16, 16, (), &mut rng).unwrap())
        .push(Tanh)
        .push(Linear::new(16, 3, (), &mut rng).unwrap());

    let sgd = Sgd::<f64>::new(0.05);
    let frame_every = EPOCHS / FRAMES;

    // --- GIF backend -------------------------------------------------------
    let plot_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/plots");
    std::fs::create_dir_all(&plot_dir)?;
    let gif_path = plot_dir.join("decision_boundaries.gif");
    let root = BitMapBackend::gif(&gif_path, (SIZE, SIZE), FRAME_DELAY_MS)?.into_drawing_area();

    let grid_coords = {
        let step = 2.0 * RANGE / GRID as f64;
        let mut v = Vec::with_capacity(GRID * GRID * 2);
        for iy in 0..GRID {
            for ix in 0..GRID {
                v.push(-RANGE + ix as f64 * step);
                v.push(-RANGE + iy as f64 * step);
            }
        }
        Tensor::<f64, CpuSequential>::new(&v, &[GRID * GRID, 2], ()).unwrap()
    };

    // --- Train + render -----------------------------------------------------
    for epoch in 0..EPOCHS {
        let logits = model.forward(&x_t).unwrap();
        let loss = logits.cross_entropy(&y_t).unwrap();
        loss.backward().unwrap();
        {
            let mut params = model.parameters_mut();
            sgd.step(&mut params).unwrap();
        }

        if epoch % frame_every == 0 || epoch == EPOCHS - 1 {
            let loss_v = loss.item().unwrap();
            render(&root, &model, &grid_coords, &coords, &labels, epoch, loss_v)?;
            // Hold the first and last frames for a visible pause.
            let repeats = if epoch == 0 || epoch == EPOCHS - 1 {
                (PAUSE_MS / FRAME_DELAY_MS) as usize
            } else {
                1
            };
            for _ in 0..repeats {
                root.present()?;
            }
            println!("epoch {epoch:>4}: loss = {loss_v:.4}");
        }
    }

    println!("wrote {}", gif_path.display());
    Ok(())
}

/// Draws one frame: boundary fill, target circles, training dots, axes, and a
/// frame counter.
fn render(
    root: &DrawingArea<BitMapBackend, plotters::coord::Shift>,
    model: &Sequential<f64, CpuSequential>,
    grid_coords: &Tensor<f64, CpuSequential>,
    train_coords: &[f64],
    labels: &[usize],
    epoch: usize,
    loss: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    root.fill(&WHITE)?;

    let mut chart = ChartBuilder::on(root)
        .margin(12)
        .x_label_area_size(28)
        .y_label_area_size(28)
        .build_cartesian_2d(-RANGE..RANGE, -RANGE..RANGE)?;
    chart.configure_mesh().draw()?;

    let plotting = chart.plotting_area();
    let (px_range, _) = plotting.get_pixel_range();
    let px_per_unit = (px_range.end - px_range.start) as f64 / (2.0 * RANGE);

    // Decision boundary: fill each grid cell with the predicted class color.
    let logits = no_grad(|| model.forward(grid_coords)).unwrap().to_vec();
    let step = 2.0 * RANGE / GRID as f64;
    let mut cells = Vec::with_capacity(GRID * GRID);
    for iy in 0..GRID {
        for ix in 0..GRID {
            let x0 = -RANGE + ix as f64 * step;
            let y0 = -RANGE + iy as f64 * step;
            let cls = argmax(&logits[(iy * GRID + ix) * 3..(iy * GRID + ix) * 3 + 3]);
            cells.push(Rectangle::new(
                [(x0, y0), (x0 + step, y0 + step)],
                filled(REGION[cls]),
            ));
        }
    }
    chart.draw_series(cells)?;

    // Target circles.
    let outline = ShapeStyle {
        color: BLACK.to_rgba(),
        filled: false,
        stroke_width: 2,
    };
    chart.draw_series(std::iter::once(Circle::new(
        (0.0, 0.0),
        (R1 * px_per_unit) as i32,
        outline,
    )))?;
    chart.draw_series(std::iter::once(Circle::new(
        (0.0, 0.0),
        (R2 * px_per_unit) as i32,
        outline,
    )))?;

    // Training dots.
    let dots = labels.iter().enumerate().map(|(i, &l)| {
        Circle::new(
            (train_coords[i * 2], train_coords[i * 2 + 1]),
            2,
            filled(DOT[l]),
        )
    });
    chart.draw_series(dots)?;

    // Frame counter in the top-right corner.
    root.draw(&Text::new(
        format!("epoch {epoch} | loss {loss:.4}"),
        (SIZE as i32 - 200, 8),
        ("sans-serif", 18).into_font().color(&BLACK),
    ))?;

    Ok(())
}

/// Index of the largest of three values.
fn argmax(v: &[f64]) -> usize {
    let (mut best, mut best_i) = (v[0], 0);
    for (i, &x) in v.iter().enumerate().skip(1) {
        if x > best {
            best = x;
            best_i = i;
        }
    }
    best_i
}

/// A filled [`ShapeStyle`].
fn filled(c: RGBColor) -> ShapeStyle {
    ShapeStyle {
        color: c.to_rgba(),
        filled: true,
        stroke_width: 1,
    }
}
