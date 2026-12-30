//! Trains a small MLP to classify points into three concentric regions and
//! writes an animated WebP of the evolving decision boundaries.
//!
//! Points are drawn in the square `[-RANGE, RANGE]^2` and labeled by distance
//! from the origin: inside the inner circle (class 0), the annulus between the
//! two circles (class 1), or the exterior (class 2). A 2-16-16-3 MLP with tanh
//! activations learns these boundaries. Every `EPOCHS_PER_FRAME` epochs the
//! decision boundary is snapshotted (via `no_grad`, so it does not pollute the
//! training graph) and accumulated; after training the snapshots are rendered
//! with plotters and encoded into `decision_boundaries.webp`.

use std::path::Path;

use plotters::prelude::*;
use plotters::style::ShapeStyle;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use webp::{AnimEncoder, AnimFrame, WebPConfig};

use oxigrad_core::autograd::no_grad;
use oxigrad_core::backend::cpu::{CpuParallel, CpuSequential};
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
/// Draw one training dot every `DOT_STRIDE` points (1 = all of them).
const DOT_STRIDE: usize = 1;
/// Grid resolution (cells per side) for the boundary fill.
const GRID: usize = 80;
/// Total training epochs.
const EPOCHS: usize = 5000;
/// Training epochs between successive frames.
const EPOCHS_PER_FRAME: usize = 10;
/// Image size in pixels (square).
const SIZE: u32 = 600;
/// Per-frame delay in milliseconds.
const FRAME_DELAY_MS: u32 = 100;
/// How long to hold the first and last frames, in milliseconds.
const HOLD_MS: u32 = 2000;
/// WebP lossy quality (0-100).
const WEBP_QUALITY: f32 = 90.0;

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

/// A captured snapshot of the model's decision boundary at one epoch.
struct Frame {
    epoch: usize,
    loss: f64,
    /// Predicted class (0..3) for each grid cell, row-major.
    grid_classes: Vec<usize>,
}

type Backend = CpuSequential;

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
    let x_t = Tensor::<f64, Backend>::new(&coords, &[N, 2], ()).unwrap();
    let mut one_hot = vec![0.0; N * 3];
    for (i, &l) in labels.iter().enumerate() {
        one_hot[i * 3 + l] = 1.0;
    }
    let y_t = Tensor::<f64, Backend>::new(&one_hot, &[N, 3], ()).unwrap();

    // --- Model -------------------------------------------------------------
    let mut model = Sequential::<f64, Backend>::new()
        .push(Linear::new(2, 64, (), &mut rng).unwrap())
        .push(Tanh)
        .push(Linear::new(64, 64, (), &mut rng).unwrap())
        .push(Tanh)
        .push(Linear::new(64, 3, (), &mut rng).unwrap());

    let sgd = Sgd::<f64>::new(0.05);

    let grid_coords = {
        let step = 2.0 * RANGE / GRID as f64;
        let mut v = Vec::with_capacity(GRID * GRID * 2);
        for iy in 0..GRID {
            for ix in 0..GRID {
                v.push(-RANGE + ix as f64 * step);
                v.push(-RANGE + iy as f64 * step);
            }
        }
        Tensor::<f64, Backend>::new(&v, &[GRID * GRID, 2], ()).unwrap()
    };

    // --- Train, snapshotting the boundary every EPOCHS_PER_FRAME epochs -----
    let mut frames = Vec::new();
    for epoch in 0..EPOCHS {
        let logits = model.forward(&x_t).unwrap();
        let loss = logits.cross_entropy(&y_t).unwrap();
        loss.backward().unwrap();
        {
            let mut params = model.parameters_mut();
            sgd.step(&mut params).unwrap();
        }

        if epoch % EPOCHS_PER_FRAME == 0 || epoch == EPOCHS - 1 {
            let loss_v = loss.item().unwrap();
            let grid_classes = snapshot_grid(&model, &grid_coords);
            frames.push(Frame {
                epoch,
                loss: loss_v,
                grid_classes,
            });
            println!("epoch {epoch:>4}: loss = {loss_v:.4}");
        }
    }

    // --- Render every snapshot into an animated WebP ------------------------
    let plot_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/plots");
    std::fs::create_dir_all(&plot_dir)?;
    let webp_path = plot_dir.join("decision_boundaries.webp");

    // First pass: draw each snapshot into an in-memory RGB buffer.
    let mut buffers = Vec::with_capacity(frames.len());
    for frame in &frames {
        let mut buf = vec![0u8; (SIZE * SIZE * 3) as usize];
        {
            let root = BitMapBackend::with_buffer(&mut buf, (SIZE, SIZE)).into_drawing_area();
            render(
                &root,
                &frame.grid_classes,
                &coords,
                &labels,
                frame.epoch,
                frame.loss,
            )?;
        }
        buffers.push(buf);
    }

    // Second pass: assemble the buffers into an animated WebP.
    let mut config = WebPConfig::new().unwrap();
    config.quality = WEBP_QUALITY;
    let mut encoder = AnimEncoder::new(SIZE, SIZE, &config);
    encoder.set_loop_count(0); // loop forever
    let last = frames.len() - 1;
    let mut timestamp_ms = 0i32;
    for (i, buf) in buffers.iter().enumerate() {
        // Hold the first and last frames for a visible pause.
        let repeats = if i == 0 || i == last {
            (HOLD_MS / FRAME_DELAY_MS) as usize
        } else {
            1
        };
        for _ in 0..repeats {
            encoder.add_frame(AnimFrame::from_rgb(buf, SIZE, SIZE, timestamp_ms));
            timestamp_ms += FRAME_DELAY_MS as i32;
        }
    }

    let webp = encoder.encode();
    std::fs::write(&webp_path, &*webp)?;
    println!("wrote {} ({} frames)", webp_path.display(), frames.len());
    Ok(())
}

/// Draws one frame: boundary fill, target circles, training dots, axes, and a
/// frame counter.
fn render(
    root: &DrawingArea<BitMapBackend, plotters::coord::Shift>,
    grid_classes: &[usize],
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
    let step = 2.0 * RANGE / GRID as f64;
    let mut cells = Vec::with_capacity(GRID * GRID);
    for iy in 0..GRID {
        for ix in 0..GRID {
            let x0 = -RANGE + ix as f64 * step;
            let y0 = -RANGE + iy as f64 * step;
            let cls = grid_classes[iy * GRID + ix];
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

    // Training dots (one every `DOT_STRIDE` points).
    let dots = labels
        .iter()
        .enumerate()
        .step_by(DOT_STRIDE)
        .map(|(i, &l)| {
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

/// Computes the predicted class (0..3) of every grid cell under `no_grad`.
fn snapshot_grid(
    model: &Sequential<f64, Backend>,
    grid_coords: &Tensor<f64, Backend>,
) -> Vec<usize> {
    let logits = no_grad(|| model.forward(grid_coords)).unwrap().to_vec();
    (0..GRID * GRID)
        .map(|i| argmax(&logits[i * 3..i * 3 + 3]))
        .collect()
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
