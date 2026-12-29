//! Trains a small MLP to classify points into three concentric regions and
//! writes an animated GIF of the evolving decision boundaries.
//!
//! Points are drawn in the square `[-RANGE, RANGE]^2` and labeled by distance
//! from the origin: inside the inner circle (class 0), the annulus between the
//! two circles (class 1), or the exterior (class 2). A 2-16-16-3 MLP with tanh
//! activations learns these boundaries. A frame is rendered at regular
//! intervals (via `no_grad`, so it does not pollute the training graph) and
//! combined into `decision_boundaries.gif`.

use std::borrow::Cow;
use std::fs::File;

use gif::{Encoder, Frame, Repeat};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use oxigrad_core::autograd::no_grad;
use oxigrad_core::backend::cpu::Cpu;
use oxigrad_core::nn::{Linear, Module, Sequential, Tanh};
use oxigrad_core::optim::Sgd;
use oxigrad_core::tensor::Tensor;

/// Half-width of the plotted/rendered square.
const RANGE: f64 = 2.0;
/// Radii of the two concentric circles.
const R1: f64 = 0.7;
const R2: f64 = 1.4;
/// Number of training points.
const N: usize = 300;
/// Grid resolution (pixels per side) for the boundary plot.
const GRID: usize = 100;
/// Number of frames in the GIF.
const FRAMES: usize = 20;
/// Total training epochs.
const EPOCHS: usize = 400;

/// Global GIF palette: the three region colors followed by three brighter dot
/// colors, each as RGBA.
const PALETTE: [u8; 24] = [
    0xE0, 0x54, 0x54, 0xFF, // region 0
    0x4F, 0x8A, 0x4F, 0xFF, // region 1
    0x54, 0x6F, 0xE0, 0xFF, // region 2
    0xFF, 0x80, 0x80, 0xFF, // dot 0
    0x80, 0xFF, 0x80, 0xFF, // dot 1
    0x80, 0x80, 0xFF, 0xFF, // dot 2
];

fn main() {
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
    let x_t = Tensor::<f64, Cpu>::new(&coords, &[N, 2], ()).unwrap();
    let mut one_hot = vec![0.0; N * 3];
    for (i, &l) in labels.iter().enumerate() {
        one_hot[i * 3 + l] = 1.0;
    }
    let y_t = Tensor::<f64, Cpu>::new(&one_hot, &[N, 3], ()).unwrap();

    // --- Model -------------------------------------------------------------
    let mut model = Sequential::<f64, Cpu>::new()
        .push(Linear::new(2, 16, (), &mut rng).unwrap())
        .push(Tanh)
        .push(Linear::new(16, 16, (), &mut rng).unwrap())
        .push(Tanh)
        .push(Linear::new(16, 3, (), &mut rng).unwrap());

    let sgd = Sgd::<f64>::new(0.05);
    let frame_every = EPOCHS / FRAMES;
    let mut frames: Vec<Vec<u8>> = Vec::new();

    // --- Train -------------------------------------------------------------
    for epoch in 0..EPOCHS {
        let logits = model.forward(&x_t).unwrap();
        let loss = logits.cross_entropy(&y_t).unwrap();
        loss.backward().unwrap();
        {
            let mut params = model.parameters_mut();
            sgd.step(&mut params).unwrap();
        }

        if epoch % frame_every == 0 || epoch == EPOCHS - 1 {
            frames.push(render(&model, &coords, &labels));
            println!(
                "epoch {epoch:>4}: loss = {:.4}   accuracy = {:.1}%",
                loss.item().unwrap(),
                100.0 * accuracy(&model, &x_t, &labels)
            );
            use std::io::Write;
            let _ = std::io::stdout().flush();
        }
    }

    // --- GIF ---------------------------------------------------------------
    write_gif("decision_boundaries.gif", &frames, GRID as u16, GRID as u16).unwrap();
    println!("wrote decision_boundaries.gif ({} frames)", frames.len());
}

/// Fraction of training points correctly classified by the model.
fn accuracy(model: &Sequential<f64, Cpu>, x_t: &Tensor<f64, Cpu>, labels: &[usize]) -> f64 {
    let logits = no_grad(|| model.forward(x_t)).unwrap().to_vec();
    let n = labels.len();
    let mut correct = 0;
    for (i, &l) in labels.iter().enumerate() {
        if argmax(&logits[i * 3..i * 3 + 3]) == l {
            correct += 1;
        }
    }
    correct as f64 / n as f64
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

/// Renders the decision boundary as a palette-index buffer (one byte per
/// pixel), with training dots overlaid as brighter palette entries.
fn render(model: &Sequential<f64, Cpu>, train_coords: &[f64], labels: &[usize]) -> Vec<u8> {
    let step = 2.0 * RANGE / GRID as f64;
    let mut grid_coords = Vec::with_capacity(GRID * GRID * 2);
    for iy in 0..GRID {
        for ix in 0..GRID {
            grid_coords.push(-RANGE + ix as f64 * step);
            grid_coords.push(-RANGE + iy as f64 * step);
        }
    }
    let pts = Tensor::<f64, Cpu>::new(&grid_coords, &[GRID * GRID, 2], ()).unwrap();
    let logits = no_grad(|| model.forward(&pts)).unwrap().to_vec();

    let mut idx = vec![0u8; GRID * GRID];
    for i in 0..GRID * GRID {
        idx[i] = argmax(&logits[i * 3..i * 3 + 3]) as u8;
    }

    // Overlay training points as bright 2x2 dots (palette entries 3..=5).
    for i in 0..labels.len() {
        let px =
            ((train_coords[i * 2] + RANGE) / (2.0 * RANGE) * (GRID - 1) as f64).round() as usize;
        let py = ((train_coords[i * 2 + 1] + RANGE) / (2.0 * RANGE) * (GRID - 1) as f64).round()
            as usize;
        for dy in 0..2 {
            for dx in 0..2 {
                let (xx, yy) = (px + dx, py + dy);
                if xx < GRID && yy < GRID {
                    idx[yy * GRID + xx] = 3 + labels[i] as u8;
                }
            }
        }
    }

    idx
}

/// Encodes `frames` (each a flat palette-index buffer) as a looping GIF.
fn write_gif(
    path: &str,
    frames: &[Vec<u8>],
    width: u16,
    height: u16,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut file = File::create(path)?;
    let mut encoder = Encoder::new(&mut file, width, height, &PALETTE)?;
    encoder.set_repeat(Repeat::Infinite)?;
    for f in frames {
        let frame = Frame {
            width,
            height,
            buffer: Cow::Borrowed(f.as_slice()),
            delay: 12,
            ..Default::default()
        };
        encoder.write_frame(&frame)?;
    }
    Ok(())
}
