//! `p=argmin([*b"..."]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])`, one function each:
//!
//! 1. [`stroke_maps`]: `X*d(d(X))`, the image times its second derivatives.
//! 2. [`Classifier::features`]: `irfftn(..).T[:,:3].flat[:57]`, the 57 lowest frequencies.
//! 3. [`Classifier::scores`]: a 10 x 57 linear layer whose weights are `byte ** (11 + digit)`
//!    with the overflow of `i64`. The smallest score wins.

use std::f64::consts::TAU;

pub const SIDE: usize = 28;
pub const PIXELS: usize = SIDE * SIDE;
pub const FEATURES: usize = 57;
pub const DIGITS: usize = 10;

/// One byte per feature, all that is trained: what `search` finds with the seed 1. It is right
/// for 94.13% of the training set and 94.08% of the test set.
pub const FOUND_KEY: &[u8; FEATURES] =
    b"GGG4:chE-9Umra./_Jh&J^LLSxqdf]sgk|#pEfO;0zES3G)R.Tl]HougP";

/// `d(d(X))` has 3 axes of differentiation (gradient component, y, x) for each of the 2
/// components of the first gradient (y, x).
const MAPS: usize = 3 * 2;
const INPUTS: usize = MAPS * PIXELS;

/// Length of the last axis after `irfftn`: 28 bins are taken as half of a spectrum of 54.
const PERIOD_X: usize = 2 * (SIDE - 1);

/// The weight of one feature for one digit: a power that overflows on purpose, so that each
/// byte unfolds into 10 pseudo-random numbers.
pub fn weight(byte: u8, digit: usize) -> i64 {
    i64::from(byte).wrapping_pow(11 + digit as u32)
}

/// `numpy.gradient` along one axis of 28: central differences, one-sided at both ends.
fn derivative(image: &[f64], stride: usize) -> Vec<f64> {
    (0..PIXELS)
        .map(|i| match i / stride % SIDE {
            0 => image[i + stride] - image[i],
            p if p == SIDE - 1 => image[i] - image[i - stride],
            _ => (image[i + stride] - image[i - stride]) / 2.0,
        })
        .collect()
}

/// `X*d(d(X))`, flattened in the order (axis, component, y, x).
pub fn stroke_maps(image: &[u8; PIXELS]) -> Vec<f64> {
    let image = image.map(f64::from);
    let dy = derivative(&image, SIDE);
    let dx = derivative(&image, 1);

    // The gradient of the pair (dy, dx) along its own axis of length 2: the same twice.
    let across: Vec<f64> = dx.iter().zip(&dy).map(|(x, y)| x - y).collect();
    let maps: [Vec<f64>; MAPS] = [
        across.clone(),
        across,
        derivative(&dy, SIDE),
        derivative(&dx, SIDE),
        derivative(&dy, 1),
        derivative(&dx, 1),
    ];
    maps.iter()
        .flat_map(|map| map.iter().zip(&image).map(|(d, x)| d * x))
        .collect()
}

pub struct Classifier {
    /// 57 rows of cosines, the part of `irfftn` that survives the slicing.
    basis: Vec<f64>,
    weights: [[f64; FEATURES]; DIGITS],
}

impl Classifier {
    pub fn new(key: &[u8; FEATURES]) -> Self {
        Self {
            basis: (0..FEATURES).flat_map(basis_row).collect(),
            weights: std::array::from_fn(|digit| {
                std::array::from_fn(|i| weight(key[i], digit) as f64)
            }),
        }
    }

    pub fn features(&self, image: &[u8; PIXELS]) -> [f64; FEATURES] {
        let maps = stroke_maps(image);
        std::array::from_fn(|i| dot(&self.basis[i * INPUTS..][..INPUTS], &maps))
    }

    pub fn scores(&self, image: &[u8; PIXELS]) -> [f64; DIGITS] {
        let features = self.features(image);
        std::array::from_fn(|digit| dot(&self.weights[digit], &features))
    }

    pub fn classify(&self, image: &[u8; PIXELS]) -> usize {
        let scores = self.scores(image);
        (0..DIGITS)
            .min_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap()
    }

    /// What each feature says for a digit: how far its part of the score of this digit lies
    /// below its part of the mean score.
    pub fn evidence(&self, image: &[u8; PIXELS], digit: usize) -> [f64; FEATURES] {
        let features = self.features(image);
        std::array::from_fn(|i| {
            let mean = self.weights.iter().map(|row| row[i]).sum::<f64>() / DIGITS as f64;
            (mean - self.weights[digit][i]) * features[i]
        })
    }
}

/// Feature `i` as a pattern over the stroke maps.
///
/// The input of `irfftn` is real, so every output is a plain sum of cosines and no FFT is
/// needed. `.T` reverses the axes, which makes `i` count in the order (x, y, component, axis)
/// with sizes (54, 3, 2, 3).
fn basis_row(i: usize) -> impl Iterator<Item = f64> {
    let (fx, fy, fc, fa) = (i / 18, i / 6 % 3, i / 3 % 2, i % 3);
    let scale = 1.0 / (3 * 2 * SIDE * PERIOD_X) as f64;

    (0..INPUTS).map(move |k| {
        let (axis, component) = (k / PIXELS / 2, k / PIXELS % 2);
        let (y, x) = (k / SIDE % SIDE, k % SIDE);
        let turns = (axis * fa) as f64 / 3.0
            + (component * fc) as f64 / 2.0
            + (y * fy) as f64 / SIDE as f64
            + (x * fx) as f64 / PERIOD_X as f64;
        // Every bin but the first and the last also stands for its mirror image.
        let mirror = if x == 0 || x == SIDE - 1 { 1.0 } else { 2.0 };
        scale * mirror * (TAU * turns).cos()
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
