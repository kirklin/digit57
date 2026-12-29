//! The 154-byte NumPy MNIST classifier, in Rust without dependencies.
//!
//! ```python
//! from numpy import*
//! d=gradient
//! p=argmin([*b"+0GZe1h..."]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
//! ```

mod classifier;
pub mod idx;
pub mod ink;
pub mod search;
#[cfg(target_family = "wasm")]
mod wasm;

pub use classifier::*;

/// The key of the original, right for 94.55% of the training set and 95.11% of the test set.
pub const KEY: &[u8; FEATURES] = b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P";
