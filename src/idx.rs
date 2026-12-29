//! The file format of MNIST.

use std::{error::Error, fs};

use crate::{DIGITS, PIXELS, SIDE};

pub struct Dataset {
    images: Vec<u8>,
    pub labels: Vec<u8>,
}

impl Dataset {
    pub fn read(images: &str, labels: &str) -> Result<Self, Box<dyn Error>> {
        Self::new(read(images, &[SIDE, SIDE])?, read(labels, &[])?)
    }

    pub fn new(images: Vec<u8>, labels: Vec<u8>) -> Result<Self, Box<dyn Error>> {
        let set = Self { images, labels };
        let (images, labels) = (set.images().len(), set.labels.len());
        if images != labels || images == 0 {
            return Err(format!("{images} images but {labels} labels").into());
        }
        if let Some(label) = set.labels.iter().find(|&&label| usize::from(label) >= DIGITS) {
            return Err(format!("label {label} is not a digit").into());
        }
        Ok(set)
    }

    pub fn images(&self) -> &[[u8; PIXELS]] {
        self.images.as_chunks().0
    }
}

/// Reads an uncompressed IDX file of bytes whose items have the shape `item`.
fn read(path: &str, item: &[usize]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut data = fs::read(path).map_err(|error| format!("{path}: {error}"))?;
    if data.starts_with(&[0x1f, 0x8b]) {
        return Err(format!("{path}: compressed, run gunzip on it first").into());
    }
    let header = 4 * (2 + item.len());
    if data.len() < header || data[..4] != [0, 0, 8, 1 + item.len() as u8] {
        return Err(format!("{path}: not an IDX file of the expected shape").into());
    }
    let sizes: Vec<usize> = data[4..header]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&size| u32::from_be_bytes(size) as usize)
        .collect();
    if sizes[1..] != *item || data.len() - header != sizes.iter().product::<usize>() {
        return Err(format!("{path}: unexpected size {sizes:?}").into());
    }
    Ok(data.split_off(header))
}
