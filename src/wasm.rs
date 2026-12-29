//! What the web page calls. There is one thread, and each call of `recognize` overwrites the
//! output of the previous one.

use std::cell::RefCell;

use crate::{Classifier, DIGITS, FEATURES, FOUND_KEY, PIXELS, ink};

/// Dividing the scores by this gives the smallest cross-entropy on the training set, so of the
/// digits that are given a chance of 90% about nine in ten are right.
const TEMPERATURE: f64 = 6.31e20;

#[repr(C)]
struct Output {
    image: [u8; PIXELS],
    chances: [f32; DIGITS],
    evidence: [f32; FEATURES],
}

struct Recognizer {
    classifier: Classifier,
    points: Vec<[f32; 2]>,
    output: Box<Output>,
}

thread_local! {
    static RECOGNIZER: RefCell<Recognizer> = RefCell::new(Recognizer {
        classifier: Classifier::new(FOUND_KEY),
        points: Vec::new(),
        output: Box::new(Output {
            image: [0; PIXELS],
            chances: [0.0; DIGITS],
            evidence: [0.0; FEATURES],
        }),
    });
}

/// Makes room for so many points and returns where to write them, as pairs of `f32`. See
/// [`ink::draw`] for what they mean.
#[unsafe(no_mangle)]
extern "C" fn points(count: usize) -> *mut [f32; 2] {
    RECOGNIZER.with_borrow_mut(|recognizer| {
        recognizer.points.clear();
        recognizer.points.resize(count, [f32::NAN; 2]);
        recognizer.points.as_mut_ptr()
    })
}

/// Returns the image of the points, 784 `u8`, the chances of the digits, 10 `f32`, and what each
/// feature says for the likeliest digit, 57 `f32`.
#[unsafe(no_mangle)]
extern "C" fn recognize() -> *const Output {
    RECOGNIZER.with_borrow_mut(|Recognizer { classifier, points, output }| {
        output.image = ink::draw(points);
        let scores = classifier.scores(&output.image);
        let digit = classifier.classify(&output.image);
        let lowest = scores[digit];
        let odds = scores.map(|score| ((lowest - score) / TEMPERATURE).exp());
        let sum: f64 = odds.iter().sum();
        output.chances = odds.map(|odds| (odds / sum) as f32);
        output.evidence = classifier
            .evidence(&output.image, digit)
            .map(|evidence| (evidence / TEMPERATURE) as f32);
        &raw const **output
    })
}
