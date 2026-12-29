//! Turns pen strokes into an image like those of MNIST.
//!
//! MNIST scaled every digit to a box of 20 x 20 and moved its center of mass to the center of
//! the 28 x 28 image. The strokes are scaled before they are drawn, so the pen is as wide as
//! that of MNIST no matter how large somebody writes.

use crate::{PIXELS, SIDE};

/// The longest side of a digit, the width of the pen included.
const BOX: f32 = 20.0;
/// The median width of the strokes in the training set.
const PEN: f32 = 2.4;
/// The mean center of mass in the training set, where pixel `i` is at `i`.
const CENTER: f32 = 14.0;
/// Writing smaller than this is not scaled up any further, so that a dot remains a dot.
const SMALLEST: f32 = 0.1;

type Point = [f32; 2];

/// Draws the points, x and y in units of the side of the writing area. A point that is not a
/// number separates two strokes.
pub fn draw(points: &[Point]) -> [u8; PIXELS] {
    let written = |point: &&Point| point.iter().all(|value| value.is_finite());
    let (mut low, mut high) = ([f32::MAX; 2], [f32::MIN; 2]);
    for point in points.iter().filter(written) {
        for axis in 0..2 {
            low[axis] = low[axis].min(point[axis]);
            high[axis] = high[axis].max(point[axis]);
        }
    }
    if low[0] > high[0] {
        return [0; PIXELS];
    }

    let size = (high[0] - low[0]).max(high[1] - low[1]).max(SMALLEST);
    let scale = (BOX - PEN) / size;
    let place = |point: &Point| -> Point {
        std::array::from_fn(|axis| {
            (point[axis] - (low[axis] + high[axis]) / 2.0) * scale + CENTER
        })
    };
    let lines: Vec<(Point, Point)> = (0..points.len())
        .filter(|&i| written(&&points[i]))
        .map(|i| {
            let from = i.checked_sub(1).map(|i| &points[i]).filter(written);
            (place(from.unwrap_or(&points[i])), place(&points[i]))
        })
        .collect();

    let mass = center_of_mass(&stroke(&lines, [0.0; 2]));
    stroke(&lines, mass.map(|mass| CENTER - mass))
}

fn stroke(lines: &[(Point, Point)], shift: Point) -> [u8; PIXELS] {
    std::array::from_fn(|i| {
        let pixel = [(i % SIDE) as f32 - shift[0], (i / SIDE) as f32 - shift[1]];
        let distance =
            lines.iter().map(|line| distance(pixel, line)).fold(f32::MAX, f32::min);
        // The edge of the pen fades out over one pixel.
        ((PEN / 2.0 + 0.5 - distance).clamp(0.0, 1.0) * 255.0).round() as u8
    })
}

fn distance([x, y]: Point, &([ax, ay], [bx, by]): &(Point, Point)) -> f32 {
    let (dx, dy) = (bx - ax, by - ay);
    let length = dx * dx + dy * dy;
    let along = if length > 0.0 {
        (((x - ax) * dx + (y - ay) * dy) / length).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (x - ax - along * dx).hypot(y - ay - along * dy)
}

fn center_of_mass(image: &[u8; PIXELS]) -> Point {
    let (mut sum, mut mass) = ([0.0; 2], 0.0);
    for (i, &ink) in image.iter().enumerate() {
        let ink = f32::from(ink);
        sum[0] += ink * (i % SIDE) as f32;
        sum[1] += ink * (i / SIDE) as f32;
        mass += ink;
    }
    sum.map(|sum| sum / mass)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Classifier, FOUND_KEY};

    const BREAK: Point = [f32::NAN; 2];

    fn arc(center: Point, radius: Point, from: f32, to: f32) -> Vec<Point> {
        let angle = |i: i32| (from + (to - from) * i as f32 / 24.0).to_radians();
        (0..=24)
            .map(angle)
            .map(|a| [center[0] + radius[0] * a.cos(), center[1] - radius[1] * a.sin()])
            .collect()
    }

    /// The digits as somebody would write them.
    fn digits() -> [Vec<Point>; 10] {
        [
            arc([0.5, 0.5], [0.2, 0.3], 90.0, 450.0),
            vec![[0.52, 0.2], [0.48, 0.8]],
            [arc([0.48, 0.36], [0.17, 0.16], 160.0, -40.0), vec![[0.3, 0.8], [0.7, 0.8]]].concat(),
            [
                arc([0.47, 0.35], [0.17, 0.15], 140.0, -90.0),
                arc([0.47, 0.65], [0.2, 0.15], 90.0, -140.0),
            ]
            .concat(),
            vec![[0.35, 0.2], [0.3, 0.55], [0.7, 0.55], BREAK, [0.62, 0.2], [0.58, 0.85]],
            [
                vec![[0.68, 0.2], [0.38, 0.2], [0.34, 0.45]],
                arc([0.47, 0.6], [0.2, 0.18], 110.0, -140.0),
            ]
            .concat(),
            [
                vec![[0.6, 0.18], [0.42, 0.4], [0.34, 0.65]],
                arc([0.5, 0.66], [0.16, 0.15], 180.0, 540.0),
            ]
            .concat(),
            vec![[0.3, 0.22], [0.7, 0.22], [0.45, 0.8]],
            [
                arc([0.5, 0.35], [0.14, 0.15], 270.0, 630.0),
                arc([0.5, 0.66], [0.17, 0.16], 90.0, 450.0),
            ]
            .concat(),
            [arc([0.48, 0.36], [0.15, 0.15], 0.0, 360.0), vec![[0.63, 0.36], [0.58, 0.82]]].concat(),
        ]
    }

    fn extent(image: &[u8; PIXELS], along: impl Fn(usize) -> usize) -> usize {
        let inked = || (0..PIXELS).filter(|&i| image[i] > 127).map(&along);
        inked().max().unwrap() - inked().min().unwrap() + 1
    }

    #[test]
    fn digits_are_framed_like_those_of_mnist() {
        for (digit, points) in digits().iter().enumerate() {
            let image = draw(points);
            let longest = extent(&image, |i| i % SIDE).max(extent(&image, |i| i / SIDE));
            assert!((19..=21).contains(&longest), "{digit} is {longest} pixels long");
            for center in center_of_mass(&image) {
                assert!((center - CENTER).abs() < 0.1, "{digit} is centered at {center}");
            }
        }
    }

    #[test]
    fn size_and_place_do_not_matter() {
        for points in digits() {
            let moved: Vec<Point> = points.iter().map(|&[x, y]| [x * 0.4 + 0.5, y * 0.4]).collect();
            let near = |(a, b): (&u8, &u8)| a.abs_diff(*b) <= 1;
            assert!(draw(&points).iter().zip(&draw(&moved)).all(near));
        }
    }

    #[test]
    fn written_digits_are_recognized() {
        let classifier = Classifier::new(FOUND_KEY);
        let recognized = digits().map(|points| classifier.classify(&draw(&points)));
        assert_eq!(recognized, std::array::from_fn(|digit| digit));
    }

    #[test]
    fn little_ink_is_no_problem() {
        assert_eq!(draw(&[]), [0; PIXELS]);
        assert_eq!(draw(&[BREAK]), [0; PIXELS]);
        let dot = draw(&[[0.9, 0.1]]);
        assert_eq!((extent(&dot, |i| i % SIDE), dot[14 * SIDE + 14]), (3, 255));
    }
}
