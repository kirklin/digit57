//! Compares with values printed by the original expression under NumPy 2.5.

use digit57::{Classifier, FOUND_KEY, KEY, PIXELS, weight};

/// `((i*i*7+i*31)//5%256).astype(uint8)` for `i=arange(784)`.
fn image() -> [u8; PIXELS] {
    std::array::from_fn(|i| ((i * i * 7 + i * 31) / 5 % 256) as u8)
}

#[test]
fn features_match() {
    let features = Classifier::new(KEY).features(&image());
    for (i, expected) in [
        (0, -795.000331),
        (1, 278.663360),
        (3, 12.097112),
        (17, -44.506119),
        (18, -177.605347),
        (40, 48.041524),
        (56, -95.172122),
    ] {
        assert!((features[i] - expected).abs() < 1e-6, "feature {i}: {}", features[i]);
    }
}

#[test]
fn scores_match() {
    let expected = [
        -1.057050522e21,
        -3.563606563e21,
        -9.226345480e20,
        7.741141449e20,
        -3.117679142e21,
        1.649986188e21,
        -2.475399823e21,
        -3.132861111e21,
        3.803974188e21,
        -4.451691824e21,
    ];
    let classifier = Classifier::new(KEY);
    for (score, expected) in classifier.scores(&image()).iter().zip(expected) {
        assert!((score - expected).abs() < 1e12, "{score:e} instead of {expected:e}");
    }
    assert_eq!(classifier.classify(&image()), 9);
}

#[test]
fn found_key_matches() {
    assert_eq!(Classifier::new(FOUND_KEY).classify(&image()), 6);
}

#[test]
fn evidence_adds_up_to_the_lead() {
    let classifier = Classifier::new(FOUND_KEY);
    let scores = classifier.scores(&image());
    let mean = scores.iter().sum::<f64>() / 10.0;
    for (digit, score) in scores.iter().enumerate() {
        let evidence: f64 = classifier.evidence(&image(), digit).iter().sum();
        assert!((evidence - (mean - score)).abs() < 1e12, "{digit}: {evidence:e}");
    }
}

#[test]
fn at_sign_is_a_zero_weight() {
    // '@' is 2^6, so from its 11th power on nothing is left in 64 bits.
    assert!(KEY.contains(&b'@'));
    assert!((0..10).all(|digit| weight(b'@', digit) == 0));
}
