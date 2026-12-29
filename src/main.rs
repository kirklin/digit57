use std::{env, error::Error, process::ExitCode, time::Instant};

use digit57::{Classifier, DIGITS, KEY, idx::Dataset};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let (images, labels, key) = match args.as_slice() {
        [images, labels] => (images, labels, KEY.as_slice()),
        [images, labels, key] => (images, labels, key.as_bytes()),
        _ => {
            eprintln!("usage: digit57 <images-idx3-ubyte> <labels-idx1-ubyte> [57-byte key]");
            return ExitCode::from(2);
        }
    };
    match evaluate(images, labels, key) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn evaluate(images: &str, labels: &str, key: &[u8]) -> Result<(), Box<dyn Error>> {
    let key = key
        .try_into()
        .map_err(|_| format!("the key has {} bytes instead of 57", key.len()))?;
    let set = Dataset::read(images, labels)?;
    let classifier = Classifier::new(key);
    let mut confusion = [[0u32; DIGITS]; DIGITS];
    let start = Instant::now();
    for (image, &label) in set.images().iter().zip(&set.labels) {
        confusion[usize::from(label)][classifier.classify(image)] += 1;
    }
    let elapsed = start.elapsed();

    println!("label    0    1    2    3    4    5    6    7    8    9   recall");
    for (label, row) in confusion.iter().enumerate() {
        print!("{label:>5}");
        row.iter().for_each(|count| print!("{count:>5}"));
        let total: u32 = row.iter().sum();
        println!("{:>8.2}%", 100.0 * f64::from(row[label]) / f64::from(total.max(1)));
    }
    let correct: u32 = (0..DIGITS).map(|digit| confusion[digit][digit]).sum();
    println!(
        "\n{correct}/{} = {:.2}%, {:.1} us per image",
        set.labels.len(),
        100.0 * f64::from(correct) / set.labels.len() as f64,
        elapsed.as_secs_f64() * 1e6 / set.labels.len() as f64,
    );
    Ok(())
}
