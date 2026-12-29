use std::{env, error::Error, process::ExitCode, thread, time::Instant};

use digit57::{
    KEY,
    idx::Dataset,
    search::{Effort, TrainingSet, search},
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let (images, labels, seed) = match args.as_slice() {
        [images, labels] => (images, labels, Ok(1)),
        [images, labels, seed] => (images, labels, seed.parse()),
        _ => {
            eprintln!("usage: search <images-idx3-ubyte> <labels-idx1-ubyte> [seed]");
            return ExitCode::from(2);
        }
    };
    match seed.map_err(Into::into).and_then(|seed| run(images, labels, seed)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(images: &str, labels: &str, seed: u64) -> Result<(), Box<dyn Error>> {
    // Some cores are left for whatever else the computer is doing.
    let threads = (thread::available_parallelism()?.get() * 3 / 4).max(1);
    let set = Dataset::read(images, labels)?;
    let accuracy =
        |mistakes: usize| 100.0 - 100.0 * mistakes as f64 / set.labels.len() as f64;
    let training = TrainingSet::new(&set, threads);
    println!("{:.2}% with the original key", accuracy(training.mistakes(KEY)));

    let (effort, start) = (Effort::default(), Instant::now());
    let found = search(&training, effort, seed, threads, |progress| {
        println!(
            "round {:>2}/{}, {:>3.0} s: best {:.2}%, {:>3} chains at {:.2}% to {:.2}%",
            progress.round + 1,
            effort.rounds,
            start.elapsed().as_secs_f64(),
            accuracy(progress.best.mistakes),
            progress.mistakes.len(),
            accuracy(progress.mistakes[0]),
            accuracy(progress.mistakes[progress.mistakes.len() - 1]),
        );
    });
    println!("{:.2}% with {}", accuracy(found.mistakes), String::from_utf8_lossy(&found.key));
    Ok(())
}
