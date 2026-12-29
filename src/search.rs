//! Finds a key: 57 bytes, one per feature, that classify a training set well.
//!
//! A byte gives its feature 10 weights at once, so there is no gradient to follow, only a
//! choice among 93 fixed columns of weights for each of the 57 features. Looking at all the
//! images to try one byte would be far too slow, so every trial has two steps:
//!
//! 1. Expand the cross-entropy of a softmax over the scores around the current key, to the
//!    second order. On that model the 93 energies of a feature take under a microsecond, and
//!    [`Sampler`] anneals tens of thousands of bytes.
//! 2. Count the mistakes of the key that comes out on all the images, and accept or refuse it
//!    as in simulated annealing.
//!
//! The scores are small in the first rounds, where the softmax is unsure of everything and the
//! loss so smooth that all the chains find nearly the same key. They grow from round to round,
//! which brings the loss closer to the count of mistakes. On the way the chains part, most of
//! them for the worse, so [`search`] drops the worse half after each of the later rounds.

use std::{array, sync::Mutex, thread};

use crate::{Classifier, DIGITS, FEATURES, KEY, idx::Dataset, weight};

pub type Key = [u8; FEATURES];

const WEIGHTS: usize = FEATURES * DIGITS;

/// Images that are processed together. The features of so many fit into the L1 cache.
const LANES: usize = 128;

/// The curvature of the loss is estimated from one of this many blocks of images,
const CURVATURE_SAMPLE: usize = 8;
/// and what remains of the estimates around the previous keys of a chain evens out the noise.
const CURVATURE_MEMORY: f32 = 0.7;

/// The bytes that stand for themselves in a one-line `b"..."` of Python.
fn alphabet() -> impl Iterator<Item = u8> {
    (b' '..=b'~').filter(|byte| !matches!(byte, b'"' | b'\\'))
}

const LETTERS: usize = 93;
/// `LETTERS` rounded up to whole SIMD registers.
const COLUMNS: usize = 96;

/// The weights of a byte in -1..=1 times `scale`. The scale changes no prediction, only how
/// sure the softmax is of it.
fn column(byte: u8, scale: f32) -> [f32; DIGITS] {
    array::from_fn(|digit| (weight(byte, digit) as f64 / 2f64.powi(63)) as f32 * scale)
}

/// The features of a training set.
pub struct TrainingSet {
    blocks: Vec<Block>,
    len: usize,
}

/// Images of one label. The rest of a block that is not full is zero, which adds nothing to the
/// derivatives.
struct Block {
    label: usize,
    len: usize,
    features: [[f32; LANES]; FEATURES],
}

/// The loss around a point, to the second order.
struct Expansion {
    at: [f32; WEIGHTS],
    gradient: [f32; WEIGHTS],
    curvature: Vec<[f32; WEIGHTS]>,
}

impl TrainingSet {
    pub fn new(set: &Dataset, threads: usize) -> Self {
        let classifier = Classifier::new(KEY);
        let images = set.images();
        let rows: Vec<[f64; FEATURES]> = thread::scope(|scope| {
            let workers: Vec<_> = images
                .chunks(images.len().div_ceil(threads))
                .map(|images| {
                    let extract = |image| classifier.features(image);
                    scope.spawn(move || images.iter().map(extract).collect::<Vec<_>>())
                })
                .collect();
            workers.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
        });

        // To a root mean square of 1.
        let squares: f64 = rows.iter().flatten().map(|feature| feature * feature).sum();
        let scale = (squares / (rows.len() * FEATURES) as f64).sqrt().recip();

        let mut blocks = Vec::new();
        for label in 0..DIGITS {
            let same: Vec<_> = rows
                .iter()
                .zip(&set.labels)
                .filter(|&(_, &other)| usize::from(other) == label)
                .map(|(row, _)| row)
                .collect();
            blocks.extend(same.chunks(LANES).map(|rows| Block {
                label,
                len: rows.len(),
                features: array::from_fn(|i| {
                    array::from_fn(|lane| rows.get(lane).map_or(0.0, |row| (row[i] * scale) as f32))
                }),
            }));
        }
        Self { blocks, len: rows.len() }
    }

    /// The number of images that a key gets wrong.
    pub fn mistakes(&self, key: &Key) -> usize {
        let weights = unfold(key, 1.0);
        let wrong = |block: &Block| {
            let margins = block.margins(&weights);
            let mut lead = [f32::MIN; LANES];
            for (_, margins) in margins.iter().enumerate().filter(|&(i, _)| i != block.label) {
                for (lead, &margin) in lead.iter_mut().zip(margins) {
                    *lead = if margin > *lead { margin } else { *lead };
                }
            }
            lead[..block.len].iter().filter(|&&lead| lead >= 0.0).count()
        };
        self.blocks.iter().map(wrong).sum()
    }

    /// `sample` in `0..CURVATURE_SAMPLE` selects the blocks for the curvature.
    fn expand(&self, at: [f32; WEIGHTS], sample: usize) -> Expansion {
        let mut gradient = [0.0; WEIGHTS];
        let mut curvature = vec![[0.0; WEIGHTS]; WEIGHTS];
        let unit = 1.0 / self.len as f32;

        for (index, block) in self.blocks.iter().enumerate() {
            let probabilities = block.probabilities(&at);
            for (digit, p) in probabilities.iter().enumerate() {
                let truth = if digit == block.label { 1.0 } else { 0.0 };
                let error = p.map(|p| (truth - p) * unit);
                for (i, feature) in block.features.iter().enumerate() {
                    gradient[i * DIGITS + digit] += dot(&error, feature);
                }
            }
            if index % CURVATURE_SAMPLE != sample {
                continue;
            }
            let unit = unit * CURVATURE_SAMPLE as f32;
            for a in 0..DIGITS {
                for b in a..DIGITS {
                    let same = if a == b { 1.0 } else { 0.0 };
                    let (pa, pb) = (&probabilities[a], &probabilities[b]);
                    let second: [f32; LANES] =
                        array::from_fn(|lane| pa[lane] * (same - pb[lane]) * unit);
                    for (i, feature) in block.features.iter().enumerate() {
                        let product = array::from_fn(|lane| second[lane] * feature[lane]);
                        for (j, other) in block.features[..=i].iter().enumerate() {
                            curvature[i * DIGITS + a][j * DIGITS + b] += dot(&product, other);
                        }
                    }
                }
            }
        }

        // Only one of the up to four equal entries was summed.
        for i in 0..FEATURES {
            for j in 0..=i {
                for a in 0..DIGITS {
                    for b in a..DIGITS {
                        let value = curvature[i * DIGITS + a][j * DIGITS + b];
                        curvature[i * DIGITS + b][j * DIGITS + a] = value;
                        curvature[j * DIGITS + a][i * DIGITS + b] = value;
                        curvature[j * DIGITS + b][i * DIGITS + a] = value;
                    }
                }
            }
        }
        Expansion { at, gradient, curvature }
    }
}

impl Block {
    /// How far each digit is ahead of the label, for all the images.
    fn margins(&self, weights: &[f32; WEIGHTS]) -> [[f32; LANES]; DIGITS] {
        let mut margins = [[0.0; LANES]; DIGITS];
        for (weights, feature) in weights.as_chunks::<DIGITS>().0.iter().zip(&self.features) {
            for (margins, weight) in margins.iter_mut().zip(weights) {
                // The smallest score wins.
                add(margins, -weight, feature);
            }
        }
        let label = margins[self.label];
        margins.iter_mut().for_each(|margins| add(margins, -1.0, &label));
        margins
    }

    fn probabilities(&self, weights: &[f32; WEIGHTS]) -> [[f32; LANES]; DIGITS] {
        let mut odds = self.margins(weights).map(|margins| margins.map(exp));
        let mut sum = [0.0; LANES];
        odds.iter().for_each(|odds| add(&mut sum, 1.0, odds));
        for odds in &mut odds {
            odds.iter_mut().zip(&sum).for_each(|(odds, sum)| *odds /= sum);
        }
        odds
    }
}

fn unfold(key: &Key, scale: f32) -> [f32; WEIGHTS] {
    let columns = key.map(|byte| column(byte, scale));
    array::from_fn(|k| columns[k / DIGITS][k % DIGITS])
}

/// Draws keys from the Boltzmann distribution of an expansion, one byte at a time.
struct Sampler<'a> {
    expansion: &'a Expansion,
    letters: Vec<u8>,
    /// By digit, then by letter.
    columns: [[f32; COLUMNS]; DIGITS],
    /// The part of the energy of each letter that depends on no other feature.
    own: Vec<[f32; COLUMNS]>,
    /// How strongly each feature is tied to each other one, summed up from the first on.
    ties: Vec<[f32; FEATURES]>,
}

/// One of this many draws changes two features together. That compares 93 x 93 pairs, which
/// takes long but gets out of places that no single byte leads out of.
const PAIRS: usize = 40;

struct State {
    /// Indices into the letters.
    key: [usize; FEATURES],
    /// The gradient of the energy at this key.
    gradient: [f32; WEIGHTS],
    /// The energy relative to the best one seen, and the key of that one.
    energy: f64,
    best: [usize; FEATURES],
}

impl<'a> Sampler<'a> {
    fn new(expansion: &'a Expansion, scale: f32) -> Self {
        let letters: Vec<u8> = alphabet().collect();
        let mut columns = [[0.0; COLUMNS]; DIGITS];
        for (letter, &byte) in letters.iter().enumerate() {
            for (digit, weight) in column(byte, scale).into_iter().enumerate() {
                columns[digit][letter] = weight;
            }
        }
        let own = (0..FEATURES)
            .map(|i| {
                // The columns after the last letter must never be drawn.
                let mut own = array::from_fn(|k| if k < LETTERS { 0.0 } else { f32::MAX });
                for a in 0..DIGITS {
                    for b in 0..DIGITS {
                        let half = expansion.curvature[i * DIGITS + a][i * DIGITS + b] / 2.0;
                        for (letter, own) in own[..LETTERS].iter_mut().enumerate() {
                            *own += half * columns[a][letter] * columns[b][letter];
                        }
                    }
                }
                own
            })
            .collect();
        Self { expansion, letters, columns, own, ties: ties(expansion) }
    }

    fn start(&self, key: [usize; FEATURES]) -> State {
        State { key, gradient: self.gradient(&key), energy: 0.0, best: key }
    }

    fn gradient(&self, key: &[usize; FEATURES]) -> [f32; WEIGHTS] {
        let mut gradient = self.expansion.gradient;
        for (k, curvature) in self.expansion.curvature.iter().enumerate() {
            let step = self.columns[k % DIGITS][key[k / DIGITS]] - self.expansion.at[k];
            add(&mut gradient, step, curvature);
        }
        gradient
    }

    /// The energies of the letters of feature `i`, as if the weights of the features in `without`
    /// were zero.
    fn energies(&self, state: &State, i: usize, without: &[usize]) -> [f32; COLUMNS] {
        let mut energies = self.own[i];
        for (digit, columns) in self.columns.iter().enumerate() {
            let k = i * DIGITS + digit;
            let mut slope = state.gradient[k];
            for &j in without {
                let curvature = &self.expansion.curvature[k][j * DIGITS..][..DIGITS];
                for (curvature, columns) in curvature.iter().zip(&self.columns) {
                    slope -= curvature * columns[state.key[j]];
                }
            }
            add(&mut energies, slope, columns);
        }
        energies
    }

    /// Redraws the byte of feature `i` given all the others.
    fn draw(&self, state: &mut State, i: usize, temperature: f32, random: &mut Random) {
        let energies = self.energies(state, i, &[i]);
        let lowest = lowest(&energies);
        let chances = energies.map(|energy| exp((lowest - energy) / temperature));
        if let Some(new) = random.pick(&chances[..LETTERS]) {
            let change = energies[new] - energies[state.key[i]];
            self.replace(state, &[(i, new)], change);
        }
    }

    /// Redraws the bytes of two features together given all the others.
    fn draw_pair(
        &self,
        state: &mut State,
        (i, j): (usize, usize),
        temperature: f32,
        random: &mut Random,
    ) {
        let first = self.energies(state, i, &[i, j]);
        let second = self.energies(state, j, &[i, j]);
        // What a unit of each weight of `i` adds to the energies of the letters of `j`.
        let mut mixed = [[0.0; COLUMNS]; DIGITS];
        for (a, mixed) in mixed.iter_mut().enumerate() {
            let curvature = &self.expansion.curvature[i * DIGITS + a][j * DIGITS..][..DIGITS];
            curvature.iter().zip(&self.columns).for_each(|(h, column)| add(mixed, *h, column));
        }
        let table: [[f32; COLUMNS]; LETTERS] = array::from_fn(|letter| {
            let mut energies = second.map(|energy| energy + first[letter]);
            for (columns, mixed) in self.columns.iter().zip(&mixed) {
                add(&mut energies, columns[letter], mixed);
            }
            energies
        });

        let lowest = table.iter().map(lowest).fold(f32::MAX, f32::min);
        let chance = |energy: f32| exp((lowest - energy) / temperature);
        let rows: [f32; LETTERS] =
            array::from_fn(|letter| table[letter][..LETTERS].iter().map(|&e| chance(e)).sum());
        let Some(a) = random.pick(&rows) else { return };
        let Some(b) = random.pick(&table[a].map(chance)[..LETTERS]) else { return };
        let change = table[a][b] - table[state.key[i]][state.key[j]];
        self.replace(state, &[(i, a), (j, b)], change);
    }

    fn replace(&self, state: &mut State, letters: &[(usize, usize)], change: f32) {
        for &(i, new) in letters {
            let old = std::mem::replace(&mut state.key[i], new);
            if new != old {
                for (digit, columns) in self.columns.iter().enumerate() {
                    let curvature = &self.expansion.curvature[i * DIGITS + digit];
                    add(&mut state.gradient, columns[new] - columns[old], curvature);
                }
            }
        }
        state.energy += f64::from(change);
        if state.energy < 0.0 {
            state.energy = 0.0;
            state.best = state.key;
        }
    }

    /// Cools down from `hot` to `cold` while only the features in `free` change. The state
    /// continues to hold the last key, not the best one.
    fn anneal(
        &self,
        state: &mut State,
        free: &[usize],
        draws: usize,
        (hot, cold): (f64, f64),
        random: &mut Random,
    ) {
        let mut temperature = hot;
        for draw in 0..draws {
            if draw % 64 == 0 {
                temperature = hot * (cold / hot).powf(draw as f64 / draws as f64);
            }
            if draw % 65536 == 65535 {
                // Rounding errors add up.
                state.gradient = self.gradient(&state.key);
            }
            let i = free[random.below(free.len())];
            if random.below(PAIRS) > 0 {
                self.draw(state, i, temperature as f32, random);
            } else if let Some(j) = random.pick_summed(&self.ties[i])
                && j != i
                && free.contains(&j)
            {
                self.draw_pair(state, (i, j), temperature as f32, random);
            }
        }
    }

    fn encode(&self, key: &Key) -> [usize; FEATURES] {
        key.map(|byte| self.letters.iter().position(|&letter| letter == byte).unwrap())
    }

    fn decode(&self, key: &[usize; FEATURES]) -> Key {
        key.map(|letter| self.letters[letter])
    }
}

fn ties(expansion: &Expansion) -> Vec<[f32; FEATURES]> {
    let norm = |i: usize, j: usize| -> f32 {
        let rows = &expansion.curvature[i * DIGITS..][..DIGITS];
        rows.iter().flat_map(|row| &row[j * DIGITS..][..DIGITS]).map(|h| h * h).sum()
    };
    let own: [f32; FEATURES] = array::from_fn(|i| norm(i, i));
    (0..FEATURES)
        .map(|i| {
            let mut sum = 0.0;
            array::from_fn(|j| {
                sum += if i == j { 0.0 } else { norm(i, j) / (own[i] * own[j]).sqrt() };
                sum
            })
        })
        .collect()
}

fn lowest(energies: &[f32; COLUMNS]) -> f32 {
    energies.iter().fold(f32::MAX, |a, &b| if b < a { b } else { a })
}

/// How much to search. The result depends on this and on the seed, not on the threads.
#[derive(Clone, Copy, Debug)]
pub struct Effort {
    /// Chains at the start and at the end.
    pub chains: (usize, usize),
    pub rounds: usize,
    /// Trials per round, shared by the chains that are left.
    pub trials: usize,
}

impl Default for Effort {
    fn default() -> Self {
        Self { chains: (104, 13), rounds: 14, trials: 5200 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Found {
    pub key: Key,
    /// Mistakes on the training set.
    pub mistakes: usize,
}

#[derive(Debug)]
pub struct Progress {
    pub round: usize,
    pub best: Found,
    /// The mistakes of the current keys of all the chains, from the best to the worst.
    pub mistakes: Vec<usize>,
}

/// Scales of the scores in the first and in the last round.
const SCALE: (f32, f32) = (0.7, 2.2);
/// Temperatures at which keys are judged in the first and in the last round, in mistakes per
/// image.
const JUDGE: (f64, f64) = (3e-3, 1e-4);
/// The range from which a trial draws its highest temperature, and its lowest.
const HOT: (f64, f64) = (5e-4, 6e-3);
const COLD: f64 = 1e-4;

pub fn search(
    set: &TrainingSet,
    effort: Effort,
    seed: u64,
    threads: usize,
    mut report: impl FnMut(Progress),
) -> Found {
    // With all weights at zero every digit is equally likely, a point that favors no key.
    let origin = set.expand([0.0; WEIGHTS], 0);
    let mut seeds = Random(seed);
    let mut chains: Vec<Chain> =
        (0..effort.chains.0).map(|_| Chain::new(Random(seeds.next()))).collect();
    parallel(threads, chains.iter_mut(), |chain| chain.settle(&origin));
    let mut best: Option<Found> = None;

    for round in 0..effort.rounds {
        let progress = round as f64 / (effort.rounds - 1).max(1) as f64;
        let scale = SCALE.0 * (SCALE.1 / SCALE.0).powf(progress as f32);
        let judge = JUDGE.0 * (JUDGE.1 / JUDGE.0).powf(progress) * set.len as f64;
        let trials = effort.trials.div_ceil(chains.len());
        parallel(threads, chains.iter_mut(), |chain| chain.run(set, trials, scale, judge));

        chains.sort_by_key(|chain| chain.mistakes);
        let found = chains.iter().map(|chain| chain.best);
        best = found.chain(best).min_by_key(|found| found.mistakes);
        report(Progress {
            round,
            best: best.unwrap(),
            mistakes: chains.iter().map(|chain| chain.mistakes).collect(),
        });
        if progress >= 0.5 {
            chains.truncate((chains.len() / 2).max(effort.chains.1));
        }
    }
    best.expect("at least one chain and one round")
}

/// Works through the items on some threads, each taking the next item when it is done.
fn parallel<I: Send>(
    threads: usize,
    items: impl Iterator<Item = I> + Send,
    work: impl Fn(I) + Sync,
) {
    let items = Mutex::new(items);
    thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let Some(item) = items.lock().unwrap().next() else { break };
                    work(item);
                }
            });
        }
    });
}

struct Chain {
    random: Random,
    key: Key,
    mistakes: usize,
    best: Found,
}

impl Chain {
    fn new(random: Random) -> Self {
        let key = [b' '; FEATURES];
        let mistakes = usize::MAX;
        Self { random, key, mistakes, best: Found { key, mistakes } }
    }

    /// Goes from a random key to a good one for this expansion.
    fn settle(&mut self, origin: &Expansion) {
        let (sampler, random) = (Sampler::new(origin, 1.0), &mut self.random);
        let all: [usize; FEATURES] = array::from_fn(|i| i);
        let mut state = sampler.start(all.map(|_| random.below(LETTERS)));
        sampler.anneal(&mut state, &all, 5000 * FEATURES, (3e-2, COLD), random);
        self.key = sampler.decode(&state.best);
    }

    fn run(&mut self, set: &TrainingSet, trials: usize, scale: f32, judge: f64) {
        let mut expansion = self.expand(set, scale);
        self.mistakes = set.mistakes(&self.key);
        for _ in 0..trials {
            let key = self.propose(&expansion, scale);
            if key == self.key {
                continue;
            }
            let mistakes = set.mistakes(&key);
            if mistakes < self.best.mistakes {
                self.best = Found { key, mistakes };
            }
            // Metropolis: worse by `d` is accepted with the probability e^(-d / judge).
            let worse = mistakes as f64 - self.mistakes as f64;
            if worse < judge * -self.random.unit().ln() {
                (self.key, self.mistakes) = (key, mistakes);
                let previous = std::mem::replace(&mut expansion, self.expand(set, scale));
                for (new, old) in expansion.curvature.iter_mut().zip(&previous.curvature) {
                    new.iter_mut().for_each(|new| *new *= 1.0 - CURVATURE_MEMORY);
                    add(new, CURVATURE_MEMORY, old);
                }
            }
        }
    }

    fn expand(&mut self, set: &TrainingSet, scale: f32) -> Expansion {
        set.expand(unfold(&self.key, scale), self.random.below(CURVATURE_SAMPLE))
    }

    /// Heats up all the features or some of them, and cools them down again.
    fn propose(&mut self, expansion: &Expansion, scale: f32) -> Key {
        let random = &mut self.random;
        let mut features: [usize; FEATURES] = array::from_fn(|i| i);
        let count = if random.below(2) == 0 { FEATURES } else { 6 + random.below(30) };
        for i in 0..count {
            features.swap(i, i + random.below(FEATURES - i));
        }
        let free = &features[..count];
        let hot = HOT.0 * (HOT.1 / HOT.0).powf(random.unit());

        let sampler = Sampler::new(expansion, scale);
        let mut state = sampler.start(sampler.encode(&self.key));
        sampler.anneal(&mut state, free, 1500 * count, (hot, COLD), random);
        // Practically without temperature, to get to the bottom of where it ended.
        sampler.anneal(&mut state, free, 10 * count, (1e-5, 1e-6), random);
        sampler.decode(&state.key)
    }
}

/// `a * b + c`, fused only where that is one instruction and not a call.
#[inline(always)]
fn fused(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `sum += factor * values`
#[inline(always)]
fn add<const N: usize>(sum: &mut [f32; N], factor: f32, values: &[f32; N]) {
    for i in 0..N {
        sum[i] = fused(factor, values[i], sum[i]);
    }
}

#[inline(always)]
fn dot(a: &[f32; LANES], b: &[f32; LANES]) -> f32 {
    // Several sums, because the compiler may not reorder one.
    let mut sums = [0.0; 16];
    for (a, b) in a.as_chunks::<16>().0.iter().zip(b.as_chunks::<16>().0) {
        for i in 0..16 {
            sums[i] = fused(a[i], b[i], sums[i]);
        }
    }
    sums.iter().sum()
}

/// `e^x` within 0.02%, in operations that the compiler turns into SIMD.
#[inline(always)]
fn exp(x: f32) -> f32 {
    // 2^t = 2^whole * 2^part with `part` in -0.5..=0.5; adding 1.5 * 2^23 rounds `t` and
    // leaves the whole part in the low bits.
    const ROUND: f32 = 12_582_912.0;
    let t = x.clamp(-80.0, 80.0) * std::f32::consts::LOG2_E;
    let rounded = t + ROUND;
    let part = t - (rounded - ROUND);
    let power = f32::from_bits((rounded.to_bits() << 23).wrapping_add(1.0f32.to_bits()));
    let series = [0.055_504_1, 0.240_226_5, std::f32::consts::LN_2, 1.0];
    power * series.iter().fold(0.009_618_1, |sum, &term| fused(sum, part, term))
}

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, limit: usize) -> usize {
        ((u128::from(self.next()) * limit as u128) >> 64) as usize
    }

    /// An index with a probability proportional to its chance.
    fn pick(&mut self, chances: &[f32]) -> Option<usize> {
        let mut left = self.unit() as f32 * chances.iter().sum::<f32>();
        chances.iter().position(|chance| {
            left -= chance;
            left <= 0.0
        })
    }

    /// The same for chances that are given as their running sum.
    fn pick_summed(&mut self, sums: &[f32]) -> Option<usize> {
        let goal = self.unit() as f32 * sums.last()?;
        sums.iter().position(|&sum| sum >= goal)
    }

    /// In 0..=1, never 0.
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) + 1) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PIXELS;

    /// Noise whose features still differ from label to label.
    fn noise(count: usize) -> Dataset {
        let mut random = Random(7);
        let labels: Vec<u8> = (0..count).map(|i| (i % DIGITS) as u8).collect();
        let pixels = (0..count * PIXELS).map(|k| {
            let bright = k % PIXELS / 79 == usize::from(labels[k / PIXELS]);
            random.below(if bright { 256 } else { 64 }) as u8
        });
        Dataset::new(pixels.collect(), labels.clone()).unwrap()
    }

    #[test]
    fn letters_are_counted() {
        assert_eq!(alphabet().count(), LETTERS);
        assert!(KEY.iter().all(|&byte| alphabet().any(|letter| letter == byte)));
    }

    #[test]
    fn mistakes_are_those_of_the_classifier() {
        let set = noise(1000);
        let classifier = Classifier::new(KEY);
        let pairs = set.images().iter().zip(&set.labels);
        let wrong = pairs.filter(|(image, label)| classifier.classify(image) != usize::from(**label));
        assert_eq!(TrainingSet::new(&set, 2).mistakes(KEY), wrong.count());
    }

    #[test]
    fn expansion_predicts_the_loss_nearby() {
        // The curvature is that of one block in so many, so all of them are the same here.
        let blocks = (0..CURVATURE_SAMPLE).flat_map(|_| TrainingSet::new(&noise(1), 1).blocks);
        let set = TrainingSet { blocks: blocks.collect(), len: CURVATURE_SAMPLE };
        let at = unfold(KEY, 1.0);
        let expansion = set.expand(at, 0);
        let loss = |at| -f64::from(set.blocks[0].probabilities(at)[0][0].ln());

        let step: [f32; WEIGHTS] = unfold(&array::from_fn(|i| KEY[FEATURES - 1 - i]), 0.02);
        let moved = array::from_fn(|k| at[k] + step[k]);
        let sum = |values: &[f32; WEIGHTS]| -> f64 {
            step.iter().zip(values).map(|(s, v)| f64::from(s * v)).sum()
        };
        let curved = array::from_fn(|k| sum(&expansion.curvature[k]) as f32);
        let first = sum(&expansion.gradient);
        let second = first + sum(&curved) / 2.0;
        let actual = loss(&moved) - loss(&at);
        let (first, second) = ((first - actual).abs(), (second - actual).abs());
        assert!(second < first / 10.0, "off by {first} without the curvature, {second} with it");
    }

    #[test]
    fn energy_follows_every_draw() {
        let set = TrainingSet::new(&noise(500), 1);
        let expansion = set.expand(unfold(KEY, 1.0), 0);
        let sampler = Sampler::new(&expansion, 1.0);
        let energy = |key: &[usize; FEATURES]| -> f64 {
            let gradient = sampler.gradient(key);
            let weights = unfold(&sampler.decode(key), 1.0);
            let half = |k: usize| f64::from(weights[k] - expansion.at[k]) / 2.0;
            let slope = |k: usize| f64::from(gradient[k] + expansion.gradient[k]);
            (0..WEIGHTS).map(|k| half(k) * slope(k)).sum()
        };
        let mut random = Random(5);
        let mut state = sampler.start(sampler.encode(KEY));
        // Above every energy to come, so that it is never set back to zero.
        state.energy = 1e3;
        for i in 0..200 {
            sampler.draw(&mut state, i % FEATURES, 0.1, &mut random);
            sampler.draw_pair(&mut state, (i % FEATURES, (i + 1) % FEATURES), 0.1, &mut random);
        }
        assert_ne!(sampler.decode(&state.key), *KEY);
        assert!((state.energy - 1e3 - energy(&state.key)).abs() < 1e-3);
    }

    #[test]
    fn threads_do_not_change_the_result() {
        let set = TrainingSet::new(&noise(300), 2);
        let effort = Effort { chains: (4, 2), rounds: 2, trials: 8 };
        let run = |threads| search(&set, effort, 3, threads, |_| {}).key;
        assert_eq!(run(1), run(3));
    }
}
