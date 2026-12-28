//! Embedding speed of a GGUF model on the CPU.
//!
//! ```text
//! CANDLE_NUM_THREADS=8 RAYON_NUM_THREADS=8 \
//!     cargo run --release -p aie-candle --example embed_bench -- model.gguf 8 [out.bin]
//! ```
//!
//! Times 64 texts of 100 to 300 tokens, and one query of 27 tokens (the
//! median of 30). The tokens are random but the same in every run. With
//! `out.bin` the vectors are written there as f32, to compare two builds or
//! `AIE_CANDLE_Q8=candle` byte for byte.
//!
//! candle reads the two variables once, when the process starts; this
//! program refuses to run with others than its thread argument.

use aie_backend::Token;
use aie_candle::{LoadOptions, Model};
use std::time::Instant;

/// A fixed sequence of pseudorandom numbers (xorshift).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn text(&mut self, tokens: usize, n_vocab: usize) -> Vec<Token> {
        (0..tokens)
            .map(|_| (self.next() % n_vocab as u64) as Token)
            .collect()
    }
}

/// Every input's vector, one after the other, and the seconds it took.
fn embed(model: &Model, inputs: &[Vec<Token>]) -> (Vec<f32>, f64) {
    let inputs: Vec<&[Token]> = inputs.iter().map(Vec::as_slice).collect();
    let start = Instant::now();
    let vectors = model.embed(&inputs, &|| false).expect("embed");
    let seconds = start.elapsed().as_secs_f64();
    (vectors.expect("not cancelled").concat(), seconds)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(path), Some(threads)) = (args.first(), args.get(1)) else {
        eprintln!("usage: embed_bench MODEL.gguf THREADS [OUT.bin]");
        std::process::exit(2);
    };
    for name in ["CANDLE_NUM_THREADS", "RAYON_NUM_THREADS"] {
        if std::env::var(name).as_deref() != Ok(threads) {
            eprintln!("set {name}={threads}");
            std::process::exit(2);
        }
    }
    let options = LoadOptions::with_threads(threads.parse().expect("a number of threads"));
    let model = Model::load(path.as_ref(), &options).expect("load");
    let n_vocab = model.tokenizer().n_vocab();

    let mut rng = Rng(0x1234_5678_9abc_def1);
    let texts: Vec<Vec<Token>> = (0..64)
        .map(|_| {
            let tokens = 100 + (rng.next() % 201) as usize;
            rng.text(tokens, n_vocab)
        })
        .collect();
    let query = [rng.text(27, n_vocab)];

    embed(&model, &query); // warm-up
    let (mut out, seconds) = embed(&model, &texts);
    let tokens: usize = texts.iter().map(Vec::len).sum();
    println!(
        "64 texts, {tokens} tokens: {seconds:.2} s, {:.1} tokens/s",
        tokens as f64 / seconds
    );

    let mut times = Vec::new();
    for round in 0..30 {
        let (vector, seconds) = embed(&model, &query);
        times.push(seconds * 1e3);
        if round == 0 {
            out.extend(vector);
        }
    }
    times.sort_by(f64::total_cmp);
    println!("one query of 27 tokens: {:.1} ms (median of 30)", times[15]);

    if let Some(path) = args.get(2) {
        let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).expect("write the vectors");
    }
}
