//! IQ4_NL embeddings and n-gram table, on variants of tiny-qwen4.
//!
//! The fixture's table is 4 wide, not a whole number of 32-value blocks, so
//! the variants have one n-gram head of 32 values (`ngram_size` 2) and a
//! table of their own. Each model is written three ways: as F32, with the two
//! tensors in IQ4_NL (quantized here), and with them already decoded (by the
//! decoder here), which the IQ4_NL one must match to the bit.

mod common;
#[path = "common/goldens.rs"]
mod goldens;

use aie_backend::Token;
use aie_candle::{LoadOptions, Model, Place, Placement, predict};
use aie_gguf::{GgmlType, Gguf, Value, write::Writer};
use common::{Remove, serial};
use std::path::PathBuf;
use std::sync::Arc;

const KVALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// A reference IQ4_NL quantizer: per block the scale that puts the largest
/// magnitude on -127, and per value the nearest entry of the table. Value `j`
/// of the first half is the low nibble of byte `j`, of the second the high.
fn quantize(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % 32, 0);
    let mut out = Vec::new();
    for block in values.chunks(32) {
        let (mut extreme, mut largest) = (0f32, 0f32);
        for &v in block {
            if v.abs() > largest {
                (largest, extreme) = (v.abs(), v);
            }
        }
        let d = half::f16::from_f32(-extreme / 127.0);
        out.extend(d.to_le_bytes());
        let nearest = |v: f32| {
            let off = |i: usize| (v - d.to_f32() * f32::from(KVALUES[i])).abs();
            (0..16).min_by(|&a, &b| off(a).total_cmp(&off(b))).unwrap() as u8
        };
        out.extend((0..16).map(|j| nearest(block[j]) | (nearest(block[16 + j]) << 4)));
    }
    out
}

fn dequantize(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for b in bytes.chunks(18) {
        let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
        for shift in [0, 4] {
            out.extend(
                b[2..]
                    .iter()
                    .map(|q| d * f32::from(KVALUES[usize::from((q >> shift) & 15)])),
            );
        }
    }
    out
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Stored {
    F32,
    Iq4,
    /// What `Iq4` decodes to: the embeddings as F16, the table as F32.
    Decoded,
}

const TABLE: &str = "per_layer_token_embd.weight";
const EMBD: &str = "token_embd.weight";

/// A variant of tiny-qwen4 in the temp directory. `tied` drops
/// `output.weight`; `also_iq4` names one more tensor to store as IQ4_NL.
fn variant(name: &str, stored: Stored, tied: bool, also_iq4: Option<&str>) -> (PathBuf, Remove) {
    let src = goldens::dir().join("tiny-qwen4.gguf");
    let g = Gguf::open(&src).unwrap();
    let file = std::fs::read(&src).unwrap();
    let u32s = |v: &[u32]| Value::Array(4, v.iter().map(|&x| Value::U32(x)).collect());
    let n_rows = 448u64;
    let mut w = Writer::new();
    for (k, v) in &g.metadata {
        let v = match k.as_str() {
            "qwen4exp.ple.ngram_size" => Value::U32(2),
            "qwen4exp.ple.heads_per_ngram" => Value::U32(1),
            "qwen4exp.embedding_length_per_layer_input" => Value::U32(32),
            "qwen4exp.ple.head_offsets" => u32s(&[0]),
            "qwen4exp.ple.head_vocab_sizes" => u32s(&[n_rows as u32]),
            _ => v.clone(),
        };
        w = w.kv(k.clone(), v);
    }
    for t in &g.tensors {
        if tied && t.name == "output.weight" {
            continue;
        }
        let at = g.file_offset(t) as usize;
        let mut data = file[at..at + t.size as usize].to_vec();
        let mut dims = t.dims.clone();
        let mut ty = t.ty;
        if t.name == TABLE {
            // the fixture's values, over and over, in the new shape
            data = data
                .iter()
                .copied()
                .cycle()
                .take(4 * 32 * n_rows as usize)
                .collect();
            dims = vec![32, n_rows];
        }
        if t.name == TABLE || t.name == EMBD || also_iq4 == Some(t.name.as_str()) {
            assert_eq!(ty, GgmlType::F32, "{}", t.name);
            match stored {
                Stored::F32 => {}
                Stored::Iq4 => {
                    data = quantize(&f32s(&data));
                    ty = GgmlType::IQ4_NL;
                }
                Stored::Decoded => {
                    let v = dequantize(&quantize(&f32s(&data)));
                    if t.name == EMBD {
                        data = v
                            .iter()
                            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
                            .collect();
                        ty = GgmlType::F16;
                    } else {
                        data = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                    }
                }
            }
        }
        w = w.tensor_data(t.name.clone(), ty, &dims, data);
    }
    let path = std::env::temp_dir().join(format!("aie-iq4-{}-{name}.gguf", std::process::id()));
    w.write_file(&path).unwrap();
    (path.clone(), Remove(path))
}

fn load(path: &std::path::Path) -> Arc<Model> {
    Model::load(path, &LoadOptions::with_threads(2)).expect("candle loads the variant")
}

/// The logits at every position of the golden prefill, a token at a time.
fn logits(model: &Arc<Model>, tokens: &[Token]) -> Vec<Vec<f32>> {
    let mut s = model.new_session(256);
    tokens
        .iter()
        .map(|&t| model.forward_logits(&mut s, &[t]).unwrap())
        .collect()
}

fn argmax(l: &[f32]) -> usize {
    (0..l.len()).fold(0, |b, i| if l[i] > l[b] { i } else { b })
}

fn prefill() -> Vec<Token> {
    let g = goldens::Goldens::load(&goldens::dir().join("tiny-qwen4.goldens.safetensors"));
    g.i64("input_ids.prefill")
        .iter()
        .map(|&t| t as Token)
        .collect()
}

#[test]
fn iq4_nl_embeddings_and_table_load_and_run() {
    let _serial = serial();
    let tokens = prefill();
    let mut held = Vec::new();
    for tied in [false, true] {
        let name = |s: &str| format!("{s}-{}", u8::from(tied));
        let (f32_path, _a) = variant(&name("f32"), Stored::F32, tied, None);
        let (iq4_path, _b) = variant(&name("iq4"), Stored::Iq4, tied, None);
        let (dec_path, _c) = variant(&name("dec"), Stored::Decoded, tied, None);
        let (exact, iq4, decoded) = (load(&f32_path), load(&iq4_path), load(&dec_path));

        // counted as what it became in memory, and the table as disk
        let shards = aie_gguf::open_shards(&iq4_path, true).unwrap();
        assert_eq!(
            &predict(iq4.config(), &shards, &Placement::single(Place::Cpu)),
            iq4.allocated()
        );

        held.push(iq4.allocated().weights[&Place::Cpu]);

        let got = logits(&iq4, &tokens);
        // the same numbers, decoded before the file was written
        assert_eq!(got, logits(&decoded, &tokens), "tied {tied}");

        let want = logits(&exact, &tokens);
        let agree = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| argmax(a) == argmax(b))
            .count();
        let diffs = || {
            got.iter()
                .flatten()
                .zip(want.iter().flatten())
                .map(|(a, b)| (a - b).abs())
        };
        let max = diffs().fold(0.0, f32::max);
        let mean = diffs().sum::<f32>() / diffs().count() as f32;
        let spread = want.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        eprintln!(
            "tied {tied}: top token agrees at {agree}/{} positions, max diff {max:.3}, \
             mean diff {mean:.4}, largest f32 logit {spread:.3}",
            tokens.len()
        );
        assert!(agree * 10 >= tokens.len() * 8, "{agree}");
        assert!(max < 0.5 * spread, "{max} of {spread}");
        assert!(max > 0.0, "quantizing changed nothing");
    }
    // tied or not, the head holds an f32 matrix of the same shape: the
    // fixture's output.weight, or candle's copy of the embeddings
    assert_eq!(held[0], held[1]);
}

/// IQ4_NL anywhere else is refused, by name and type.
#[test]
fn iq4_nl_in_other_tensors_is_refused() {
    let _serial = serial();
    for (i, tensor) in [
        "output.weight",
        "blk.1.ple_value.weight",
        "blk.0.ffn_up_exps.weight",
    ]
    .into_iter()
    .enumerate()
    {
        let (path, _r) = variant(&format!("refused-{i}"), Stored::Iq4, false, Some(tensor));
        let e = Model::load(&path, &LoadOptions::with_threads(2))
            .err()
            .expect("refused")
            .to_string();
        assert!(e.contains(tensor) && e.contains("iq4_nl"), "{e}");
    }
}
