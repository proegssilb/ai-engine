//! Golden outputs from Hugging Face transformers (`tools/goldens`): loading
//! them, and comparing our own tensors with them.
#![allow(dead_code)]

use candle_core::{DType, Device, Tensor};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// `fixtures/goldens/`, at the root of the repository.
pub fn dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/goldens")
}

/// A golden safetensors file, every tensor in memory.
pub struct Goldens {
    tensors: BTreeMap<String, Tensor>,
}

impl Goldens {
    pub fn load(path: &Path) -> Goldens {
        let bytes = std::fs::read(path).unwrap_or_else(|e| {
            panic!(
                "can't read {}: {e} (regenerate with tools/goldens/regenerate.sh)",
                path.display()
            )
        });
        let tensors = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu)
            .unwrap_or_else(|e| panic!("can't parse {}: {e}", path.display()));
        Goldens {
            tensors: tensors.into_iter().collect(),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Every tensor name, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn tensor(&self, name: &str) -> &Tensor {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("the golden file has no tensor {name:?}"))
    }

    /// `n` rows from row `start` of a `[T, D]` golden, as an f32 tensor.
    pub fn rows(&self, name: &str, start: usize, n: usize) -> Tensor {
        self.tensor(name)
            .narrow(0, start, n)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .contiguous()
            .unwrap()
    }

    pub fn shape(&self, name: &str) -> Vec<usize> {
        self.tensor(name).dims().to_vec()
    }

    /// A float tensor, flattened in row-major order.
    pub fn f32(&self, name: &str) -> Vec<f32> {
        let t = self.tensor(name);
        assert_eq!(t.dtype(), DType::F32, "{name}");
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    /// An integer tensor, flattened in row-major order.
    pub fn i64(&self, name: &str) -> Vec<i64> {
        let t = self.tensor(name);
        assert_eq!(t.dtype(), DType::I64, "{name}");
        t.flatten_all().unwrap().to_vec1().unwrap()
    }

    /// A one-number `config.*` entry.
    pub fn config(&self, name: &str) -> usize {
        let v = self.i64(&format!("config.{name}"));
        assert_eq!(v.len(), 1, "config.{name}");
        v[0] as usize
    }

    /// A list-valued `config.*` entry.
    pub fn config_list(&self, name: &str) -> Vec<i64> {
        self.i64(&format!("config.{name}"))
    }
}

/// How close is close enough: an element passes when
/// `|ours - golden| <= abs + rel * |golden|`.
#[derive(Clone, Copy, Debug)]
pub struct Tol {
    pub abs: f32,
    pub rel: f32,
}

impl Tol {
    pub const fn new(abs: f32, rel: f32) -> Tol {
        Tol { abs, rel }
    }
}

/// How `ours` differs from `golden`.
#[derive(Clone, Debug)]
pub struct Report {
    pub name: String,
    pub n: usize,
    pub max_abs: f32,
    /// The largest `|ours - golden| / max(|golden|, 1e-3)`.
    pub max_rel: f32,
    /// Index of the element that fails by the most (or differs by the most,
    /// if none fails).
    pub worst: usize,
    pub failures: usize,
    /// Rows (of `row_len`) whose largest element is the same in both, and
    /// the number of rows. Only set by [`compare_logits`].
    pub argmax: Option<(usize, usize)>,
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: {} values, max abs diff {:.3e}, max rel diff {:.3e}",
            self.name, self.n, self.max_abs, self.max_rel
        )?;
        if let Some((agree, rows)) = self.argmax {
            write!(f, ", argmax agrees in {agree}/{rows} rows")?;
        }
        Ok(())
    }
}

/// Compare two tensors, flattened. Prints the report (`--nocapture`) and
/// panics when any element is out of tolerance or the lengths differ.
pub fn compare(name: &str, ours: &[f32], golden: &[f32], tol: Tol) -> Report {
    let r = report(name, ours, golden, tol);
    eprintln!("{r}");
    assert!(
        r.failures == 0,
        "{r}; {} values out of tolerance {tol:?}, worst at {} (ours {}, golden {})",
        r.failures,
        r.worst,
        ours[r.worst],
        golden[r.worst]
    );
    r
}

/// Like [`compare`] for logits: `rows` of `row_len` values. Also checks that
/// each row's largest logit is at the same token, except where the golden's
/// top two logits are within the absolute tolerance of each other (a tie).
pub fn compare_logits(
    name: &str,
    ours: &[f32],
    golden: &[f32],
    row_len: usize,
    tol: Tol,
) -> Report {
    for (whose, logits) in [("ours", ours), ("expected", golden)] {
        assert!(
            logits.iter().all(|x| x.is_finite()),
            "{name}: non-finite logits ({whose})"
        );
    }
    let mut r = report(name, ours, golden, tol);
    let (mut agree, mut rows) = (0, 0);
    for (o, g) in ours.chunks(row_len).zip(golden.chunks(row_len)) {
        rows += 1;
        let (go, gv) = argmax(g);
        let (oo, _) = argmax(o);
        let runner_up = g
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != go)
            .map(|(_, &v)| v)
            .fold(f32::NEG_INFINITY, f32::max);
        if go == oo || gv - runner_up <= 2.0 * tol.abs {
            agree += 1;
        }
    }
    r.argmax = Some((agree, rows));
    eprintln!("{r}");
    assert!(
        r.failures == 0 && agree == rows,
        "{r}; {} values out of tolerance {tol:?}",
        r.failures
    );
    r
}

fn argmax(v: &[f32]) -> (usize, f32) {
    v.iter().copied().enumerate().fold(
        (0, f32::NEG_INFINITY),
        |b, (i, x)| if x > b.1 { (i, x) } else { b },
    )
}

fn report(name: &str, ours: &[f32], golden: &[f32], tol: Tol) -> Report {
    assert_eq!(
        ours.len(),
        golden.len(),
        "{name}: {} values, the golden has {}",
        ours.len(),
        golden.len()
    );
    let mut r = Report {
        name: name.to_string(),
        n: ours.len(),
        max_abs: 0.0,
        max_rel: 0.0,
        worst: 0,
        failures: 0,
        argmax: None,
    };
    let mut worst_excess = f32::NEG_INFINITY;
    for (i, (&o, &g)) in ours.iter().zip(golden).enumerate() {
        let d = (o - g).abs();
        // NaN compares false everywhere: count it as a failure
        let excess = if d.is_nan() {
            f32::INFINITY
        } else {
            d - (tol.abs + tol.rel * g.abs())
        };
        if excess > 0.0 || d.is_nan() {
            r.failures += 1;
        }
        if excess > worst_excess {
            worst_excess = excess;
            r.worst = i;
        }
        r.max_abs = r.max_abs.max(d);
        r.max_rel = r.max_rel.max(d / g.abs().max(1e-3));
    }
    r
}
