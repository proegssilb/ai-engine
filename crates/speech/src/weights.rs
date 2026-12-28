//! Safetensors, read in safe code: the headers first, then one tensor at a
//! time, converted while it is read. Loading needs about one tensor of host
//! memory above what the loaded model holds.

use crate::error::{Error, Result, model_err};
use candle_core::{DType, Device, Tensor};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const SINGLE: &str = "model.safetensors";
const INDEX: &str = "model.safetensors.index.json";
const MAX_HEADER: u64 = 64 << 20;
const MAX_JSON: u64 = 64 << 20;

/// What a model needs, for placement. Read from the configs and the weight
/// files' headers alone.
#[derive(Debug, Clone, Copy, Default)]
pub struct Memory {
    /// The loaded weights, where the model runs.
    pub weights_bytes: u64,
    /// Its KV cache there, for a model that keeps one between requests.
    pub context_bytes: u64,
    /// Weights that stay in RAM beside a model on a GPU.
    pub ram_bytes: u64,
    /// The most one request adds while it runs, not counting a GPU's driver
    /// context, or for a transcription its features (Whisper's are
    /// 400 bytes a second of audio for each mel bin).
    pub working_bytes: u64,
}

/// Reads a JSON file of at most [`MAX_JSON`] bytes; `None` if it isn't there.
pub(crate) fn read_json(path: &Path) -> Result<Option<Value>> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let len = match std::fs::metadata(path) {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return model_err(format!("{name}: {e}")),
    };
    if len > MAX_JSON {
        return model_err(format!("{name} is too large ({len} bytes)"));
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => return model_err(format!("{name}: {e}")),
    };
    match serde_json::from_slice(&bytes) {
        Ok(v) => Ok(Some(v)),
        Err(e) => model_err(format!("{name}: {e}")),
    }
}

struct Entry {
    file: usize,
    dtype: String,
    shape: Vec<usize>,
    /// Absolute byte range in the file.
    start: u64,
}

/// The tensors of a model directory, from the headers alone.
pub(crate) struct Weights {
    files: Vec<PathBuf>,
    tensors: HashMap<String, Entry>,
}

/// A shard name from the index: a plain `*.safetensors` file in the model's
/// directory, never a path.
fn plain_name(name: &str) -> bool {
    name.ends_with(".safetensors")
        && !name.starts_with('.')
        && !name.contains(['/', '\\', '\0', ':'])
}

/// What a model directory's weights are, from the safetensors headers alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Info {
    /// Values over every tensor.
    pub parameters: u64,
    /// The type most of them are stored as (`F32`, `F16`, `BF16`).
    pub dtype: String,
}

/// [`Info`] of the model in `dir`.
pub fn info(dir: &Path) -> Result<Info> {
    let weights = Weights::open(dir)?;
    let mut parameters = 0u64;
    let mut by_dtype: HashMap<&str, u64> = HashMap::new();
    for e in weights.tensors.values() {
        let n = e
            .shape
            .iter()
            .fold(1u64, |n, &d| n.saturating_mul(d as u64));
        parameters = parameters.saturating_add(n);
        let count: &mut u64 = by_dtype.entry(&e.dtype).or_default();
        *count = count.saturating_add(n);
    }
    let dtype = by_dtype
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(a.0)))
        .map(|(t, _)| t.to_string())
        .unwrap_or_default();
    Ok(Info { parameters, dtype })
}

impl Weights {
    pub fn open(dir: &Path) -> Result<Weights> {
        // tensor name -> shard, for a sharded model
        let mut wanted: Option<HashMap<String, String>> = None;
        let names: Vec<String> = if dir.join(SINGLE).exists() {
            vec![SINGLE.to_string()]
        } else {
            let Some(index) = read_json(&dir.join(INDEX))? else {
                return model_err(format!("no {SINGLE} or {INDEX}"));
            };
            let Some(map) = index.get("weight_map").and_then(Value::as_object) else {
                return model_err(format!("{INDEX}: no weight_map"));
            };
            let mut shards = BTreeSet::new();
            let mut by_tensor = HashMap::new();
            for (tensor, file) in map {
                let Some(file) = file.as_str().filter(|f| plain_name(f)) else {
                    return model_err(format!("{INDEX}: bad shard name {file}"));
                };
                shards.insert(file.to_string());
                by_tensor.insert(tensor.clone(), file.to_string());
            }
            wanted = Some(by_tensor);
            shards.into_iter().collect()
        };

        let mut files = Vec::new();
        let mut tensors = HashMap::new();
        for (file, name) in names.iter().enumerate() {
            let path = dir.join(name);
            for (tensor, mut entry) in read_header(&path)? {
                if let Some(wanted) = &wanted
                    && wanted.get(&tensor) != Some(name)
                {
                    continue;
                }
                entry.file = file;
                tensors.insert(tensor, entry);
            }
            files.push(path);
        }
        if let Some(wanted) = &wanted
            && let Some(missing) = wanted.keys().find(|t| !tensors.contains_key(*t))
        {
            return model_err(format!(
                "tensor {missing} is not in the shard the index names"
            ));
        }
        Ok(Weights { files, tensors })
    }

    /// The tensors of one safetensors file.
    pub fn open_file(path: &Path) -> Result<Weights> {
        let tensors = read_header(path)?.into_iter().collect();
        Ok(Weights {
            files: vec![path.to_path_buf()],
            tensors,
        })
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|e| e.shape.as_slice())
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Checks that `name` exists with `shape` and a float type this crate
    /// reads.
    pub fn check(&self, name: &str, shape: &[usize]) -> Result<()> {
        self.entry(name, shape).map(|_| ())
    }

    fn entry(&self, name: &str, shape: &[usize]) -> Result<&Entry> {
        let Some(e) = self.tensors.get(name) else {
            return model_err(format!("tensor {name} is missing"));
        };
        if e.shape != shape {
            return model_err(format!(
                "tensor {name} has shape {:?}, expected {shape:?}",
                e.shape
            ));
        }
        if !matches!(e.dtype.as_str(), "F32" | "F16" | "BF16") {
            return model_err(format!("tensor {name} has unsupported type {}", e.dtype));
        }
        Ok(e)
    }

    /// Reads one tensor as `dtype` (F32 or F16) onto `device`.
    pub fn load(
        &self,
        name: &str,
        shape: &[usize],
        dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let e = self.entry(name, shape)?;
        let io = |err: std::io::Error| Error::Model(format!("tensor {name}: {err}"));
        let mut file = File::open(&self.files[e.file]).map_err(io)?;
        file.seek(SeekFrom::Start(e.start)).map_err(io)?;
        let count: usize = shape.iter().product();
        let cpu = match dtype {
            DType::F16 => {
                let v: Vec<half::f16> =
                    read_values(&mut file, count, &e.dtype, |x| x, half::f16::from_f32)
                        .map_err(io)?;
                Tensor::from_vec(v, shape, &Device::Cpu)?
            }
            _ => {
                let v: Vec<f32> = read_values(&mut file, count, &e.dtype, half::f16::to_f32, |x| x)
                    .map_err(io)?;
                Tensor::from_vec(v, shape, &Device::Cpu)?
            }
        };
        Ok(if device.is_cpu() {
            cpu
        } else {
            cpu.to_device(device)?
        })
    }
}

/// Reads `count` little-endian floats of type `stored`, converting chunk by
/// chunk so that only the result is held. `half` maps a stored F16 to the
/// output, `wide` a stored F32 or BF16.
fn read_values<T: Copy>(
    file: &mut File,
    count: usize,
    stored: &str,
    half: impl Fn(half::f16) -> T,
    wide: impl Fn(f32) -> T,
) -> std::io::Result<Vec<T>> {
    let width = if stored == "F32" { 4 } else { 2 };
    let mut out = Vec::with_capacity(count);
    let mut buf = vec![0u8; 1 << 20];
    let mut left = count * width;
    while left > 0 {
        let n = left.min(buf.len());
        let chunk = &mut buf[..n];
        file.read_exact(chunk)?;
        match stored {
            "F32" => out.extend(
                chunk
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| wide(f32::from_le_bytes(*b))),
            ),
            "F16" => out.extend(
                chunk
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| half(half::f16::from_le_bytes(*b))),
            ),
            _ => out.extend(
                chunk
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| wide(half::bf16::from_le_bytes(*b).to_f32())),
            ),
        }
        left -= n;
    }
    Ok(out)
}

fn read_header(path: &Path) -> Result<Vec<(String, Entry)>> {
    let shown = path.file_name().unwrap_or_default().to_string_lossy();
    let fail = |what: &str| Error::Model(format!("{shown}: {what}"));
    let mut file = File::open(path).map_err(|e| fail(&e.to_string()))?;
    let file_len = file.metadata().map_err(|e| fail(&e.to_string()))?.len();
    let mut len = [0u8; 8];
    file.read_exact(&mut len)
        .map_err(|_| fail("too short to be safetensors"))?;
    let len = u64::from_le_bytes(len);
    if len > MAX_HEADER || len > file_len.saturating_sub(8) {
        return Err(fail("bad header length"));
    }
    let mut header = vec![0u8; len as usize];
    file.read_exact(&mut header)
        .map_err(|e| fail(&e.to_string()))?;
    let header: serde_json::Map<String, Value> =
        serde_json::from_slice(&header).map_err(|e| fail(&format!("bad header: {e}")))?;
    let data = 8 + len;
    let mut out = Vec::with_capacity(header.len());
    for (name, v) in header {
        if name == "__metadata__" {
            continue;
        }
        let bad = || fail(&format!("bad entry for {name}"));
        let dtype = v.get("dtype").and_then(Value::as_str).ok_or_else(bad)?;
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(Value::as_array)
            .and_then(|a| {
                a.iter()
                    .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
                    .collect()
            })
            .ok_or_else(bad)?;
        let offsets = v.get("data_offsets").and_then(Value::as_array);
        let offset = |i: usize| offsets.and_then(|o| o.get(i)).and_then(Value::as_u64);
        let (start, end) = (offset(0).ok_or_else(bad)?, offset(1).ok_or_else(bad)?);
        if start > end || end > file_len - data {
            return Err(fail(&format!("{name} lies outside the file")));
        }
        let width: Option<u64> = match dtype {
            "F32" => Some(4),
            "F16" | "BF16" => Some(2),
            _ => None, // refused if the model needs it
        };
        if let Some(width) = width {
            let size = shape
                .iter()
                .try_fold(width, |n, &d| n.checked_mul(d as u64));
            if size != Some(end - start) {
                return Err(fail(&format!("{name}: size does not match its shape")));
            }
        }
        let entry = Entry {
            file: 0,
            dtype: dtype.to_string(),
            shape,
            start: data + start,
        };
        out.push((name, entry));
    }
    Ok(out)
}

#[cfg(test)]
mod info_tests {
    use super::*;

    /// Types this crate doesn't read have no size check, so their shapes can
    /// say anything.
    #[test]
    fn huge_shapes_do_not_overflow() {
        let dir = std::env::temp_dir().join(format!("aie-speech-{}-huge", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let entry = format!(
            r#"{{"dtype":"I64","shape":[{}],"data_offsets":[0,0]}}"#,
            u64::MAX
        );
        let header = format!(r#"{{"a":{entry},"b":{entry}}}"#);
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header.bytes());
        std::fs::write(dir.join(SINGLE), file).unwrap();
        let got = info(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        let got = got.unwrap();
        assert_eq!((got.parameters, got.dtype.as_str()), (u64::MAX, "I64"));
    }
}
