//! The tensors of a PyTorch `state_dict` file (`pytorch_model.bin`): a zip
//! with a pickle that names them and one entry of raw bytes for each.
//!
//! candle's pickle reader isn't used: a crafted file makes it panic (a tensor
//! with too few arguments) or run out of memory or stack (values copied
//! through the memo, or nested without end). This one reads only what
//! `torch.save` writes for a dictionary of tensors. It holds values in memory
//! linear in the pickle's size, which is bounded, and nests them no deeper
//! than [`MAX_DEPTH`].

use crate::error::{Result, model_err};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use zip::ZipArchive;

const MAX_FILE: u64 = 512 << 20;
const MAX_PICKLE: u64 = 4 << 20;
const MAX_ENTRIES: usize = 8192;
const MAX_DEPTH: usize = 16;
const MAX_DIMS: usize = 8;

#[derive(Clone)]
enum Value {
    None,
    Bool,
    Int(u64),
    /// A float, or a negative integer: nothing read here is one.
    Other,
    Str(Rc<str>),
    Global(Rc<str>),
    Mark,
    Tuple(Rc<[Value]>, usize),
    /// An index into the dictionaries, so that they can't nest in memory.
    Dict(usize),
    List,
    Storage(Rc<Storage>),
    Tensor(Rc<Entry>),
}

struct Storage {
    key: Rc<str>,
    width: u64,
    half: bool,
    len: u64,
}

struct Entry {
    storage: Rc<Storage>,
    offset: u64,
    shape: Vec<usize>,
}

fn depth(v: &Value) -> usize {
    match v {
        Value::Tuple(_, d) => *d,
        _ => 0,
    }
}

#[derive(Default)]
struct Machine {
    stack: Vec<Value>,
    memo: HashMap<u32, Value>,
    dicts: Vec<Vec<(Rc<str>, Value)>>,
}

const BAD: &str = "not a state_dict this reads";

impl Machine {
    fn pop(&mut self) -> Result<Value> {
        match self.stack.pop() {
            Some(Value::Mark) | None => model_err(BAD),
            Some(v) => Ok(v),
        }
    }

    fn above_mark(&mut self) -> Result<Vec<Value>> {
        let Some(at) = self.stack.iter().rposition(|v| matches!(v, Value::Mark)) else {
            return model_err(BAD);
        };
        let items = self.stack.split_off(at + 1);
        self.stack.pop();
        Ok(items)
    }

    fn tuple(&mut self, items: Vec<Value>) -> Result<()> {
        let d = 1 + items.iter().map(depth).max().unwrap_or(0);
        if d > MAX_DEPTH {
            return model_err(BAD);
        }
        self.stack.push(Value::Tuple(items.into(), d));
        Ok(())
    }

    fn set_items(&mut self, items: Vec<Value>) -> Result<()> {
        let Some(&Value::Dict(at)) = self.stack.last() else {
            return model_err(BAD);
        };
        if !items.len().is_multiple_of(2) {
            return model_err(BAD);
        }
        let mut items = items.into_iter();
        while let (Some(key), Some(value)) = (items.next(), items.next()) {
            let Value::Str(key) = key else {
                return model_err(BAD);
            };
            self.dicts[at].push((key, value));
        }
        Ok(())
    }

    fn new_dict(&mut self) {
        self.stack.push(Value::Dict(self.dicts.len()));
        self.dicts.push(Vec::new());
    }

    /// The only calls a `state_dict` makes. Nothing is ever run.
    fn reduce(&mut self) -> Result<()> {
        let args = self.pop()?;
        let callable = self.pop()?;
        let (Value::Global(name), Value::Tuple(args, _)) = (callable, args) else {
            return model_err(BAD);
        };
        match &*name {
            "collections.OrderedDict" if args.is_empty() => self.new_dict(),
            "torch._utils._rebuild_tensor_v2" => {
                let tensor = rebuild(&args)?;
                self.stack.push(Value::Tensor(Rc::new(tensor)));
            }
            "torch._utils._rebuild_parameter" => match args.first() {
                Some(t @ Value::Tensor(_)) => self.stack.push(t.clone()),
                _ => return model_err(BAD),
            },
            _ => return model_err(format!("the pickle asks for {name:.80}, which isn't run")),
        }
        Ok(())
    }

    fn persistent(&mut self) -> Result<()> {
        let Value::Tuple(id, _) = self.pop()? else {
            return model_err(BAD);
        };
        let [
            Value::Str(kind),
            Value::Global(class),
            Value::Str(key),
            Value::Str(_),
            Value::Int(len),
        ] = &*id
        else {
            return model_err(BAD);
        };
        let (width, half) = match &**class {
            "torch.FloatStorage" => (4, false),
            "torch.HalfStorage" => (2, true),
            other => return model_err(format!("unsupported storage {other:.80}")),
        };
        if &**kind != "storage" {
            return model_err(BAD);
        }
        self.stack.push(Value::Storage(Rc::new(Storage {
            key: key.clone(),
            width,
            half,
            len: *len,
        })));
        Ok(())
    }
}

fn ints(v: &Value) -> Result<Vec<u64>> {
    match v {
        Value::Tuple(items, _) if items.len() <= MAX_DIMS => items
            .iter()
            .map(|i| match i {
                Value::Int(n) => Ok(*n),
                _ => model_err(BAD),
            })
            .collect(),
        _ => model_err(BAD),
    }
}

/// `(storage, offset, size, stride, requires_grad, hooks)`, row-major only.
fn rebuild(args: &[Value]) -> Result<Entry> {
    let [
        Value::Storage(storage),
        Value::Int(offset),
        size,
        stride,
        ..,
    ] = args
    else {
        return model_err(BAD);
    };
    let (size, stride) = (ints(size)?, ints(stride)?);
    let mut count = 1u64;
    if size.len() != stride.len() {
        return model_err(BAD);
    }
    for (&d, &s) in size.iter().zip(&stride).rev() {
        if d > 1 && s != count {
            return model_err("a tensor isn't stored row by row");
        }
        count = match count.checked_mul(d) {
            Some(n) if n <= storage.len => n,
            _ => return model_err("a tensor is larger than its storage"),
        };
    }
    if offset
        .checked_add(count)
        .is_none_or(|end| end > storage.len)
    {
        return model_err("a tensor lies outside its storage");
    }
    Ok(Entry {
        storage: storage.clone(),
        offset: *offset,
        shape: size.iter().map(|&d| d as usize).collect(),
    })
}

fn take<const N: usize>(data: &mut &[u8]) -> Result<[u8; N]> {
    match data.split_first_chunk::<N>() {
        Some((head, rest)) => {
            *data = rest;
            Ok(*head)
        }
        None => model_err("the pickle ends too soon"),
    }
}

fn text<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a str> {
    let Some((head, rest)) = data.split_at_checked(n) else {
        return model_err("the pickle ends too soon");
    };
    *data = rest;
    std::str::from_utf8(head).or_else(|_| model_err(BAD))
}

fn line<'a>(data: &mut &'a [u8]) -> Result<&'a str> {
    let Some(n) = data.iter().take(256).position(|&b| b == b'\n') else {
        return model_err(BAD);
    };
    let s = text(data, n)?;
    *data = &data[1..];
    Ok(s)
}

fn parse(mut data: &[u8]) -> Result<HashMap<String, Rc<Entry>>> {
    let data = &mut data;
    let mut m = Machine::default();
    loop {
        if m.stack.len() > 4 * MAX_ENTRIES || m.memo.len() > 8 * MAX_ENTRIES {
            return model_err("the pickle holds too much");
        }
        match take::<1>(data)?[0] {
            // PROTO, FRAME
            0x80 => drop(take::<1>(data)?),
            0x95 => drop(take::<8>(data)?),
            b'}' => m.new_dict(),
            b']' => m.stack.push(Value::List),
            b')' => m.tuple(Vec::new())?,
            b'(' => m.stack.push(Value::Mark),
            b'N' => m.stack.push(Value::None),
            0x88 | 0x89 => m.stack.push(Value::Bool),
            b'K' => {
                let n = take::<1>(data)?[0];
                m.stack.push(Value::Int(n.into()));
            }
            b'M' => {
                let n = u16::from_le_bytes(take(data)?);
                m.stack.push(Value::Int(n.into()));
            }
            b'J' => {
                let n = i32::from_le_bytes(take(data)?);
                m.stack
                    .push(u64::try_from(n).map_or(Value::Other, Value::Int));
            }
            0x8a => {
                let n = usize::from(take::<1>(data)?[0]);
                let mut v = [0u8; 8];
                for i in 0..n {
                    let b = take::<1>(data)?[0];
                    match v.get_mut(i) {
                        Some(slot) => *slot = b,
                        None => return model_err(BAD),
                    }
                }
                let negative = (1..=8).contains(&n) && v[n - 1] & 0x80 != 0;
                m.stack.push(if negative {
                    Value::Other
                } else {
                    Value::Int(u64::from_le_bytes(v))
                });
            }
            b'G' => {
                take::<8>(data)?;
                m.stack.push(Value::Other);
            }
            b'X' => {
                let n = u32::from_le_bytes(take(data)?) as usize;
                let s = text(data, n)?;
                m.stack.push(Value::Str(s.into()));
            }
            0x8c => {
                let n = usize::from(take::<1>(data)?[0]);
                let s = text(data, n)?;
                m.stack.push(Value::Str(s.into()));
            }
            b'c' => {
                let (module, name) = (line(data)?, line(data)?);
                m.stack
                    .push(Value::Global(format!("{module}.{name}").into()));
            }
            0x93 => {
                let (name, module) = (m.pop()?, m.pop()?);
                let (Value::Str(module), Value::Str(name)) = (module, name) else {
                    return model_err(BAD);
                };
                if module.len() + name.len() > 256 {
                    return model_err(BAD);
                }
                m.stack
                    .push(Value::Global(format!("{module}.{name}").into()));
            }
            op @ (b'q' | b'r' | 0x94) => {
                let at = match op {
                    b'q' => take::<1>(data)?[0].into(),
                    b'r' => u32::from_le_bytes(take(data)?),
                    _ => m.memo.len() as u32,
                };
                let Some(v) = m.stack.last() else {
                    return model_err(BAD);
                };
                m.memo.insert(at, v.clone());
            }
            op @ (b'h' | b'j') => {
                let at = if op == b'h' {
                    take::<1>(data)?[0].into()
                } else {
                    u32::from_le_bytes(take(data)?)
                };
                match m.memo.get(&at) {
                    Some(v) => m.stack.push(v.clone()),
                    None => return model_err(BAD),
                }
            }
            b't' => {
                let items = m.above_mark()?;
                m.tuple(items)?;
            }
            op @ (0x85..=0x87) => {
                let n = usize::from(op - 0x84);
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(m.pop()?);
                }
                items.reverse();
                m.tuple(items)?;
            }
            b'R' => m.reduce()?,
            b'Q' => m.persistent()?,
            b's' => {
                let (value, key) = (m.pop()?, m.pop()?);
                m.set_items(vec![key, value])?;
            }
            b'u' => {
                let items = m.above_mark()?;
                m.set_items(items)?;
            }
            b'a' => drop(m.pop()?),
            b'e' => drop(m.above_mark()?),
            // BUILD: only the `_metadata` an OrderedDict carries
            b'b' => {
                m.pop()?;
                if !matches!(m.stack.last(), Some(Value::Dict(_))) {
                    return model_err(BAD);
                }
            }
            b'.' => break,
            op => return model_err(format!("unsupported pickle opcode {op:#x}")),
        }
    }
    let Value::Dict(at) = m.pop()? else {
        return model_err(BAD);
    };
    let mut out = HashMap::new();
    for (name, value) in m.dicts.swap_remove(at) {
        if let Value::Tensor(t) = value {
            out.insert(name.to_string(), t);
        }
        if out.len() > MAX_ENTRIES {
            return model_err("too many tensors");
        }
    }
    Ok(out)
}

/// An opened checkpoint: the tensors' names and shapes; their bytes are read
/// one at a time.
pub(super) struct Checkpoint {
    path: PathBuf,
    /// What the pickle's name has in front of `data.pkl`.
    prefix: String,
    tensors: HashMap<String, Rc<Entry>>,
}

fn open_zip(path: &Path) -> Result<ZipArchive<BufReader<File>>> {
    let fail = |e: &dyn std::fmt::Display| crate::Error::Model(format!("pytorch_model.bin: {e}"));
    let file = File::open(path).map_err(|e| fail(&e))?;
    let len = file.metadata().map_err(|e| fail(&e))?.len();
    if len > MAX_FILE {
        return model_err(format!("pytorch_model.bin is too large ({len} bytes)"));
    }
    ZipArchive::new(BufReader::new(file)).map_err(|e| fail(&e))
}

impl Checkpoint {
    pub fn open(path: &Path) -> Result<Checkpoint> {
        let mut zip = open_zip(path)?;
        let fail =
            |e: &dyn std::fmt::Display| crate::Error::Model(format!("pytorch_model.bin: {e}"));
        let mut found = None;
        for i in 0..zip.len() {
            let entry = zip.by_index_raw(i).map_err(|e| fail(&e))?;
            let name = entry.name().map_err(|e| fail(&e))?;
            if let Some(prefix) = name.strip_suffix("data.pkl")
                && (prefix.is_empty() || prefix.ends_with('/'))
                && found.replace(prefix.to_string()).is_some()
            {
                return model_err("pytorch_model.bin holds more than one pickle");
            }
        }
        let Some(prefix) = found else {
            return model_err("pytorch_model.bin holds no data.pkl");
        };
        let entry = zip
            .by_name(&format!("{prefix}data.pkl"))
            .map_err(|e| fail(&e))?;
        let mut pickle = Vec::new();
        entry
            .take(MAX_PICKLE + 1)
            .read_to_end(&mut pickle)
            .map_err(|e| fail(&e))?;
        if pickle.len() as u64 > MAX_PICKLE {
            return model_err("pytorch_model.bin: the pickle is too large");
        }
        Ok(Checkpoint {
            path: path.to_path_buf(),
            prefix,
            tensors: parse(&pickle)?,
        })
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|t| t.shape.as_slice())
    }

    /// The values of `name`, which the caller has checked the shape of.
    pub fn read(&self, name: &str) -> Result<Vec<f32>> {
        let Some(t) = self.tensors.get(name) else {
            return model_err(format!("tensor {name} is missing"));
        };
        let fail = |e: &dyn std::fmt::Display| crate::Error::Model(format!("tensor {name}: {e}"));
        let mut zip = open_zip(&self.path)?;
        let key = &t.storage.key;
        let mut entry = zip
            .by_name(&format!("{}data/{key}", self.prefix))
            .map_err(|e| fail(&e))?;
        let width = t.storage.width;
        if t.storage.len.checked_mul(width) != Some(entry.size()) {
            return model_err(format!("tensor {name}: its storage has the wrong size"));
        }
        std::io::copy(
            &mut entry.by_ref().take(t.offset * width),
            &mut std::io::sink(),
        )
        .map_err(|e| fail(&e))?;
        let count: usize = t.shape.iter().product();
        let mut bytes = vec![0u8; count * width as usize];
        entry.read_exact(&mut bytes).map_err(|e| fail(&e))?;
        Ok(if t.storage.half {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| half::f16::from_le_bytes(*b).to_f32())
                .collect()
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(pickle: &[u8]) -> String {
        match parse(pickle) {
            Ok(_) => panic!("read {pickle:?}"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn hostile_pickles_are_errors() {
        // a call that would run code
        let why = refused(b"\x80\x02cos\nsystem\nX\x02\0\0\0id\x85R.");
        assert!(why.contains("os.system"), "{why}");
        // a tensor with too few arguments
        refused(b"\x80\x02}X\x01\0\0\0actorch._utils\n_rebuild_tensor_v2\n)Rs.");
        // nesting without end
        let mut deep = b"\x80\x02)".to_vec();
        deep.extend(std::iter::repeat_n(0x85, 100_000));
        deep.push(b'.');
        refused(&deep);
        // a value doubled over and over through the memo
        let mut bomb = b"\x80\x02)q\0".to_vec();
        for _ in 0..100 {
            bomb.extend(b"h\0h\0\x86q\0");
        }
        bomb.push(b'.');
        refused(&bomb);
        // a string longer than the file
        refused(b"\x80\x02X\xff\xff\xff\xff.");
        // a stack without end
        refused(&vec![b'N'; 100_000]);
        refused(b"\x80\x02.");
        refused(b"");
    }

    /// Every one-byte change and truncation of a real pickle reads or fails,
    /// without a panic.
    #[test]
    fn damaged_checkpoints_do_not_panic() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/goldens/orpheus/bin/pytorch_model.bin");
        let mut zip = open_zip(&path).unwrap();
        let name = zip
            .file_names()
            .filter_map(|n| n.ok())
            .find(|n| n.ends_with("data.pkl"))
            .unwrap()
            .into_owned();
        let mut pickle = Vec::new();
        zip.by_name(&name)
            .unwrap()
            .read_to_end(&mut pickle)
            .unwrap();
        assert!(!parse(&pickle).unwrap().is_empty());
        for at in 0..pickle.len() {
            let _ = parse(&pickle[..at]);
            for with in [0, b'h', b'R', b'Q', 0x85, 0xff] {
                let mut bad = pickle.clone();
                bad[at] = with;
                let _ = parse(&bad);
            }
        }
    }
}
