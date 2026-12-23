//! Test hooks on the kernel calls: record what each was given and what it
//! gave (so a test can check the arithmetic in f64, launch by launch), and
//! make a kernel that declines the work an error instead of a silent fall
//! back to candle's ops. Both are off unless a test turns them on, and cost
//! an atomic load per call then.

use candle_core::quantized::{QMatMul, QTensor};
use candle_core::{DType, Device, Result, Tensor, bail};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

/// One argument or result of a call, copied to host memory.
#[derive(Clone, Debug)]
pub enum Value {
    /// A float tensor (F32, F16 or BF16, as f32) with its shape.
    F32(Vec<usize>, Vec<f32>),
    /// A U32 tensor with its shape.
    U32(Vec<usize>, Vec<u32>),
    /// A weight matrix (or stack of them), dequantized, with its shape and
    /// the name of its type in the file.
    Weights(Vec<usize>, Vec<f32>, String),
    /// A scalar.
    Num(f64),
    /// The op of an elementwise call.
    Elem(crate::qwen4::Op),
    /// An absent optional argument, or a result that is nothing.
    None,
}

/// One call.
#[derive(Clone, Debug)]
pub struct Record {
    /// The function's name.
    pub name: &'static str,
    /// The arguments before the call.
    pub args: Vec<Value>,
    /// The same arguments after it (a kernel updates state in place).
    pub after: Vec<Value>,
    /// What it returned.
    pub out: Vec<Value>,
}

static STRICT: AtomicBool = AtomicBool::new(false);
static RECORDING: AtomicBool = AtomicBool::new(false);
static RECORDS: Mutex<Vec<Record>> = Mutex::new(Vec::new());

/// With `on`, a kernel that declines work it was asked to do is an error.
pub fn set_strict(on: bool) {
    STRICT.store(on, Ordering::Relaxed);
}

/// Note that the kernel `name` was wanted and did not do the work: an error
/// in strict mode (and nothing otherwise).
pub fn refused(name: &str) -> Result<()> {
    if STRICT.load(Ordering::Relaxed) {
        bail!("strict kernels: {name} refused the work, which would fall back to other arithmetic");
    }
    Ok(())
}

/// Start recording calls, dropping what was recorded before.
pub fn start() {
    RECORDS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clear();
    RECORDING.store(true, Ordering::Relaxed);
}

/// Stop recording and give the calls made since [`start`], in order.
pub fn take() -> Vec<Record> {
    RECORDING.store(false, Ordering::Relaxed);
    std::mem::take(&mut *RECORDS.lock().unwrap_or_else(PoisonError::into_inner))
}

/// What can be recorded.
pub trait Capture {
    fn capture(&self) -> Result<Value>;
}

impl<T: Capture + ?Sized> Capture for &T {
    fn capture(&self) -> Result<Value> {
        (**self).capture()
    }
}

impl<T: Capture> Capture for Option<T> {
    fn capture(&self) -> Result<Value> {
        self.as_ref().map_or(Ok(Value::None), Capture::capture)
    }
}

impl Capture for Tensor {
    fn capture(&self) -> Result<Value> {
        let shape = self.dims().to_vec();
        let flat = self.flatten_all()?;
        Ok(match self.dtype() {
            DType::U32 => Value::U32(shape, flat.to_vec1()?),
            _ => Value::F32(shape, flat.to_dtype(DType::F32)?.to_vec1()?),
        })
    }
}

impl Capture for QTensor {
    fn capture(&self) -> Result<Value> {
        let data = self.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1()?;
        let name = format!("{:?}", self.dtype());
        Ok(Value::Weights(self.shape().dims().to_vec(), data, name))
    }
}

impl Capture for QMatMul {
    fn capture(&self) -> Result<Value> {
        match self {
            QMatMul::QTensor(q) => q.capture(),
            QMatMul::Tensor(t) | QMatMul::TensorF16(t) => {
                let data = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?;
                Ok(Value::Weights(t.dims().to_vec(), data, "F32".into()))
            }
        }
    }
}

impl Capture for f32 {
    fn capture(&self) -> Result<Value> {
        Ok(Value::Num(f64::from(*self)))
    }
}

impl Capture for usize {
    fn capture(&self) -> Result<Value> {
        Ok(Value::Num(*self as f64))
    }
}

impl Capture for bool {
    fn capture(&self) -> Result<Value> {
        Ok(Value::Num(f64::from(u8::from(*self))))
    }
}

impl Capture for crate::qwen4::Op {
    fn capture(&self) -> Result<Value> {
        Ok(Value::Elem(*self))
    }
}

/// What a recorded call may return.
pub trait Results {
    fn results(&self) -> Result<Vec<Value>>;
}

impl Results for Tensor {
    fn results(&self) -> Result<Vec<Value>> {
        Ok(vec![self.capture()?])
    }
}

impl Results for () {
    fn results(&self) -> Result<Vec<Value>> {
        Ok(Vec::new())
    }
}

impl Results for (Tensor, Tensor) {
    fn results(&self) -> Result<Vec<Value>> {
        Ok(vec![self.0.capture()?, self.1.capture()?])
    }
}

impl Results for crate::Routing {
    fn results(&self) -> Result<Vec<Value>> {
        Ok(vec![self.ids.capture()?, self.weights.capture()?])
    }
}

/// Run the call `name` of `args`: record it if recording, and treat a `None`
/// (declined) as [`refused`].
pub fn run<R: Results>(
    name: &'static str,
    args: &[&dyn Capture],
    call: impl FnOnce() -> Result<Option<R>>,
) -> Result<Option<R>> {
    let capture = || args.iter().map(|a| a.capture()).collect::<Result<Vec<_>>>();
    let recording = RECORDING.load(Ordering::Relaxed);
    let before = if recording { capture()? } else { Vec::new() };
    let out = call()?;
    let Some(result) = &out else {
        refused(name)?;
        return Ok(out);
    };
    if recording {
        let record = Record {
            name,
            args: before,
            after: capture()?,
            out: result.results()?,
        };
        RECORDS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(record);
    }
    Ok(out)
}
