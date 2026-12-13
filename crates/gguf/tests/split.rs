//! Opening split models: every part must agree with the first.

#![forbid(unsafe_code)]

use aie_gguf::write::Writer;
use aie_gguf::{GgmlType, Value, open_shards};
use std::path::{Path, PathBuf};

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dir(name: &str) -> Dir {
    let d = std::env::temp_dir().join(format!("aie-split-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    Dir(d)
}

/// Write a part with the given split keys (None leaves a key out).
fn part(path: &Path, count: Option<u16>, no: Option<u16>, tensor: &str) {
    let mut w = Writer::new().str("general.architecture", "x");
    if let Some(c) = count {
        w = w.kv("split.count", Value::U16(c));
    }
    if let Some(n) = no {
        w = w.kv("split.no", Value::U16(n));
    }
    w.tensor(tensor, GgmlType::F32, &[4])
        .write_header_file(path)
        .unwrap();
}

fn err(first: &Path) -> String {
    open_shards(first, false).unwrap_err().to_string()
}

#[test]
fn a_whole_split_model_opens() {
    let d = dir("ok");
    let first = d.0.join("m-00001-of-00002.gguf");
    part(&first, Some(2), Some(0), "a");
    part(&d.0.join("m-00002-of-00002.gguf"), Some(2), Some(1), "b");
    let s = open_shards(&first, false).unwrap();
    assert_eq!(s.len(), 2);
    assert_eq!(s[1].gguf.tensors[0].name, "b");
}

#[test]
fn an_unsplit_file_is_one_shard() {
    let d = dir("one");
    let p = d.0.join("m.gguf");
    part(&p, None, None, "a");
    assert_eq!(open_shards(&p, false).unwrap().len(), 1);
    part(&p, Some(1), None, "a");
    assert_eq!(open_shards(&p, false).unwrap().len(), 1);
}

#[test]
fn a_later_part_never_passes_for_a_whole_model() {
    let d = dir("later");
    let p = d.0.join("m-00002-of-00002.gguf");
    part(&p, Some(2), Some(1), "b");
    assert!(err(&p).contains("open the first part"), "{}", err(&p));
    // Part number without a count, or a count of 1 with a later part number.
    part(&p, None, Some(1), "b");
    assert!(err(&p).contains("unusable split keys"), "{}", err(&p));
    part(&p, Some(1), Some(1), "b");
    assert!(err(&p).contains("unusable split keys"), "{}", err(&p));
}

#[test]
fn parts_must_agree_on_the_count() {
    let d = dir("mixed");
    let first = d.0.join("m-00001-of-00002.gguf");
    let second = d.0.join("m-00002-of-00002.gguf");
    part(&first, Some(2), Some(0), "a");
    part(&second, Some(3), Some(1), "b");
    assert!(err(&first).contains("part 2 of 3"), "{}", err(&first));
    part(&second, None, Some(1), "b");
    assert!(
        err(&first).contains("unusable split keys"),
        "{}",
        err(&first)
    );
    std::fs::remove_file(&second).unwrap();
    assert!(err(&first).contains("part 2 of 2"), "{}", err(&first));
}

#[test]
fn absurd_counts_are_refused() {
    let d = dir("huge");
    let first = d.0.join("m-00001-of-60000.gguf");
    part(&first, Some(60000), Some(0), "a");
    assert!(
        err(&first).contains("more than the 1024"),
        "{}",
        err(&first)
    );
}
