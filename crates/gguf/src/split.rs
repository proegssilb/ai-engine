//! Models split across several GGUF files (`NAME-00001-of-00003.gguf`), as
//! llama.cpp's `gguf-split` writes them and Hugging Face repos ship anything
//! over a few tens of GB. Each file is a complete GGUF with its own header
//! and tensor table; the first one carries the model's metadata, and every
//! one says how many there are (`split.count`) and which it is (`split.no`,
//! from 0). llama.cpp loads the rest from the first file's name, so the
//! files must sit side by side under their original names.

use crate::{Error, Gguf};
use std::path::{Path, PathBuf};

/// Metadata key: how many files the model is split into.
pub const SPLIT_COUNT: &str = "split.count";
/// Metadata key: which file this is, from 0.
pub const SPLIT_NO: &str = "split.no";

/// One file of a model and its header.
#[derive(Clone, Debug)]
pub struct Shard {
    pub path: PathBuf,
    pub gguf: Gguf,
}

/// The file names of a split model's parts, from its first part's path:
/// `X-00001-of-00003.gguf` gives `X-00001-…`, `X-00002-…`, `X-00003-of-00003.gguf`
/// (llama.cpp's `llama_split_path` format). `None` if `first` isn't named
/// like the first of `count` parts.
pub fn part_paths(first: &Path, count: u32) -> Option<Vec<PathBuf>> {
    let name = first.file_name()?.to_str()?;
    let prefix = name.strip_suffix(&format!("-00001-of-{count:05}.gguf"))?;
    Some(
        (1..=count)
            .map(|i| first.with_file_name(format!("{prefix}-{i:05}-of-{count:05}.gguf")))
            .collect(),
    )
}

/// The most files a split model may have. gguf-split's smallest practical
/// split size makes even a trillion-parameter model a few hundred files;
/// the limit keeps a bogus `split.count` from making a request open
/// thousands of files.
pub const MAX_SPLITS: u64 = 1024;

/// `(count, index)` from a header's split keys: `(1, 0)` for a file that
/// isn't split. `gguf-split --merge` writes its output with `split.count`
/// 0 (and the first part's `split.no`, 0), so that it isn't merged again:
/// that is a whole model too. A part number without a count, or one out of
/// range, is an error, so a later part can't pass for a whole model.
fn split_keys(g: &Gguf, path: &Path) -> Result<(u64, u64), Error> {
    let count = g.get(SPLIT_COUNT).map(|v| v.as_u64());
    let no = g.get(SPLIT_NO).map(|v| v.as_u64());
    let bad = |what: String| Error::Malformed(format!("{}: {what}", path.display()));
    match (count, no) {
        (None, None) => Ok((1, 0)),
        // a count of 1 without a part number, or a merged file's 0
        (Some(Some(0 | 1)), None) | (Some(Some(0)), Some(Some(0))) => Ok((1, 0)),
        (Some(Some(c)), Some(Some(n))) if c >= 1 && n < c => Ok((c, n)),
        (count, no) => Err(bad(format!(
            "unusable split keys ({SPLIT_COUNT} {count:?}, {SPLIT_NO} {no:?})"
        ))),
    }
}

/// Read the headers of every file of the model whose first (or only) file is
/// `first`. `check_len` as in [`Gguf::open`] (true) or [`Gguf::open_header`].
/// Every file must agree on the number of files and be the part its name
/// says.
pub fn open_shards(first: &Path, check_len: bool) -> Result<Vec<Shard>, Error> {
    let open = |p: &Path| {
        // a FIFO or device would block or never end; only read plain files
        if !std::fs::metadata(p).map_err(Error::Io)?.is_file() {
            return Err(Error::Malformed(format!(
                "{} isn't a regular file",
                p.display()
            )));
        }
        if check_len {
            Gguf::open(p)
        } else {
            Gguf::open_header(p)
        }
    };
    let g = open(first)?;
    let (count, no) = split_keys(&g, first)?;
    if no != 0 {
        return Err(Error::Malformed(format!(
            "{} is part {} of {count} of a split model; open the first part",
            first.display(),
            no + 1
        )));
    }
    if count == 1 {
        return Ok(vec![Shard {
            path: first.to_path_buf(),
            gguf: g,
        }]);
    }
    if count > MAX_SPLITS {
        return Err(Error::Malformed(format!(
            "{}: {SPLIT_COUNT} is {count}, more than the {MAX_SPLITS} files supported",
            first.display()
        )));
    }
    let count = count as u32;
    let paths = part_paths(first, count).ok_or_else(|| {
        Error::Malformed(format!(
            "{} says the model is split into {count} files, but isn't named like the first of them (NAME-00001-of-{count:05}.gguf)",
            first.display()
        ))
    })?;
    let mut shards = vec![Shard {
        path: first.to_path_buf(),
        gguf: g,
    }];
    for (i, p) in paths.iter().enumerate().skip(1) {
        let g = open(p).map_err(|e| {
            Error::Malformed(format!(
                "part {} of {count} of the model, {}: {e}",
                i + 1,
                p.display()
            ))
        })?;
        let keys = split_keys(&g, p)?;
        if keys != (u64::from(count), i as u64) {
            return Err(Error::Malformed(format!(
                "{} should be part {} of {count}, but says it is part {} of {}",
                p.display(),
                i + 1,
                keys.1.saturating_add(1),
                keys.0
            )));
        }
        shards.push(Shard {
            path: p.clone(),
            gguf: g,
        });
    }
    Ok(shards)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_names_follow_llama_cpp() {
        let p = part_paths(Path::new("/m/Qwen4-35B-UD-Q4_K_XL-00001-of-00002.gguf"), 2).unwrap();
        assert_eq!(
            p,
            [
                PathBuf::from("/m/Qwen4-35B-UD-Q4_K_XL-00001-of-00002.gguf"),
                PathBuf::from("/m/Qwen4-35B-UD-Q4_K_XL-00002-of-00002.gguf"),
            ]
        );
        assert_eq!(part_paths(Path::new("/m/x-00002-of-00002.gguf"), 2), None);
        assert_eq!(part_paths(Path::new("/m/x-00001-of-00003.gguf"), 2), None);
        assert_eq!(part_paths(Path::new("/m/x.gguf"), 2), None);
    }

    #[test]
    fn split_keys_must_describe_a_real_split() {
        use crate::write::Writer;
        let dir = std::env::temp_dir().join(format!("aie-split-keys-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.gguf");
        let keys = |w: Writer| {
            w.write_header_file(&p).unwrap();
            split_keys(&Gguf::open_header(&p).unwrap(), &p)
        };
        assert_eq!(keys(Writer::new()).unwrap(), (1, 0));
        assert_eq!(
            keys(Writer::new().kv(SPLIT_COUNT, crate::Value::U16(1))).unwrap(),
            (1, 0)
        );
        // what gguf-split --merge writes: count 0, the first part's number
        let merged = Writer::new()
            .kv(SPLIT_COUNT, crate::Value::U16(0))
            .kv(SPLIT_NO, crate::Value::U16(0));
        assert_eq!(keys(merged).unwrap(), (1, 0));
        assert_eq!(
            keys(Writer::new().kv(SPLIT_COUNT, crate::Value::U16(0))).unwrap(),
            (1, 0)
        );
        // but a part number with no count, or past a count of 0, is not whole
        assert!(keys(Writer::new().kv(SPLIT_NO, crate::Value::U16(0))).is_err());
        let late = Writer::new()
            .kv(SPLIT_COUNT, crate::Value::U16(0))
            .kv(SPLIT_NO, crate::Value::U16(1));
        assert!(keys(late).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
