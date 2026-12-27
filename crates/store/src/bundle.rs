//! Safetensors bundles: an ordinary Hugging Face model folder (`config.json`,
//! tokenizer files and `model.safetensors`, or its index and shards), for
//! model families the engine runs itself ([`BUNDLE_ARCHITECTURES`]).
//!
//! A bundle has no quantizations, so from a repo it is stored as
//! `hf.co/OWNER/REPO:latest`; added from a folder, as `local/NAME:TAG`.
//! Its files are root-level files of the repo or folder. Their names come
//! from a remote service (or from a file that did), so only plain ones are
//! taken.
//!
//! LFS files are verified by their SHA-256. The others have only a git blob
//! id, which they are verified against on download; the manifest records the
//! SHA-256 of what was verified.

use crate::{
    AddMode, Error, FileEntry, Format, HfRef, LocalRef, Manifest, Model, ModelRef, Progress,
    Source, Store, hex, hf, now,
};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::Path;

/// The `model_type`s (`config.json`) a safetensors bundle can have.
pub const BUNDLE_ARCHITECTURES: &[&str] = &["whisper"];

/// The only tag a repo's bundle has.
pub const BUNDLE_TAG: &str = "latest";

const CONFIG: &str = "config.json";
/// Every bundle needs it: the engine reads no other form of a tokenizer.
const TOKENIZER: &str = "tokenizer.json";
pub(crate) const WEIGHTS: &str = "model.safetensors";
pub(crate) const INDEX: &str = "model.safetensors.index.json";

/// The files beside the weights, taken when they are there.
const SIDECARS: &[&str] = &[
    CONFIG,
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "normalizer.json",
];

/// The largest file read whole: every file that isn't stored with Git LFS,
/// and `config.json` and the index however they are stored.
pub(crate) const MAX_SMALL: u64 = 32 << 20;

/// More shards than any model has.
const MAX_SHARDS: usize = 1000;

/// Whether a repo without GGUF files has weights a bundle might be made of.
pub(crate) fn has_safetensors(files: &[hf::RepoFile]) -> bool {
    files
        .iter()
        .any(|f| !f.path.contains('/') && (f.path.ends_with(".safetensors") || f.path == INDEX))
}

/// A file name that stays in the folder it is put in.
fn plain_name(n: &str) -> bool {
    !n.is_empty()
        && n.len() <= 255
        && !n.starts_with('.')
        && !n.contains("..")
        && !n.chars().any(|c| c == '/' || c == '\\' || c.is_control())
}

/// The `model_type` of a `config.json`, if it is one a bundle can have.
fn architecture(config: &[u8], of: &str) -> Result<String, Error> {
    let v: serde_json::Value = serde_json::from_slice(config)
        .map_err(|e| Error::Invalid(format!("{of}: config.json isn't JSON: {e}")))?;
    let supported = BUNDLE_ARCHITECTURES.join(", ");
    match v.get("model_type").and_then(|t| t.as_str()) {
        Some(t) if BUNDLE_ARCHITECTURES.contains(&t) => Ok(t.to_string()),
        Some(t) => Err(Error::Invalid(format!(
            "{of}: safetensors models of model_type {t:?} aren't supported (supported: {supported})"
        ))),
        None => Err(Error::Invalid(format!(
            "{of}: config.json has no model_type (supported: {supported})"
        ))),
    }
}

fn no_tokenizer(of: &str) -> Error {
    Error::Invalid(format!(
        "{of}: no {TOKENIZER}, which the model needs (vocab.json and merges.txt alone won't do)"
    ))
}

/// The shard names a `model.safetensors.index.json` gives, sorted.
pub(crate) fn shards(index: &[u8], of: &str) -> Result<Vec<String>, Error> {
    let bad = |why: String| Error::Invalid(format!("{of}: {INDEX}: {why}"));
    let v: serde_json::Value =
        serde_json::from_slice(index).map_err(|e| bad(format!("isn't JSON: {e}")))?;
    let map = v
        .get("weight_map")
        .and_then(|m| m.as_object())
        .ok_or_else(|| bad("has no weight_map".into()))?;
    let mut names = BTreeSet::new();
    for n in map.values() {
        let n = n
            .as_str()
            .ok_or_else(|| bad("a shard name isn't a string".into()))?;
        if !plain_name(n) || !n.ends_with(".safetensors") {
            return Err(bad(format!("{n:?} isn't a shard's file name")));
        }
        names.insert(n.to_string());
    }
    if names.is_empty() || names.len() > MAX_SHARDS {
        return Err(bad(format!("names {} shards", names.len())));
    }
    Ok(names.into_iter().collect())
}

/// The names of the files beside the weights that `has` says are there.
pub(crate) fn sidecars(has: impl Fn(&str) -> bool) -> impl Iterator<Item = &'static str> {
    SIDECARS.iter().copied().filter(move |n| has(n))
}

/// The git blob id of `content`: SHA-1 of `blob <len>\0<content>`.
pub(crate) fn git_blob_id(content: &[u8]) -> String {
    let mut h = Sha1::new();
    h.update(format!("blob {}\0", content.len()).as_bytes());
    h.update(content);
    hex(&h.finalize())
}

fn sha256_of(content: &[u8]) -> String {
    hex(&Sha256::digest(content))
}

/// Download a small file into memory and check it against the commit: its
/// SHA-256 if stored with Git LFS, else its git blob id.
pub(crate) async fn download_small(
    hub: &hf::Hub,
    repo: &str,
    revision: &str,
    f: &hf::RepoFile,
) -> Result<Vec<u8>, Error> {
    let path = &f.path;
    if f.size > MAX_SMALL {
        return Err(Error::Invalid(format!(
            "{path}: {} bytes is too large for this file (limit {MAX_SMALL})",
            f.size
        )));
    }
    let url = hub.file_url(repo, revision, path);
    let mut resp = hf::check(hub.get(&url).send().await?, &url).await?;
    let mut data = Vec::new();
    while let Some(chunk) = resp.chunk().await? {
        if (data.len() + chunk.len()) as u64 > f.size {
            return Err(Error::Http(format!(
                "{path}: more than the expected {} bytes",
                f.size
            )));
        }
        data.extend_from_slice(&chunk);
    }
    if data.len() as u64 != f.size {
        return Err(Error::Http(format!(
            "{path}: got {} bytes, expected {}",
            data.len(),
            f.size
        )));
    }
    match (&f.sha256, &f.oid) {
        (Some(want), _) => {
            let actual = sha256_of(&data);
            if actual != *want {
                return Err(Error::Digest {
                    file: path.clone(),
                    expected: want.clone(),
                    actual,
                });
            }
        }
        (None, Some(want)) => {
            let actual = git_blob_id(&data);
            if actual != *want {
                return Err(Error::Invalid(format!(
                    "{path}: downloaded content has git blob id {actual}, expected {want}"
                )));
            }
        }
        (None, None) => {
            return Err(Error::Http(format!(
                "{path}: the repo lists no hash for it, can't verify it"
            )));
        }
    }
    Ok(data)
}

impl Store {
    /// Put verified bytes in the blobs; returns their SHA-256.
    pub(crate) async fn store_bytes(&self, data: &[u8]) -> Result<String, Error> {
        let sha = sha256_of(data);
        let dest = self.blob_path(&sha);
        if tokio::fs::read(&dest).await.is_ok_and(|have| have == data) {
            return Ok(sha);
        }
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        // `add-`: a collection removes one left by an interrupted write
        let temp = dest.with_file_name(format!(
            "add-small-{}-{}.partial",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        tokio::fs::write(&temp, data).await?;
        tokio::fs::rename(&temp, &dest).await?;
        Ok(sha)
    }

    /// The content of an installed blob, if it is there, small and intact.
    pub(crate) async fn small_blob(&self, f: &FileEntry) -> Option<Vec<u8>> {
        let path = self.blob_path(&f.sha256);
        let len = tokio::fs::metadata(&path).await.ok()?.len();
        if len != f.size || len > MAX_SMALL {
            return None;
        }
        let data = tokio::fs::read(&path).await.ok()?;
        (sha256_of(&data) == f.sha256).then_some(data)
    }

    /// The content of a small file of a commit: from the store when the
    /// installed copy `have` is that file, else downloaded.
    pub(crate) async fn small_file(
        &self,
        hub: &hf::Hub,
        repo: &str,
        revision: &str,
        f: &hf::RepoFile,
        have: Option<&FileEntry>,
    ) -> Result<Vec<u8>, Error> {
        if let Some(have) = have.filter(|h| h.size == f.size)
            && let Some(data) = self.small_blob(have).await
        {
            let same = match &f.sha256 {
                Some(s) => *s == have.sha256,
                None => f.oid.as_deref() == Some(git_blob_id(&data).as_str()),
            };
            if same {
                return Ok(data);
            }
        }
        download_small(hub, repo, revision, f).await
    }

    /// [`Store::pull`] of a repo that has safetensors and no GGUF.
    /// `config.json` is checked before any weights are downloaded.
    pub(crate) async fn pull_bundle(
        &self,
        hub: &hf::Hub,
        r: &HfRef,
        revision: &str,
        files: &[hf::RepoFile],
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Model, Error> {
        let of = format!("hf.co/{}", r.repo);
        let find = |name: &str| files.iter().find(|f| f.path == name);
        let config = find(CONFIG).ok_or_else(|| {
            Error::Invalid(format!(
                "{of}: no GGUF files, and no config.json to say what its safetensors are"
            ))
        })?;
        // what is installed, so small files there aren't downloaded again
        let installed = self
            .manifest(&ModelRef::Hf(HfRef {
                repo: r.repo.clone(),
                tag: Some(BUNDLE_TAG.into()),
            }))
            .ok()
            .flatten();
        let have = |name: &str| installed.as_ref()?.files.iter().find(|f| f.path == name);
        let config = self
            .small_file(hub, &r.repo, revision, config, have(CONFIG))
            .await?;
        let architecture = architecture(&config, &of)?;
        if let Some(tag) = &r.tag
            && !tag.eq_ignore_ascii_case(BUNDLE_TAG)
        {
            return Err(Error::NoSuchTag {
                tag: tag.clone(),
                offered: vec![BUNDLE_TAG.into()],
            });
        }

        // weights first: the first file stands for the model
        let mut names = Vec::new();
        let mut index = None;
        if find(WEIGHTS).is_some() {
            names.push(WEIGHTS.to_string());
        } else {
            let f = find(INDEX).ok_or_else(|| {
                Error::Invalid(format!("{of}: neither {WEIGHTS} nor {INDEX} is there"))
            })?;
            let data = self
                .small_file(hub, &r.repo, revision, f, have(INDEX))
                .await?;
            names = shards(&data, &of)?;
            names.push(INDEX.into());
            index = Some(data);
        }
        if find(TOKENIZER).is_none() {
            return Err(no_tokenizer(&of));
        }
        names.extend(sidecars(|n| find(n).is_some()).map(String::from));
        // every file is known to be downloadable before the first one is
        let chosen = names
            .iter()
            .map(|n| {
                let f = find(n).ok_or_else(|| {
                    Error::Invalid(format!("{of}: the index names {n}, which isn't there"))
                })?;
                match &f.sha256 {
                    Some(s) if !crate::verify::is_sha256(s) => Err(Error::Http(format!(
                        "{n}: {s:?} isn't a SHA-256, can't verify it"
                    ))),
                    None if f.size > MAX_SMALL => Err(Error::Http(format!(
                        "{n}: no SHA-256 (not stored with Git LFS), can't verify it"
                    ))),
                    _ => Ok(f),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut entries = Vec::new();
        for f in chosen {
            let sha256 = match &f.sha256 {
                Some(sha) => {
                    let url = hub.file_url(&r.repo, revision, &f.path);
                    self.fetch(&|u| hub.get(u), &url, &f.path, sha, f.size, progress)
                        .await?;
                    sha.clone()
                }
                None => {
                    let data = match (f.path.as_str(), &index) {
                        (CONFIG, _) => config.clone(),
                        (INDEX, Some(data)) => data.clone(),
                        _ => {
                            self.small_file(hub, &r.repo, revision, f, have(&f.path))
                                .await?
                        }
                    };
                    let sha = self.store_bytes(&data).await?;
                    progress(Progress {
                        file: f.path.clone(),
                        done: f.size,
                        total: f.size,
                        downloading: true,
                    });
                    sha
                }
            };
            entries.push(FileEntry {
                path: f.path.clone(),
                sha256,
                size: f.size,
            });
        }
        self.commit(&Manifest {
            schema: 2,
            name: format!("{of}:{BUNDLE_TAG}"),
            source: Source::Hf {
                repo: r.repo.clone(),
                tag: BUNDLE_TAG.into(),
                revision: revision.into(),
            },
            files: entries,
            pulled_at: now(),
            params: Default::default(),
            vision: None,
            format: Format::Safetensors,
            architecture: Some(architecture),
        })
    }

    /// [`Store::add`] of a folder: the same files a pull takes. `r` is
    /// already checked.
    pub(crate) async fn add_bundle(
        &self,
        dir: &Path,
        r: &LocalRef,
        mode: AddMode,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Model, Error> {
        let of = dir.display().to_string();
        // a symlink (as in the Hub's own cache) is followed
        let is_file = |n: &str| dir.join(n).is_file();
        if !is_file(CONFIG) {
            return Err(Error::Invalid(format!(
                "{of}: no config.json; a folder to add holds a safetensors model ({} of: {})",
                CONFIG,
                BUNDLE_ARCHITECTURES.join(", ")
            )));
        }
        let config = read_small(&dir.join(CONFIG))?;
        let architecture = architecture(&config, &of)?;
        let mut names = Vec::new();
        let mut index = None;
        if is_file(WEIGHTS) {
            names.push(WEIGHTS.to_string());
        } else if is_file(INDEX) {
            let data = read_small(&dir.join(INDEX))?;
            names = shards(&data, &of)?;
            if let Some(n) = names.iter().find(|n| !is_file(n)) {
                return Err(Error::Invalid(format!(
                    "{of}: the index names {n}, which isn't there"
                )));
            }
            names.push(INDEX.into());
            index = Some(data);
        } else {
            return Err(Error::Invalid(format!(
                "{of}: neither {WEIGHTS} nor {INDEX} is there"
            )));
        }
        if !is_file(TOKENIZER) {
            return Err(no_tokenizer(&of));
        }
        names.extend(sidecars(is_file).map(String::from));
        for n in names.iter().filter(|n| SIDECARS.contains(&n.as_str())) {
            let len = std::fs::metadata(dir.join(n))?.len();
            if len > MAX_SMALL {
                return Err(Error::Invalid(format!(
                    "{of}: {n}: {len} bytes is too large for this file (limit {MAX_SMALL})"
                )));
            }
        }

        let replacing = self.get(&ModelRef::Added(r.clone()))?.is_some();
        let mut created = Vec::new();
        let added = async {
            let mut files = Vec::new();
            for name in &names {
                let path = dir.join(name);
                let real = std::fs::canonicalize(&path)
                    .map_err(|e| Error::NotFound(format!("{}: {e}", path.display())))?;
                let (sha256, size) = self
                    .place(&real, name, mode, &mut created, progress)
                    .await?;
                let entry = FileEntry {
                    path: name.clone(),
                    sha256,
                    size,
                };
                // what was placed must be what was validated
                let checked = match name.as_str() {
                    CONFIG => Some(&config),
                    INDEX => index.as_ref(),
                    _ => None,
                };
                if checked.is_some_and(|data| entry.sha256 != sha256_of(data)) {
                    return Err(Error::Invalid(format!(
                        "{}: changed while it was being added; try again",
                        path.display()
                    )));
                }
                files.push(entry);
            }
            self.commit(&Manifest {
                schema: 2,
                name: r.to_string(),
                source: Source::Local {
                    name: r.name.clone(),
                    tag: r.tag.clone(),
                    origin: of.clone(),
                },
                files,
                pulled_at: now(),
                params: Default::default(),
                vision: None,
                format: Format::Safetensors,
                architecture: Some(architecture.clone()),
            })
        }
        .await;
        match added {
            Ok(model) => {
                if replacing && let Err(e) = self.gc() {
                    eprintln!("adding {}: removing unused blobs: {e}", model.manifest.name);
                }
                Ok(model)
            }
            Err(e) => {
                for p in &created {
                    std::fs::remove_file(p).ok();
                }
                Err(e)
            }
        }
    }
}

/// A small file of a folder being added, read whole.
fn read_small(path: &Path) -> Result<Vec<u8>, Error> {
    use std::io::Read;
    let mut data = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_SMALL + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > MAX_SMALL {
        return Err(Error::Invalid(format!(
            "{}: too large for this file (limit {MAX_SMALL} bytes)",
            path.display()
        )));
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_plain_shard_names() {
        let index = |n: &str| {
            let v = serde_json::json!({ "weight_map": { "a": n } });
            shards(v.to_string().as_bytes(), "x")
        };
        assert_eq!(index("m-1.safetensors").unwrap(), ["m-1.safetensors"]);
        for bad in [
            "../m.safetensors",
            "a/m.safetensors",
            "/m.safetensors",
            "a\\m.safetensors",
            ".m.safetensors",
            "m..safetensors",
            "m\0.safetensors",
            "pytorch_model.bin",
            "",
        ] {
            assert!(index(bad).is_err(), "{bad:?}");
        }
        assert!(shards(br#"{"weight_map":{}}"#, "x").is_err());
    }

    #[test]
    fn git_ids() {
        // `echo -n hello | git hash-object --stdin`
        assert_eq!(
            git_blob_id(b"hello"),
            "b6fc4c620b67d95f953a5c1c1230aaab5db5a1b0"
        );
    }
}
