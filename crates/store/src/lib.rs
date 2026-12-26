//! The model store: pulls GGUF models into content-addressed blobs.
//!
//! Layout under a store root (one root per disk; where a model's blobs live is
//! its disk tier):
//!
//! ```text
//! blobs/sha256/<hex>                         file content, verified on download
//! blobs/sha256/<hex>.partial                 an interrupted download, resumed next time
//! manifests/hf.co/<owner>/<repo>/<TAG>.json  what a reference resolved to
//! models/hf.co/<owner>/<repo>/<TAG>/<file>   symlinks with the original file names
//! manifests/local/<NAME>/<TAG>.json          a file added with `ai-engine add`
//! ```
//!
//! The symlink folder exists because llama.cpp finds the parts of a split
//! model by file name (`-00001-of-00003.gguf`), and blobs are named by hash.
//!
//! One pull of a given blob at a time: the daemon serialises pulls.

#![forbid(unsafe_code)]

pub mod hf;
pub mod oci;
mod reference;

pub use oci::OciRef;
pub use reference::{HfRef, LocalRef, ModelRef, ParseError};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::{Path, PathBuf};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Http(String),
    NotFound(String),
    /// Gated or private repo: set `HF_TOKEN`, and accept the model's terms on the Hub.
    Unauthorized(String),
    NoSuchTag {
        tag: String,
        offered: Vec<String>,
    },
    AmbiguousTag {
        offered: Vec<String>,
    },
    /// Downloaded content doesn't match the published hash.
    Digest {
        file: String,
        expected: String,
        actual: String,
    },
    Manifest(String),
    /// A file given to [`Store::add`] that can't be added as it is.
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Http(m) => f.write_str(m),
            Error::NotFound(u) => write!(f, "not found: {u}"),
            Error::Unauthorized(u) => {
                write!(
                    f,
                    "not authorised: {u} (private or gated? for Hugging Face set HF_TOKEN; registries: public models only for now)"
                )
            }
            Error::NoSuchTag { tag, offered } => write!(
                f,
                "no {tag} in this repo; it offers: {}",
                offered.join(", ")
            ),
            Error::AmbiguousTag { offered } => {
                write!(
                    f,
                    "this repo has several quantizations; pick one with :TAG ({})",
                    offered.join(", ")
                )
            }
            Error::Digest {
                file,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "{file}: downloaded content has SHA-256 {actual}, expected {expected}"
                )
            }
            Error::Manifest(m) => write!(f, "bad manifest: {m}"),
            Error::Invalid(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<reqwest::Error> for Error {
    fn from(e: reqwest::Error) -> Self {
        Error::Http(e.to_string())
    }
}

/// Where a model came from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Source {
    Hf {
        repo: String,
        tag: String,
        revision: String,
    },
    Oci {
        registry: String,
        repository: String,
        reference: String,
        /// Manifest digest the reference resolved to.
        digest: String,
    },
    /// Added from a file already on this machine (`ai-engine add`).
    Local {
        name: String,
        tag: String,
        /// Where the first file was added from.
        origin: String,
    },
}

impl Source {
    /// (namespace path, tag) under manifests/ and models/. Hugging Face tags
    /// are case-insensitive (upper-cased); OCI tags are case-sensitive.
    fn key(&self) -> (PathBuf, String) {
        match self {
            Source::Hf { repo, tag, .. } => {
                (PathBuf::from("hf.co").join(repo), tag.to_ascii_uppercase())
            }
            Source::Oci {
                registry,
                repository,
                reference,
                ..
            } => (PathBuf::from(registry).join(repository), reference.clone()),
            Source::Local { name, tag, .. } => (PathBuf::from("local").join(name), tag.clone()),
        }
    }
}

/// The store key a reference names, if it names one exactly.
fn ref_key(r: &ModelRef) -> Option<(PathBuf, String)> {
    match r {
        ModelRef::Hf(h) => Some((
            PathBuf::from("hf.co").join(&h.repo),
            h.tag.as_ref()?.to_ascii_uppercase(),
        )),
        ModelRef::Oci(o) => Some((
            PathBuf::from(&o.registry).join(&o.repository),
            o.reference.clone(),
        )),
        ModelRef::Added(l) => Some((PathBuf::from("local").join(&l.name), l.tag.clone())),
        ModelRef::Local(_) => None,
    }
}

/// How [`Store::add`] puts a file into the store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddMode {
    /// Hard-link the file into the blobs (no copy, no extra space) when it
    /// is on the store's filesystem, otherwise copy it.
    LinkOrCopy,
    /// Always copy, leaving the original independent of the store.
    Copy,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEntry {
    /// Path in the source repo.
    pub path: String,
    pub sha256: String,
    pub size: u64,
}

/// What a reference resolved to.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: u32,
    /// The reference as users write it, e.g. `hf.co/Qwen/Qwen3-30B-A3B-GGUF:Q4_K_M`.
    pub name: String,
    pub source: Source,
    /// Model files; split parts in order.
    pub files: Vec<FileEntry>,
    /// Seconds since the epoch.
    pub pulled_at: u64,
    /// The model's default options from its registry (ollama's params
    /// layer), such as `temperature` and `top_k`. Empty when it has none.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub params: std::collections::BTreeMap<String, serde_json::Value>,
    /// The vision file (`mmproj` GGUF) of a model that takes pictures. Not
    /// part of the model's weights files; absent in older manifests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<FileEntry>,
}

impl Manifest {
    pub fn size(&self) -> u64 {
        self.blobs().map(|f| f.size).sum()
    }

    /// Every file the model keeps in the store: the weights, and the vision
    /// file.
    fn blobs(&self) -> impl Iterator<Item = &FileEntry> {
        self.files.iter().chain(&self.vision)
    }
}

/// A model in the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub manifest: Manifest,
    /// The file to hand llama.cpp (the first split part).
    pub path: PathBuf,
    /// The vision file, if the model has one and it is there.
    pub vision: Option<PathBuf>,
}

/// Download progress for one file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Progress {
    pub file: String,
    pub done: u64,
    pub total: u64,
}

/// A store rooted in one directory.
#[derive(Clone, Debug)]
pub struct Store {
    root: PathBuf,
}

impl Store {
    pub fn open(root: impl Into<PathBuf>) -> Result<Store, Error> {
        let root = root.into();
        for d in ["blobs/sha256", "manifests", "models"] {
            std::fs::create_dir_all(root.join(d))?;
        }
        Ok(Store { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn blob_path(&self, sha256: &str) -> PathBuf {
        self.root.join("blobs/sha256").join(sha256)
    }

    fn manifest_path(&self, ns: &Path, tag: &str) -> PathBuf {
        self.root
            .join("manifests")
            .join(ns)
            .join(format!("{tag}.json"))
    }

    fn model_dir(&self, ns: &Path, tag: &str) -> PathBuf {
        self.root.join("models").join(ns).join(tag)
    }

    /// The tag a pull of an untagged reference to `repo` gets now.
    pub async fn untagged(hub: &hf::Hub, repo: &str) -> Result<String, Error> {
        hf::pick_tag(&latest(hub, repo).await?.1, None)
    }

    /// [`Store::pull_hf`] without `update`, its notes logged.
    pub async fn pull(
        &self,
        hub: &hf::Hub,
        r: &HfRef,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Model, Error> {
        self.pull_hf(hub, r, false, progress, &mut |n| eprintln!("{n}"))
            .await
    }

    /// Resolve a reference against the Hub and download what's missing.
    ///
    /// A model already in the store keeps its weights: what it lacks is
    /// fetched at the commit it was pulled at, and `note` is told if the
    /// repo has other weights now. With `update`, or for a model not yet
    /// here, the repo's current revision is pulled.
    pub async fn pull_hf(
        &self,
        hub: &hf::Hub,
        r: &HfRef,
        update: bool,
        progress: &mut (dyn FnMut(Progress) + Send),
        note: &mut (dyn FnMut(String) + Send),
    ) -> Result<Model, Error> {
        // without a tag, the current files say which one is meant
        let latest = match r.tag {
            Some(_) if !update => None,
            _ => Some(latest(hub, &r.repo).await?),
        };
        // the tag the files are chosen by is the one they're stored under,
        // so it is never empty (an empty one would name the repo's folder,
        // which holds every other tag)
        let tag = match &latest {
            Some((_, files)) => hf::pick_tag(files, r.tag.as_deref())?,
            None => r.tag.clone().expect("listed above when there is no tag"),
        };
        if !update {
            let ns = PathBuf::from("hf.co").join(&r.repo);
            let mp = self.manifest_path(&ns, &tag.to_ascii_uppercase());
            if mp.exists() {
                // an unreadable one is an error: pulling over it could swap
                // the weights
                let m = serde_json::from_slice(&std::fs::read(&mp)?).map_err(|e| {
                    Error::Manifest(format!(
                        "{}: {e} (pull with --update to replace it)",
                        mp.display()
                    ))
                })?;
                return self.complete(hub, &r.repo, m, latest, progress, note).await;
            }
        }
        let (revision, files) = match latest {
            Some(l) => l,
            None => self::latest(hub, &r.repo).await?,
        };
        let chosen = hf::select(&files, Some(&tag))?;

        let mut entries = Vec::new();
        for f in &chosen {
            let sha = f.sha256.clone().expect("select() requires hashes");
            let url = hub.file_url(&r.repo, &revision, &f.path);
            self.fetch(&|u| hub.get(u), &url, &f.path, &sha, f.size, progress)
                .await?;
            entries.push(FileEntry {
                path: f.path.clone(),
                sha256: sha,
                size: f.size,
            });
        }

        // Optional: one that can't be verified doesn't stop the pull. One
        // that fails to download does, and the next pull resumes it.
        let vision = vision_in(&files, &r.to_string(), note);
        if let Some(v) = &vision {
            self.fetch_hf(hub, &r.repo, &revision, v, progress).await?;
        }

        let manifest = Manifest {
            schema: 1,
            name: HfRef {
                repo: r.repo.clone(),
                tag: Some(tag.clone()),
            }
            .to_string(),
            source: Source::Hf {
                repo: r.repo.clone(),
                tag: tag.clone(),
                revision,
            },
            files: entries,
            params: Default::default(),
            vision,
            pulled_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        };
        self.commit(&manifest)
    }

    /// Fetch what an installed Hugging Face model lacks, leaving its weights
    /// and the commit they're recorded at as they are.
    async fn complete(
        &self,
        hub: &hf::Hub,
        repo: &str,
        mut m: Manifest,
        latest: Option<(String, Vec<hf::RepoFile>)>,
        progress: &mut (dyn FnMut(Progress) + Send),
        note: &mut (dyn FnMut(String) + Send),
    ) -> Result<Model, Error> {
        let Source::Hf { tag, revision, .. } = m.source.clone() else {
            return Err(Error::Manifest(format!(
                "{}: not a Hugging Face model",
                m.name
            )));
        };
        for f in &m.files {
            self.fetch_hf(hub, repo, &revision, f, progress).await?;
        }
        // Only to report a change, and to find a vision file the pinned
        // commit lacks: not being able to look doesn't stop the pull.
        let latest = match latest {
            Some(l) => Some(l),
            None => match self::latest(hub, repo).await {
                Ok(l) => Some(l),
                Err(e) => {
                    note(format!(
                        "{}: couldn't check the repo for changes: {e}",
                        m.name
                    ));
                    None
                }
            },
        };
        let newer = latest.filter(|(sha, _)| *sha != revision);
        if let Some((sha, files)) = &newer {
            let installed = m.files.iter().map(|f| &f.sha256);
            let same = hf::select(files, Some(&tag))
                .is_ok_and(|c| c.iter().filter_map(|f| f.sha256.as_ref()).eq(installed));
            if !same {
                note(format!(
                    "{}: the repo's weights have changed (now at {sha}); keeping the installed ones, from {revision}. Pull with --update to replace them",
                    m.name
                ));
            }
        }
        // the weights are all here: the model is usable whatever happens
        // to its vision file
        if let Err(e) = self
            .complete_vision(hub, repo, &mut m, &revision, newer.as_ref(), progress, note)
            .await
        {
            note(format!(
                "{}: warning: couldn't get the vision file: {e}; keeping the model as it was",
                m.name
            ));
        }
        self.commit(&m)
    }

    /// The vision file of an installed model: the one it had, or one it
    /// never got. `m` changes only on success.
    #[allow(clippy::too_many_arguments)]
    async fn complete_vision(
        &self,
        hub: &hf::Hub,
        repo: &str,
        m: &mut Manifest,
        revision: &str,
        newer: Option<&(String, Vec<hf::RepoFile>)>,
        progress: &mut (dyn FnMut(Progress) + Send),
        note: &mut (dyn FnMut(String) + Send),
    ) -> Result<(), Error> {
        match &m.vision {
            // the one it had, gone from the store
            Some(v) => match self.fetch_hf(hub, repo, revision, v, progress).await {
                Err(Error::NotFound(u)) => {
                    let Some((sha, _)) = newer else {
                        return Err(Error::NotFound(u));
                    };
                    // the hash is still checked
                    self.fetch_hf(hub, repo, sha, v, progress).await?;
                }
                other => other?,
            },
            None => {
                let pinned = match hub.files(repo, revision).await {
                    Ok(files) => vision_in(&files, &m.name, note),
                    // the repo's history was rewritten
                    Err(Error::NotFound(_)) => None,
                    Err(e) => return Err(e),
                };
                let found = match pinned {
                    Some(v) => Some((v, revision.to_string())),
                    None => newer.and_then(|(sha, files)| {
                        let v = vision_in(files, &m.name, note)?;
                        note(format!(
                            "{}: no vision file at {revision}; taking the one at {sha}",
                            m.name
                        ));
                        Some((v, sha.clone()))
                    }),
                };
                if let Some((v, sha)) = found {
                    self.fetch_hf(hub, repo, &sha, &v, progress).await?;
                    m.vision = Some(v);
                }
            }
        }
        Ok(())
    }

    /// Download one of a repo's files at a commit, unless present.
    async fn fetch_hf(
        &self,
        hub: &hf::Hub,
        repo: &str,
        revision: &str,
        f: &FileEntry,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<(), Error> {
        let url = hub.file_url(repo, revision, &f.path);
        self.fetch(&|u| hub.get(u), &url, &f.path, &f.sha256, f.size, progress)
            .await
    }

    /// Resolve a registry reference and download its GGUF layers.
    pub async fn pull_oci(
        &self,
        r: &OciRef,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Model, Error> {
        let client = oci::Client::for_registry(&r.registry)?;
        let oci::Resolved {
            digest,
            layers,
            params,
            projector,
        } = client.resolve_all(r).await?;
        // Small and optional: a bad params layer doesn't stop the pull.
        let params = match params {
            Some(Ok(l)) => client.params(r, &l).await,
            Some(Err(e)) => Err(e),
            None => Ok(Default::default()),
        }
        .unwrap_or_else(|e| {
            eprintln!("{r}: ignoring the params layer: {e}");
            Default::default()
        });
        let mut entries = Vec::new();
        for l in &layers {
            let url = client.blob_url(r, &format!("sha256:{}", l.sha256));
            self.fetch(
                &|u| client.get(u),
                &url,
                &l.file_name,
                &l.sha256,
                l.size,
                progress,
            )
            .await?;
            entries.push(FileEntry {
                path: l.file_name.clone(),
                sha256: l.sha256.clone(),
                size: l.size,
            });
        }
        // as `params`: an unverifiable one is left out
        let projector = projector.transpose().unwrap_or_else(|e| {
            eprintln!("{r}: ignoring the vision file: {e}");
            None
        });
        let vision = match projector {
            Some(l) => {
                let url = client.blob_url(r, &format!("sha256:{}", l.sha256));
                self.fetch(
                    &|u| client.get(u),
                    &url,
                    &l.file_name,
                    &l.sha256,
                    l.size,
                    progress,
                )
                .await?;
                Some(FileEntry {
                    path: l.file_name,
                    sha256: l.sha256,
                    size: l.size,
                })
            }
            None => None,
        };
        let manifest = Manifest {
            schema: 1,
            name: r.to_string(),
            source: Source::Oci {
                registry: r.registry.clone(),
                repository: r.repository.clone(),
                reference: r.reference.clone(),
                digest,
            },
            files: entries,
            params,
            vision,
            pulled_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        };
        self.commit(&manifest)
    }

    /// Download one blob unless present, resuming a partial download, and
    /// verify it against its SHA-256.
    async fn fetch(
        &self,
        get: &(dyn Fn(&str) -> reqwest::RequestBuilder + Sync),
        url: &str,
        name: &str,
        sha256: &str,
        size: u64,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<(), Error> {
        // it names a file under blobs/, and comes from a remote service
        if !hf::is_sha256(sha256) {
            return Err(Error::Manifest(format!(
                "{name}: {sha256:?} isn't a SHA-256"
            )));
        }
        let dest = self.blob_path(sha256);
        if tokio::fs::metadata(&dest)
            .await
            .is_ok_and(|m| m.len() == size)
        {
            progress(Progress {
                file: name.into(),
                done: size,
                total: size,
            });
            return Ok(());
        }
        let partial = dest.with_extension("partial");
        let mut hasher = Sha256::new();
        let mut have = match tokio::fs::metadata(&partial).await {
            Ok(m) if m.len() <= size => m.len(),
            _ => 0,
        };
        if have > 0 {
            // hash what's already there so the final check covers the whole file
            let mut f = tokio::fs::File::open(&partial).await?;
            let mut buf = vec![0u8; 1 << 20];
            let mut left = have;
            while left > 0 {
                let want = left.min(buf.len() as u64) as usize;
                let n = f.read(&mut buf[..want]).await?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                left -= n as u64;
            }
        }

        let mut req = get(url);
        if have > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
        }
        let mut resp = hf::check(req.send().await?, url).await?;
        let mut out = if have > 0 && resp.status() == reqwest::StatusCode::PARTIAL_CONTENT {
            tokio::fs::OpenOptions::new()
                .append(true)
                .open(&partial)
                .await?
        } else {
            // server ignored the range: start over
            have = 0;
            hasher = Sha256::new();
            tokio::fs::File::create(&partial).await?
        };
        progress(Progress {
            file: name.into(),
            done: have,
            total: size,
        });
        while let Some(chunk) = resp.chunk().await? {
            hasher.update(&chunk);
            out.write_all(&chunk).await?;
            have += chunk.len() as u64;
            progress(Progress {
                file: name.into(),
                done: have,
                total: size,
            });
        }
        out.flush().await?;
        drop(out);

        let actual = hex(&hasher.finalize());
        if have != size || actual != sha256 {
            tokio::fs::remove_file(&partial).await.ok();
            return Err(if have != size {
                Error::Http(format!("{name}: got {have} bytes, expected {size}"))
            } else {
                Error::Digest {
                    file: name.into(),
                    expected: sha256.into(),
                    actual,
                }
            });
        }
        tokio::fs::rename(&partial, &dest).await?;
        Ok(())
    }

    /// Add a GGUF that's already on this machine, every part of a split
    /// model included, under `local/NAME:TAG`. Each file is hashed (so the
    /// blobs stay content-addressed and shared with pulls of the same file),
    /// then hard-linked into the blobs when `mode` allows and the file is on
    /// the store's filesystem, or copied. A hard link shares the file:
    /// editing the original in place would change the stored model.
    ///
    /// Callers serialise this with pulls and removals: a removal's garbage
    /// collection between placing the blobs and committing the manifest
    /// would delete them.
    pub async fn add(
        &self,
        first: &Path,
        r: &LocalRef,
        mode: AddMode,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Model, Error> {
        self.add_with_vision(first, None, r, mode, progress).await
    }

    /// [`Store::add`] with the model's vision file. Without one named, a
    /// single `mmproj*.gguf` beside the model is taken, if it is one.
    pub async fn add_with_vision(
        &self,
        first: &Path,
        vision: Option<&Path>,
        r: &LocalRef,
        mode: AddMode,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Model, Error> {
        // the fields are public: don't let an unchecked name reach a path
        let r = LocalRef::new(&r.name, Some(&r.tag)).map_err(|e| Error::Invalid(e.to_string()))?;
        // Split parts are found beside the path as given (a symlink's
        // siblings), then each part is read through its real path.
        let first = std::path::absolute(first)
            .map_err(|e| Error::NotFound(format!("{}: {e}", first.display())))?;
        let shards = {
            let f = first.clone();
            tokio::task::spawn_blocking(move || aie_gguf::open_shards(&f, true))
                .await
                .map_err(|e| Error::Manifest(e.to_string()))?
                .map_err(|e| {
                    Error::Invalid(format!("{}: not a usable GGUF: {e}", first.display()))
                })?
        };
        // the same tensor in two parts is a model nothing can load: refuse it
        // before anything is placed
        let mut seen = std::collections::HashSet::new();
        if let Some(t) = shards
            .iter()
            .flat_map(|s| &s.gguf.tensors)
            .find(|t| !seen.insert(t.name.as_str()))
        {
            return Err(Error::Invalid(format!(
                "{}: tensor {} is in more than one part",
                first.display(),
                t.name
            )));
        }
        // checked before anything is placed
        let vision = match vision {
            Some(v) => Some((v.to_path_buf(), check_vision(v)?)),
            None => match vision_beside(&first).map(|v| (check_vision(&v), v)) {
                Some((Ok(header), v)) => Some((v, header)),
                Some((Err(e), _)) => {
                    eprintln!("adding {}: no vision file: {e}", first.display());
                    None
                }
                None => None,
            },
        };
        let replacing = self.get(&ModelRef::Added(r.clone()))?.is_some();
        let mut created = Vec::new();
        let mut files = Vec::new();
        // the model's parts, then the vision file
        let parts = shards
            .iter()
            .map(|s| (&s.path, &s.gguf))
            .chain(vision.iter().map(|(p, g)| (p, g)));
        for (path, header) in parts {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            // Name the store's symlink like a GGUF, so a file from another
            // engine's blob store (no extension) still looks like one, and
            // split parts keep the names llama.cpp finds them by.
            let link_name = if name.ends_with(".gguf") {
                name.clone()
            } else {
                format!("{name}.gguf")
            };
            let placed = match std::fs::canonicalize(path) {
                Ok(real) => {
                    self.place(&real, &link_name, mode, &mut created, progress)
                        .await
                }
                Err(e) => Err(Error::NotFound(format!("{}: {e}", path.display()))),
            };
            // what was placed must be the file that was validated: a source
            // changed in between could hash cleanly and still not be it
            let placed = match placed {
                Ok((sha, size)) => {
                    let blob = self.blob_path(&sha);
                    match tokio::task::spawn_blocking(move || aie_gguf::Gguf::open(&blob)).await {
                        Ok(Ok(g)) if same_gguf(&g, header) => Ok((sha, size)),
                        _ => Err(Error::Invalid(format!(
                            "{}: changed while it was being added; try again",
                            path.display()
                        ))),
                    }
                }
                Err(e) => Err(e),
            };
            let (sha256, size) = match placed {
                Ok(x) => x,
                Err(e) => {
                    // nothing refers to what this add put in the store yet
                    for p in &created {
                        std::fs::remove_file(p).ok();
                    }
                    return Err(e);
                }
            };
            files.push(FileEntry {
                path: link_name,
                sha256,
                size,
            });
        }
        // the last one placed
        let vision = vision.and_then(|_| files.pop());
        let m = Manifest {
            schema: 1,
            name: r.to_string(),
            source: Source::Local {
                name: r.name.clone(),
                tag: r.tag.clone(),
                origin: first.display().to_string(),
            },
            files,
            pulled_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            // a local file has no generation_config.json to read
            params: Default::default(),
            vision,
        };
        let model = match self.commit(&m) {
            Ok(model) => model,
            Err(e) => {
                for p in &created {
                    std::fs::remove_file(p).ok();
                }
                return Err(e);
            }
        };
        if replacing {
            // blobs only the replaced files used. The add itself is done:
            // a failure here only leaves unused blobs for a later collection.
            if let Err(e) = self.gc() {
                eprintln!("adding {}: removing unused blobs: {e}", m.name);
            }
        }
        Ok(model)
    }

    /// Put one file in the blobs and return its SHA-256 and size. Every
    /// blob accepted holds exactly the bytes hashed: a copy is hashed as
    /// it's written; a hard link is to the very file hashed, unchanged
    /// meanwhile; a blob already there is hashed again unless it is that
    /// file. Blobs this creates are pushed to `created`.
    async fn place(
        &self,
        src: &Path,
        name: &str,
        mode: AddMode,
        created: &mut Vec<PathBuf>,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<(String, u64), Error> {
        let changed = || {
            Error::Invalid(format!(
                "{}: changed while it was being added; try again",
                src.display()
            ))
        };
        let blobs = self.root.join("blobs/sha256");
        std::fs::create_dir_all(&blobs)?;
        // unique to this file of this add, even with adds running at once
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let temp = blobs.join(format!(
            "add-{}-{}.partial",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        if mode == AddMode::Copy {
            // A copy of its own, even if the blob exists as a link to src.
            created.push(temp.clone());
            let (sha, size) = copy_hashed(src, &temp, name, progress).await?;
            let dest = self.blob_path(&sha);
            let new = !dest.exists();
            tokio::fs::rename(&temp, &dest).await?;
            created.pop();
            if new {
                created.push(dest);
            }
            return Ok((sha, size));
        }
        let before = std::fs::metadata(src)?;
        let (sha, size) = hash_file(src, name, progress).await?;
        let after = std::fs::metadata(src)?;
        if !same_file_state(&before, &after) {
            return Err(changed());
        }
        let dest = self.blob_path(&sha);
        if let Ok(have) = std::fs::metadata(&dest) {
            use std::os::unix::fs::MetadataExt;
            if (have.dev(), have.ino()) == (after.dev(), after.ino()) {
                return Ok((sha, size));
            }
            if have.len() == size && hash_file(&dest, name, progress).await?.0 == sha {
                return Ok((sha, size));
            }
            // a blob that isn't what its name says: replace it below
        }
        let new = !dest.exists();
        created.push(temp.clone());
        if tokio::fs::hard_link(src, &temp).await.is_ok() {
            // still the file that was hashed?
            if !std::fs::metadata(&temp).is_ok_and(|m| same_file_state(&after, &m)) {
                return Err(changed());
            }
        } else {
            // another filesystem: copy, and check the copy is what was hashed
            let (copied, _) = copy_hashed(src, &temp, name, progress).await?;
            if copied != sha {
                return Err(changed());
            }
        }
        tokio::fs::rename(&temp, &dest).await?;
        created.pop();
        if new {
            created.push(dest);
        }
        Ok((sha, size))
    }

    /// Write the manifest and the symlink folder. A model already there is
    /// replaced only once the new folder and manifest are fully written: if
    /// anything fails first, the old one is left as it was.
    fn commit(&self, m: &Manifest) -> Result<Model, Error> {
        let (ns, tag) = m.source.key();
        // the folder replaced below is the tag's own, never its repo's
        if tag.is_empty() || tag == "." || tag == ".." || tag.contains('/') {
            return Err(Error::Manifest(format!(
                "{}: {tag:?} isn't a tag a model can be stored under",
                m.name
            )));
        }
        let dir = self.model_dir(&ns, &tag);
        let parent = dir.parent().unwrap();
        std::fs::create_dir_all(parent)?;
        let leaf = dir.file_name().unwrap().to_string_lossy().into_owned();
        let pid = std::process::id();
        let new_dir = parent.join(format!(".{leaf}.new-{pid}"));
        let old_dir = parent.join(format!(".{leaf}.old-{pid}"));
        if new_dir.exists() {
            std::fs::remove_dir_all(&new_dir)?;
        }
        std::fs::create_dir_all(&new_dir)?;
        let depth = dir.strip_prefix(&self.root).unwrap().components().count();
        let up: PathBuf = std::iter::repeat_n("..", depth).collect();
        let written = (|| -> Result<PathBuf, Error> {
            for f in &m.files {
                let base = f.path.rsplit('/').next().unwrap();
                std::os::unix::fs::symlink(
                    up.join("blobs/sha256").join(&f.sha256),
                    new_dir.join(base),
                )?;
            }
            if let Some(v) = &m.vision {
                std::os::unix::fs::symlink(
                    up.join("blobs/sha256").join(&v.sha256),
                    new_dir.join(vision_name(m, v)),
                )?;
            }
            let mp = self.manifest_path(&ns, &tag);
            std::fs::create_dir_all(mp.parent().unwrap())?;
            let tmp = mp.with_extension("json.tmp");
            std::fs::write(
                &tmp,
                serde_json::to_vec_pretty(m).map_err(|e| Error::Manifest(e.to_string()))?,
            )?;
            Ok(tmp)
        })();
        let tmp = match written {
            Ok(t) => t,
            Err(e) => {
                std::fs::remove_dir_all(&new_dir).ok();
                return Err(e);
            }
        };
        // Swap the folders, then the manifest; put the old folder back if
        // the swap fails.
        let had_old = dir.exists();
        if had_old {
            if old_dir.exists() {
                std::fs::remove_dir_all(&old_dir)?;
            }
            std::fs::rename(&dir, &old_dir)?;
        }
        if let Err(e) = std::fs::rename(&new_dir, &dir) {
            if had_old {
                std::fs::rename(&old_dir, &dir).ok();
            }
            std::fs::remove_dir_all(&new_dir).ok();
            std::fs::remove_file(&tmp).ok();
            return Err(e.into());
        }
        if let Err(e) = std::fs::rename(&tmp, self.manifest_path(&ns, &tag)) {
            // put the old folder back with the old manifest, which is
            // still in place
            std::fs::remove_dir_all(&dir).ok();
            if had_old {
                std::fs::rename(&old_dir, &dir).ok();
            }
            std::fs::remove_file(&tmp).ok();
            return Err(e.into());
        }
        if had_old {
            std::fs::remove_dir_all(&old_dir).ok();
        }
        self.model_of(m.clone())
    }

    fn model_of(&self, manifest: Manifest) -> Result<Model, Error> {
        let (ns, tag) = manifest.source.key();
        let first = manifest
            .files
            .first()
            .ok_or_else(|| Error::Manifest(format!("{} has no files", manifest.name)))?;
        let dir = self.model_dir(&ns, &tag);
        let path = dir.join(first.path.rsplit('/').next().unwrap());
        // a model without its vision file still answers text
        let vision = manifest
            .vision
            .as_ref()
            .filter(|v| self.has_blob(v))
            .map(|v| dir.join(vision_name(&manifest, v)));
        Ok(Model {
            manifest,
            path,
            vision,
        })
    }

    fn has_blob(&self, f: &FileEntry) -> bool {
        std::fs::metadata(self.blob_path(&f.sha256)).is_ok_and(|md| md.len() == f.size)
    }

    /// Whether the store has a model's manifest, complete or not.
    pub fn has_manifest(&self, r: &ModelRef) -> Result<bool, Error> {
        match ref_key(r) {
            Some((ns, tag)) => Ok(self.manifest_path(&ns, &tag).try_exists()?),
            None => Ok(false),
        }
    }

    /// A pulled model, if present and complete.
    pub fn get(&self, r: &ModelRef) -> Result<Option<Model>, Error> {
        let Some((ns, tag)) = ref_key(r) else {
            return Ok(None);
        };
        let p = self.manifest_path(&ns, &tag);
        if !p.exists() {
            return Ok(None);
        }
        let m: Manifest = serde_json::from_slice(&std::fs::read(&p)?)
            .map_err(|e| Error::Manifest(format!("{}: {e}", p.display())))?;
        let complete = m.files.iter().all(|f| self.has_blob(f));
        Ok(if complete {
            Some(self.model_of(m)?)
        } else {
            None
        })
    }

    /// Every pulled model. A manifest this version can't read (say, one a
    /// newer version wrote) is logged and left out, not an error.
    pub fn list(&self) -> Result<Vec<Model>, Error> {
        self.scan(false)
    }

    /// `strict`: fail on a manifest that can't be read rather than skip it.
    fn scan(&self, strict: bool) -> Result<Vec<Model>, Error> {
        let mut out = Vec::new();
        let mut stack = vec![self.root.join("manifests")];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d)? {
                let p = e?.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "json") {
                    let m = std::fs::read(&p)
                        .map_err(Error::from)
                        .and_then(|b| {
                            serde_json::from_slice::<Manifest>(&b)
                                .map_err(|e| Error::Manifest(e.to_string()))
                        })
                        .and_then(|m| self.model_of(m));
                    match m {
                        Ok(m) => out.push(m),
                        Err(e) if strict => {
                            return Err(Error::Manifest(format!("{}: {e}", p.display())));
                        }
                        Err(e) => eprintln!("{}: skipped: {e}", p.display()),
                    }
                }
            }
        }
        out.sort_by(|a, b| a.manifest.name.cmp(&b.manifest.name));
        Ok(out)
    }

    /// Remove a model, then any blobs no remaining model uses. Returns bytes freed.
    pub fn remove(&self, r: &ModelRef) -> Result<u64, Error> {
        let Some((ns, tag)) = ref_key(r) else {
            return Err(Error::Manifest(
                "removing needs a tagged hf.co, registry or local/ reference".into(),
            ));
        };
        let mp = self.manifest_path(&ns, &tag);
        if !mp.exists() {
            return Err(Error::NotFound(format!("{}", ns.join(&tag).display())));
        }
        std::fs::remove_file(&mp)?;
        let dir = self.model_dir(&ns, &tag);
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        self.gc()
    }

    /// Delete blobs no manifest references. Partial downloads are kept so an
    /// interrupted pull can resume.
    pub fn gc(&self) -> Result<u64, Error> {
        // strict: a blob an unreadable manifest uses must not look unused
        let used: std::collections::HashSet<String> = self
            .scan(true)?
            .into_iter()
            .flat_map(|m| {
                let blobs: Vec<String> = m.manifest.blobs().map(|f| f.sha256.clone()).collect();
                blobs
            })
            .collect();
        let mut freed = 0;
        for e in std::fs::read_dir(self.root.join("blobs/sha256"))? {
            let e = e?;
            let name = e.file_name().to_string_lossy().into_owned();
            if name.ends_with(".partial") {
                // A download's partial is kept so the pull can resume. An
                // add's is never resumed: callers serialise adds with this
                // collection, so one still here is from an add that was
                // interrupted, and nothing will ever use it.
                if name.starts_with("add-") {
                    freed += e.metadata()?.len();
                    std::fs::remove_file(e.path())?;
                }
                continue;
            }
            if !used.contains(&name) {
                freed += e.metadata()?.len();
                std::fs::remove_file(e.path())?;
            }
        }
        Ok(freed)
    }
}

/// The commit `main` points to, and its files.
async fn latest(hub: &hf::Hub, repo: &str) -> Result<(String, Vec<hf::RepoFile>), Error> {
    let revision = hub.revision(repo, "main").await?;
    let files = hub.files(repo, &revision).await?;
    Ok((revision, files))
}

/// The vision file to store from a repo's files. It is optional: one that
/// can't be verified is left out.
fn vision_in(
    files: &[hf::RepoFile],
    name: &str,
    note: &mut (dyn FnMut(String) + Send),
) -> Option<FileEntry> {
    let f = hf::select_vision(files).unwrap_or_else(|e| {
        note(format!("{name}: ignoring the vision file: {e}"));
        None
    })?;
    Some(FileEntry {
        path: f.path.clone(),
        sha256: f.sha256.clone().expect("select_vision() requires hashes"),
        size: f.size,
    })
}

/// The vision file's name in the model's folder: its own, unless a weights
/// file has it.
fn vision_name(m: &Manifest, v: &FileEntry) -> String {
    let base = |p: &str| p.rsplit('/').next().unwrap_or(p).to_string();
    let name = base(&v.path);
    if m.files.iter().any(|f| base(&f.path) == name) {
        format!("vision-{name}")
    } else {
        name
    }
}

/// The one `mmproj*.gguf` in the folder of `model`; `None` if there is none,
/// or several to choose between.
pub fn vision_beside(model: &Path) -> Option<PathBuf> {
    let mut found = std::fs::read_dir(model.parent()?)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p != model && p.is_file())
        .filter(|p| {
            p.file_name().is_some_and(|n| {
                let n = n.to_string_lossy().to_ascii_lowercase();
                n.starts_with("mmproj") && n.ends_with(".gguf")
            })
        });
    let one = found.next()?;
    found.next().is_none().then_some(one)
}

/// The header of a vision file, or why `path` isn't one.
fn check_vision(path: &Path) -> Result<aie_gguf::Gguf, Error> {
    let bad = |e: String| Error::Invalid(format!("{}: not a vision file: {e}", path.display()));
    // the header only is read, and a FIFO would block
    if !std::fs::metadata(path).is_ok_and(|m| m.is_file()) {
        return Err(bad("not a file".into()));
    }
    let g = aie_gguf::Gguf::open(path).map_err(|e| bad(e.to_string()))?;
    match g.architecture() {
        Some("clip") => Ok(g),
        a => Err(bad(format!(
            "its architecture is {}, not clip",
            a.unwrap_or("unnamed")
        ))),
    }
}

/// SHA-256 and size of a file, reporting progress as `name`.
async fn hash_file(
    path: &Path,
    name: &str,
    progress: &mut (dyn FnMut(Progress) + Send),
) -> Result<(String, u64), Error> {
    let mut f = tokio::fs::File::open(path).await?;
    let total = f.metadata().await?.len();
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    let mut done = 0u64;
    progress(Progress {
        file: name.into(),
        done,
        total,
    });
    loop {
        let n = f.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        done += n as u64;
        progress(Progress {
            file: name.into(),
            done,
            total,
        });
    }
    if done != total {
        return Err(Error::Invalid(format!(
            "{}: read {done} bytes, expected {total} (did it change while adding?)",
            path.display()
        )));
    }
    Ok((hex(&hasher.finalize()), done))
}

/// Whether two GGUF headers describe the same model file: the same
/// metadata, tensor table and data offset.
fn same_gguf(a: &aie_gguf::Gguf, b: &aie_gguf::Gguf) -> bool {
    a.metadata == b.metadata && a.tensors == b.tensors && a.data_offset == b.data_offset
}

/// Same file, same length, same modification time.
fn same_file_state(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    (a.dev(), a.ino(), a.len(), a.mtime(), a.mtime_nsec())
        == (b.dev(), b.ino(), b.len(), b.mtime(), b.mtime_nsec())
}

/// Copy `src` to `dest`, hashing what is written. Returns its SHA-256 and size.
async fn copy_hashed(
    src: &Path,
    dest: &Path,
    name: &str,
    progress: &mut (dyn FnMut(Progress) + Send),
) -> Result<(String, u64), Error> {
    let mut f = tokio::fs::File::open(src).await?;
    let total = f.metadata().await?.len();
    // never over an existing file: the name is this add's alone
    let mut out = tokio::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dest)
        .await?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 << 20];
    let mut done = 0u64;
    progress(Progress {
        file: name.into(),
        done,
        total,
    });
    loop {
        let n = f.read(&mut buf).await?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n]).await?;
        done += n as u64;
        progress(Progress {
            file: name.into(),
            done,
            total,
        });
    }
    out.flush().await?;
    out.sync_all().await?;
    if done != total {
        return Err(Error::Invalid(format!(
            "{}: read {done} bytes, expected {total} (did it change while adding?)",
            src.display()
        )));
    }
    Ok((hex(&hasher.finalize()), done))
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
