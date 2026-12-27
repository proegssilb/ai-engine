//! The audio codec of a GGUF model that writes audio tokens: what makes it a
//! text-to-speech model. It is installed beside the model, from a codec repo
//! or a folder: `config.json` and the weights, linked as `codec/NAME` in the
//! model's folder. Only a model with the token layout the codec reads takes
//! one.
//!
//! What the weights hold is checked when the model is loaded.

use crate::{
    AddMode, Codec, Error, FileEntry, Format, HfRef, Manifest, Model, ModelRef, Progress,
    SCHEMA_CODEC, Store, bundle, hf, now, verify::is_sha256,
};
use std::path::{Path, PathBuf};

/// The codec's folder in the model's.
pub(crate) const DIR: &str = "codec";
const CONFIG: &str = "config.json";
/// The names the weights can have; the first there is taken.
const WEIGHTS: [&str; 2] = ["model.safetensors", "pytorch_model.bin"];
/// The largest codec weights: SNAC's are under 100 MB.
pub(crate) const MAX_WEIGHTS: u64 = 1 << 30;

/// A codec that a pull is going to install.
struct Plan {
    repo: String,
    revision: String,
    config: Vec<u8>,
    weights: hf::RepoFile,
}

/// A codec folder that an add is going to install.
pub(crate) struct Folder {
    dir: PathBuf,
    config: Vec<u8>,
    weights: &'static str,
}

/// Whether `path` is one a codec's file can have.
pub(crate) fn is_path(path: &str) -> bool {
    path.strip_prefix(DIR)
        .and_then(|p| p.strip_prefix('/'))
        .is_some_and(|n| n == CONFIG || WEIGHTS.contains(&n))
}

fn path_of(name: &str) -> String {
    format!("{DIR}/{name}")
}

/// Whether `config.json` is that of the SNAC codec a model's audio tokens are
/// for: 24 kHz, three codebooks of 4096 at strides 4, 2 and 1.
fn check_config(data: &[u8], of: &str) -> Result<(), Error> {
    let bad = |why: &str| Error::Invalid(format!("{of}: {CONFIG}: {why}"));
    let v: serde_json::Value = serde_json::from_slice(data).map_err(|_| bad("isn't JSON"))?;
    if v["sampling_rate"].as_u64() != Some(24_000) {
        return Err(bad("not a SNAC codec of 24 kHz"));
    }
    let strides: Option<Vec<u64>> = v["vq_strides"]
        .as_array()
        .and_then(|a| a.iter().map(serde_json::Value::as_u64).collect());
    if strides.as_deref() != Some(&[4, 2, 1]) {
        return Err(bad("not a SNAC codec with vq_strides 4, 2, 1"));
    }
    let size = &v["codebook_size"];
    let fits = |v: &serde_json::Value| v.as_u64() == Some(4096);
    if !(fits(size)
        || size
            .as_array()
            .is_some_and(|a| a.len() == 3 && a.iter().all(fits)))
    {
        return Err(bad("not a SNAC codec with codebooks of 4096"));
    }
    Ok(())
}

fn not_gguf(of: &str) -> Error {
    Error::Invalid(format!("{of}: only a GGUF model takes a codec"))
}

/// The folder of an add, checked before anything is placed.
pub(crate) fn folder(dir: &Path) -> Result<Folder, Error> {
    let dir = std::path::absolute(dir)?;
    let of = dir.display().to_string();
    // a symlink (as in the Hub's own cache) is followed; a FIFO would block
    let size = |n: &str| {
        std::fs::metadata(dir.join(n))
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len())
    };
    let Some(len) = size(CONFIG) else {
        return Err(Error::Invalid(format!("{of}: no {CONFIG}")));
    };
    if len > bundle::MAX_SMALL {
        return Err(Error::Invalid(format!("{of}: {CONFIG} is too large")));
    }
    let config = std::fs::read(dir.join(CONFIG))?;
    check_config(&config, &of)?;
    let Some((weights, len)) = WEIGHTS.iter().find_map(|n| Some((*n, size(n)?))) else {
        return Err(Error::Invalid(format!(
            "{of}: neither {} nor {} is there",
            WEIGHTS[0], WEIGHTS[1]
        )));
    };
    if len > MAX_WEIGHTS {
        return Err(Error::Invalid(format!("{of}: {weights} is too large")));
    }
    Ok(Folder {
        dir,
        config,
        weights,
    })
}

impl Store {
    /// The installed model a codec for `model` goes into. A Hugging Face name
    /// without a tag means the one tag installed, or of several `Q4_K_M`.
    fn codec_target(&self, model: &ModelRef) -> Result<Option<Model>, Error> {
        let mut model = model.clone();
        if let ModelRef::Hf(h) = &mut model
            && h.tag.is_none()
        {
            let mut tags = self.hf_tags(&h.repo)?;
            if tags.len() > 1 {
                match tags.iter().find(|t| *t == "Q4_K_M") {
                    Some(t) => tags = vec![t.clone()],
                    None => return Err(Error::AmbiguousTag { offered: tags }),
                }
            }
            h.tag = tags.pop();
        }
        self.get(&model)
    }

    /// Install the codec of the repo `codec` into the GGUF model `model`,
    /// which is pulled first if it isn't installed. An installed model's
    /// files aren't downloaded again. It replaces a codec added before.
    pub async fn pull_codec(
        &self,
        hub: &hf::Hub,
        model: &ModelRef,
        codec: &HfRef,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Model, Error> {
        if codec.tag.is_some() {
            return Err(Error::Invalid(format!(
                "{codec}: name the codec repo without a tag"
            )));
        }
        if let Some(have) = self.codec_target(model)? {
            let m = have.manifest;
            self.check_takes_codec(&m).await?;
            let plan = self.plan_codec(hub, codec, m.codec.as_ref()).await?;
            return self.install_codec(hub, m, plan, progress).await;
        }
        // a codec repo that won't do is refused before any weights
        let (plan, pulled) = match model {
            ModelRef::Hf(h) => {
                let plan = self.plan_codec(hub, codec, None).await?;
                (plan, self.pull_with(hub, h, None, true, progress).await?)
            }
            ModelRef::Oci(o) => {
                let plan = self.plan_codec(hub, codec, None).await?;
                (plan, self.pull_oci(o, progress).await?)
            }
            _ => return Err(Error::NotFound(format!("not installed: {model:?}"))),
        };
        let m = pulled.manifest;
        self.check_takes_codec(&m).await?;
        self.install_codec(hub, m, plan, progress).await
    }

    /// Refuse a model that isn't a GGUF with the tokens a codec reads.
    async fn check_takes_codec(&self, m: &Manifest) -> Result<(), Error> {
        if m.format != Format::Gguf {
            return Err(not_gguf(&m.name));
        }
        let first = m
            .files
            .first()
            .ok_or_else(|| Error::Manifest(format!("{} has no files", m.name)))?;
        let blob = self.blob_path(&first.sha256);
        let layout = tokio::task::spawn_blocking(move || {
            let g = aie_gguf::Gguf::open_header(blob).map_err(|e| e.to_string())?;
            aie_gguf::orpheus_layout(&g)
        })
        .await
        .map_err(|e| Error::Manifest(e.to_string()))?;
        layout.map_err(|why| Error::Invalid(format!("{}: can't take a codec: {why}", m.name)))
    }

    /// Read a codec repo and check it. Only `config.json` is downloaded.
    async fn plan_codec(
        &self,
        hub: &hf::Hub,
        codec: &HfRef,
        installed: Option<&Codec>,
    ) -> Result<Plan, Error> {
        let repo = &codec.repo;
        let of = format!("hf.co/{repo}");
        let revision = hub.revision(repo, "main").await?;
        let files = hub.files(repo, &revision).await?;
        // exact names at the repo's root: nothing the repo lists is a path
        let find = |name: &str| files.iter().find(|f| f.path == name);
        let config = find(CONFIG).ok_or_else(|| Error::Invalid(format!("{of}: no {CONFIG}")))?;
        let weights = WEIGHTS.iter().find_map(|n| find(n)).ok_or_else(|| {
            Error::Invalid(format!(
                "{of}: neither {} nor {} is there",
                WEIGHTS[0], WEIGHTS[1]
            ))
        })?;
        if weights.size > MAX_WEIGHTS {
            return Err(Error::Invalid(format!(
                "{of}: {}: {} bytes is too large for a codec (limit {MAX_WEIGHTS})",
                weights.path, weights.size
            )));
        }
        if !weights.sha256.as_deref().is_some_and(is_sha256) {
            return Err(Error::Http(format!(
                "{of}: {}: no SHA-256, can't verify it",
                weights.path
            )));
        }
        let have = installed
            .iter()
            .flat_map(|c| &c.files)
            .find(|f| f.path == path_of(CONFIG));
        let config = self.small_file(hub, repo, &revision, config, have).await?;
        check_config(&config, &of)?;
        Ok(Plan {
            repo: repo.clone(),
            revision,
            config,
            weights: weights.clone(),
        })
    }

    async fn install_codec(
        &self,
        hub: &hf::Hub,
        mut m: Manifest,
        plan: Plan,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Model, Error> {
        let f = &plan.weights;
        let path = path_of(&f.path);
        let sha = f.sha256.clone().expect("plan_codec() requires hashes");
        let url = hub.file_url(&plan.repo, &plan.revision, &f.path);
        self.fetch(&|u| hub.get(u), &url, &path, &sha, f.size, progress)
            .await?;
        let size = plan.config.len() as u64;
        let config = FileEntry {
            path: path_of(CONFIG),
            sha256: self.store_bytes(&plan.config).await?,
            size,
        };
        progress(Progress {
            file: config.path.clone(),
            done: size,
            total: size,
            downloading: true,
        });
        let old = m.codec.replace(Codec {
            repo: plan.repo,
            revision: plan.revision,
            files: vec![
                config,
                FileEntry {
                    path,
                    sha256: sha,
                    size: f.size,
                },
            ],
        });
        m.schema = SCHEMA_CODEC;
        m.pulled_at = now();
        let model = self.commit(&m)?;
        self.drop_replaced(old.iter().flat_map(|c| &c.files), &model.manifest);
        Ok(model)
    }

    /// The codec of the model already under `r`, for a new pull of it to
    /// keep: downloaded again where gone. A file that can't be is kept, for
    /// `verify` to report.
    pub(crate) async fn keep_codec(
        &self,
        hub: Option<&hf::Hub>,
        r: &ModelRef,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Option<Codec> {
        let codec = self.manifest(r).ok().flatten()?.codec?;
        // a registry's pull has no Hub, and a folder's codec no repo
        let Some(hub) = hub.filter(|_| !codec.revision.is_empty()) else {
            return Some(codec);
        };
        for f in &codec.files {
            if !is_sha256(&f.sha256) || self.has_blob(f) {
                continue;
            }
            let source = f.path.rsplit('/').next().unwrap_or(&f.path);
            let url = hub.file_url(&codec.repo, &codec.revision, source);
            if let Err(e) = self
                .fetch(&|u| hub.get(u), &url, &f.path, &f.sha256, f.size, progress)
                .await
            {
                eprintln!("{}: couldn't download it again: {e}", f.path);
            }
        }
        Some(codec)
    }

    /// Place a codec folder's files in the blobs.
    pub(crate) async fn place_codec(
        &self,
        codec: &Folder,
        mode: AddMode,
        created: &mut Vec<PathBuf>,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Codec, Error> {
        let mut files = Vec::new();
        for name in [CONFIG, codec.weights] {
            let source = codec.dir.join(name);
            let real = std::fs::canonicalize(&source)
                .map_err(|e| Error::NotFound(format!("{}: {e}", source.display())))?;
            let path = path_of(name);
            let (sha256, size) = self.place(&real, &path, mode, created, progress).await?;
            // what was placed must be what was checked
            if name == CONFIG && sha256 != bundle::sha256_of(&codec.config) {
                return Err(Error::Invalid(format!(
                    "{}: changed while it was being added; try again",
                    source.display()
                )));
            }
            files.push(FileEntry { path, sha256, size });
        }
        Ok(Codec {
            repo: codec.dir.display().to_string(),
            revision: String::new(),
            files,
        })
    }
}
