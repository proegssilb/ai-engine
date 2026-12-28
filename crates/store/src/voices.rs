//! Voices from a voices repo, installed into a bundle of a family that takes
//! them, as `voices/NAME.safetensors`.
//!
//! A voices repo has a `voices.jsonl` at its root, one JSON object per line,
//! with at least `name` and `filename` (the voice file's path in the repo);
//! `language` and `locale` are read too. Without it, its
//! `voices/*.safetensors` are taken under their file names. This is the
//! layout the `ptts` crate reads. Everything in it comes from a remote
//! service: names are checked before they become file names.
//!
//! What a voice file holds is checked when the model is loaded.

use crate::{
    BUNDLE_TAG, Error, FileEntry, Format, HfRef, Manifest, Model, ModelRef, Progress,
    SCHEMA_VOICES, Store, VoiceFile, Voices, bundle, hf, now, verify::is_sha256,
};
use std::collections::HashSet;

const CATALOG: &str = "voices.jsonl";
/// The name of the voice a model has outside `voices/`.
const DEFAULT_NAME: &str = "default";
/// More voices than a catalog has, and as many as a model loads.
const MAX_VOICES: usize = 4096;
/// The longest NAME, in bytes: room is left for a suffix and the extension.
const MAX_NAME: usize = 200;

/// The voices a pull is going to install: where each goes, and what of the
/// voices repo it is.
pub(crate) struct Plan {
    repo: String,
    revision: String,
    files: Vec<(String, hf::RepoFile)>,
}

/// A line of a catalog, or a file of a repo without one.
struct Listed {
    name: String,
    path: String,
    language: Option<String>,
}

pub(crate) fn no_voices(of: &str, kind: &str) -> Error {
    Error::Invalid(format!("{of}: a {kind} model has no voices"))
}

/// The names (folded) that voices among `paths` have, and `default`, which a
/// model refuses as a name in `voices/`.
pub(crate) fn taken<'a>(paths: impl Iterator<Item = &'a str>) -> HashSet<String> {
    paths
        .filter_map(bundle::voice_name)
        .map(str::to_lowercase)
        .chain([DEFAULT_NAME.to_string()])
        .collect()
}

/// `name`, or `name-2` and so on: one no other voice has, whatever the case.
fn unique(name: &str, taken: &mut HashSet<String>) -> String {
    let mut out = name.to_string();
    let mut n = 1;
    while !taken.insert(out.to_lowercase()) {
        n += 1;
        out = format!("{name}-{n}");
    }
    out
}

fn path_of(name: &str) -> String {
    format!("{}/{name}.safetensors", bundle::VOICES_DIR)
}

/// The primary subtag: `pt` of `pt-BR`.
fn primary(language: &str) -> String {
    let p = language.split(['-', '_']).next().unwrap_or_default();
    p.to_ascii_lowercase()
}

/// The languages a model's `config.json` lists; `None` if it doesn't say.
fn languages(config: &[u8]) -> Option<HashSet<String>> {
    let v: serde_json::Value = serde_json::from_slice(config).ok()?;
    let out: HashSet<String> = v
        .get("languages")?
        .as_array()?
        .iter()
        .filter_map(|l| l.as_str())
        .map(primary)
        .collect();
    (!out.is_empty()).then_some(out)
}

fn catalog(data: &[u8], of: &str) -> Result<Vec<Listed>, Error> {
    let bad = |line: usize, why: String| {
        Error::Invalid(format!("{of}: {CATALOG}: line {}: {why}", line + 1))
    };
    let text = std::str::from_utf8(data)
        .map_err(|_| Error::Invalid(format!("{of}: {CATALOG}: isn't UTF-8")))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value =
            serde_json::from_str(line).map_err(|e| bad(i, format!("isn't JSON: {e}")))?;
        let text = |key: &str| v.get(key).and_then(|x| x.as_str()).map(String::from);
        let need = |key: &str| text(key).ok_or_else(|| bad(i, format!("no {key}")));
        out.push(Listed {
            name: need("name")?,
            path: need("filename")?,
            language: text("language").or_else(|| text("locale")),
        });
    }
    Ok(out)
}

impl Store {
    /// Install the voices of the repo `voices` into the bundle `model`,
    /// which is pulled first if it isn't installed. They replace any voices
    /// added before; the model's own stay.
    pub async fn pull_voices(
        &self,
        hub: &hf::Hub,
        model: &ModelRef,
        voices: &HfRef,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Model, Error> {
        if voices.tag.is_some() {
            return Err(Error::Invalid(format!(
                "{voices}: name the voices repo without a tag"
            )));
        }
        let installed = match model {
            ModelRef::Hf(h) => ModelRef::Hf(HfRef {
                repo: h.repo.clone(),
                tag: h.tag.clone().or_else(|| Some(BUNDLE_TAG.into())),
            }),
            other => other.clone(),
        };
        if let Some(have) = self.get(&installed)? {
            return self.add_voices(hub, have.manifest, voices, progress).await;
        }
        match model {
            ModelRef::Hf(h) => self.pull_with(hub, h, Some(voices), false, progress).await,
            ModelRef::Oci(o) => Err(no_voices(&o.to_string(), "registry's GGUF")),
            _ => Err(Error::NotFound(format!("not installed: {model:?}"))),
        }
    }

    async fn add_voices(
        &self,
        hub: &hf::Hub,
        mut m: Manifest,
        voices: &HfRef,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Model, Error> {
        if m.format != Format::Safetensors {
            return Err(no_voices(&m.name, "GGUF"));
        }
        let kind = m.architecture.clone().unwrap_or_default();
        if !bundle::family(&kind).is_some_and(|f| f.voices) {
            return Err(no_voices(&m.name, &kind));
        }
        let config = match m.files.iter().find(|f| f.path == bundle::CONFIG) {
            Some(f) => self.small_blob(f).await,
            None => None,
        };
        let config = config.ok_or_else(|| {
            Error::Invalid(format!(
                "{}: its config.json is damaged; run `ai-engine verify`",
                m.name
            ))
        })?;
        let taken = taken(m.files.iter().map(|f| f.path.as_str()));
        let plan = self
            .plan_voices(hub, voices, &config, taken, progress)
            .await?;
        let old = m.voices.take();
        m.voices = Some(self.fetch_voices(hub, plan, old.as_ref(), progress).await?);
        m.schema = SCHEMA_VOICES;
        m.pulled_at = now();
        let model = self.commit(&m)?;
        self.drop_voices(old.as_ref(), &model.manifest);
        Ok(model)
    }

    /// Read a voices repo and choose what of it to install into a model with
    /// this `config.json`, whose own voices are `taken`. Only the catalog is
    /// downloaded.
    pub(crate) async fn plan_voices(
        &self,
        hub: &hf::Hub,
        voices: &HfRef,
        config: &[u8],
        mut taken: HashSet<String>,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Plan, Error> {
        let repo = &voices.repo;
        let of = format!("hf.co/{repo}");
        if voices.tag.is_some() {
            return Err(Error::Invalid(format!(
                "{voices}: name the voices repo without a tag"
            )));
        }
        let revision = hub.revision(repo, "main").await?;
        let files = hub.files(repo, &revision).await?;
        let by_path: std::collections::HashMap<&str, &hf::RepoFile> =
            files.iter().map(|f| (f.path.as_str(), f)).collect();
        let listed = match by_path.get(CATALOG) {
            Some(f) => {
                let data = bundle::download_small(hub, repo, &revision, f).await?;
                progress(Progress {
                    file: CATALOG.into(),
                    done: f.size,
                    total: f.size,
                    downloading: true,
                });
                catalog(&data, &of)?
            }
            None => {
                let mut out: Vec<Listed> = files
                    .iter()
                    .filter_map(|f| {
                        Some(Listed {
                            name: bundle::voice_name(&f.path)?.into(),
                            path: f.path.clone(),
                            language: None,
                        })
                    })
                    .collect();
                out.sort_by(|a, b| a.path.cmp(&b.path));
                out
            }
        };

        let wanted = languages(config);
        let mut chosen = Vec::new();
        for v in listed {
            if let (Some(wanted), Some(l)) = (&wanted, &v.language)
                && !wanted.contains(&primary(l))
            {
                continue;
            }
            let name = v.name.trim();
            if !bundle::plain_name(name) || name.len() > MAX_NAME {
                eprintln!(
                    "{of}: skipped voice {:?}: not usable as a file name",
                    v.name
                );
                continue;
            }
            let Some(&f) = by_path
                .get(v.path.as_str())
                .filter(|_| v.path.ends_with(".safetensors") && bundle::url_safe(&v.path))
            else {
                eprintln!(
                    "{of}: skipped voice {name}: {:?} isn't a voice file of the repo",
                    v.path
                );
                continue;
            };
            if f.size > bundle::MAX_VOICE {
                return Err(Error::Invalid(format!(
                    "{of}: {}: {} bytes is too large for a voice (limit {})",
                    f.path,
                    f.size,
                    bundle::MAX_VOICE
                )));
            }
            let verifiable = match &f.sha256 {
                Some(s) => is_sha256(s),
                None => f.oid.is_some(),
            };
            if !verifiable {
                return Err(Error::Http(format!(
                    "{of}: {}: no usable hash, can't verify it",
                    f.path
                )));
            }
            // counted with the model's own: it loads no more than this
            if taken.len() >= MAX_VOICES {
                return Err(Error::Invalid(format!(
                    "{of}: more than {MAX_VOICES} voices"
                )));
            }
            chosen.push((path_of(&unique(name, &mut taken)), f.clone()));
        }
        if chosen.is_empty() {
            return Err(Error::Invalid(format!(
                "{of}: no voices this model can use"
            )));
        }
        Ok(Plan {
            repo: repo.clone(),
            revision,
            files: chosen,
        })
    }

    pub(crate) async fn fetch_voices(
        &self,
        hub: &hf::Hub,
        plan: Plan,
        installed: Option<&Voices>,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Voices, Error> {
        let have: std::collections::HashMap<&str, &FileEntry> = installed
            .into_iter()
            .flat_map(|v| &v.files)
            .map(|v| (v.source.as_str(), &v.file))
            .collect();
        let mut out = Vec::new();
        for (path, f) in plan.files {
            let sha256 = match &f.sha256 {
                Some(sha) => {
                    let url = hub.file_url(&plan.repo, &plan.revision, &f.path);
                    self.fetch(&|u| hub.get(u), &url, &path, sha, f.size, progress)
                        .await?;
                    sha.clone()
                }
                None => {
                    let have = have.get(f.path.as_str()).copied();
                    let data = self
                        .small_file(hub, &plan.repo, &plan.revision, &f, have)
                        .await?;
                    let sha = self.store_bytes(&data).await?;
                    progress(Progress {
                        file: path.clone(),
                        done: f.size,
                        total: f.size,
                        downloading: true,
                    });
                    sha
                }
            };
            out.push(VoiceFile {
                file: FileEntry {
                    path,
                    sha256,
                    size: f.size,
                },
                source: f.path,
            });
        }
        Ok(Voices {
            repo: plan.repo,
            revision: plan.revision,
            files: out,
        })
    }

    /// Installed voices, carried into a new pull of the model: renamed where
    /// the model now has a voice of that name, and downloaded again if gone.
    /// One that can't be is kept, for `verify` to report.
    pub(crate) async fn keep_voices(
        &self,
        hub: &hf::Hub,
        mut voices: Voices,
        mut taken: HashSet<String>,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Voices {
        for v in &mut voices.files {
            if let Some(name) = bundle::voice_name(&v.file.path) {
                v.file.path = path_of(&unique(name, &mut taken));
            }
            let f = &v.file;
            if !is_sha256(&f.sha256) || !bundle::url_safe(&v.source) || self.has_blob(f) {
                continue;
            }
            let url = hub.file_url(&voices.repo, &voices.revision, &v.source);
            if let Err(e) = self
                .fetch(&|u| hub.get(u), &url, &f.path, &f.sha256, f.size, progress)
                .await
            {
                eprintln!("{}: couldn't download it again: {e}", f.path);
            }
        }
        voices
    }

    /// Remove the blobs of voices `old` that `now` replaced and no model
    /// uses.
    pub(crate) fn drop_voices(&self, old: Option<&Voices>, now: &Manifest) {
        self.drop_replaced(old.into_iter().flat_map(|v| &v.files).map(|v| &v.file), now);
    }

    /// Remove the blobs of files `old` that `now` replaced and no model
    /// uses. A failure only leaves unused blobs for a later collection.
    pub(crate) fn drop_replaced<'a>(
        &self,
        old: impl Iterator<Item = &'a FileEntry>,
        now: &Manifest,
    ) {
        let kept: HashSet<&str> = now.blobs().map(|f| f.sha256.as_str()).collect();
        let gone: HashSet<&str> = old
            .map(|f| f.sha256.as_str())
            .filter(|s| is_sha256(s) && !kept.contains(s))
            .collect();
        if gone.is_empty() {
            return;
        }
        // strict: a blob an unreadable manifest uses must not look unused
        let models = match self.scan(true) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("{}: removing replaced files: {e}", now.name);
                return;
            }
        };
        let used: HashSet<&str> = models
            .iter()
            .flat_map(|m| m.manifest.blobs().map(|f| f.sha256.as_str()))
            .collect();
        for sha in gone.difference(&used) {
            std::fs::remove_file(self.blob_path(sha)).ok();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_voices_repo_cannot_take_the_default_voices_name() {
        let mut names = taken([].into_iter());
        assert_eq!(unique("Default", &mut names), "Default-2");
    }
}
