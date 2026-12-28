//! Checking an installed model against what it should be, and repairing it.
//!
//! A Hugging Face model is compared with the files its repo has at the commit
//! it was pulled at (the manifest's `revision`): the weight parts of its tag,
//! and the vision file a pull of that commit takes; for a safetensors bundle,
//! the files a pull of that commit takes, whatever else the repo has by now
//! or had then. Every installed blob is checked for presence, size and
//! SHA-256. Voices added from a voices repo are compared with that repo at
//! the commit they were installed from. Other models have nothing to be
//! compared with here, so only their blobs are checked.
//!
//! Callers serialise this with pulls, adds and removals.

use crate::{
    Error, FileEntry, Format, Manifest, ModelRef, Progress, Source, Store, bundle, hash_file, hf,
    ref_key, vision_name,
};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VerifyOptions {
    /// Download missing and damaged files again. Otherwise nothing changes.
    pub repair: bool,
    /// Check blob sizes only, not their content.
    pub quick: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Problem {
    Missing,
    Damaged,
    /// Installed, but not part of the model. Never removed.
    Extra,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Finding {
    pub problem: Problem,
    pub file: String,
    pub detail: String,
    pub repaired: bool,
    /// The size of a missing or damaged file; 0 for other findings.
    pub size: u64,
    /// The bytes a repair has to download for it: 0 when a good copy is
    /// in the store already, or when it can't be downloaded.
    pub download: u64,
    /// Why it can't be downloaded, when it would have to be.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
    /// Why a repair didn't work.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// What checking one installed model found.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Report {
    pub model: String,
    pub store: PathBuf,
    pub quick: bool,
    /// False when a Hugging Face model couldn't be compared with its commit,
    /// so files may be missing that aren't listed.
    pub complete: bool,
    pub findings: Vec<Finding>,
    pub notes: Vec<String>,
}

impl Report {
    /// Compared in full, and nothing missing or damaged is left.
    pub fn ok(&self) -> bool {
        self.complete
            && self
                .findings
                .iter()
                .all(|f| f.repaired || f.problem == Problem::Extra)
    }

    fn find(&mut self, problem: Problem, file: &str, detail: impl Into<String>) -> usize {
        self.findings.push(Finding {
            problem,
            file: file.into(),
            detail: detail.into(),
            repaired: false,
            size: 0,
            download: 0,
            unavailable: None,
            error: None,
        });
        self.findings.len() - 1
    }
}

/// A file the model should have.
struct Wanted {
    file: FileEntry,
    kind: Kind,
    /// Where it can be downloaded from, if anywhere.
    from: Option<Origin>,
    /// The finding about it, if there is one.
    finding: Option<usize>,
    /// Not repaired (yet).
    bad: bool,
    /// Its blob is there with the right content, as far as was checked.
    stored: bool,
    /// This repair downloaded its blob.
    downloaded: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Weights,
    Vision,
    /// Added from a voices repo.
    Voice,
    /// The audio codec's.
    Codec,
}

struct Origin {
    repo: String,
    revision: String,
    path: String,
    /// For a file not stored with LFS: it is downloaded by git blob id.
    git: Option<hf::RepoFile>,
}

impl Manifest {
    /// Whether the manifest has `file` as a file of this kind.
    fn takes(&self, kind: Kind, file: &FileEntry) -> bool {
        match kind {
            Kind::Weights => self.files.contains(file),
            Kind::Vision => self.vision.as_ref() == Some(file),
            Kind::Voice => self.voice_files().any(|f| f == file),
            Kind::Codec => self.codec_files().any(|f| f == file),
        }
    }
}

/// The files a repo has for a model at its recorded commit.
struct Expected {
    files: Option<Vec<FileEntry>>,
    vision: Option<FileEntry>,
    /// Every file of the commit, to tell a choice made differently from a
    /// file that isn't there.
    all: Vec<hf::RepoFile>,
    /// Bundle files not stored with LFS, by name, with their git blob id.
    /// Their SHA-256 in `files` is the manifest's, or empty when that can't
    /// be the commit's file.
    git: HashMap<String, hf::RepoFile>,
}

/// A repo file as a manifest entry. Its hash names a file in the store and
/// comes from a remote service, so anything but a SHA-256 is refused.
fn entry(f: &hf::RepoFile) -> Result<FileEntry, String> {
    match &f.sha256 {
        Some(s) if is_sha256(s) => Ok(FileEntry {
            path: f.path.clone(),
            sha256: s.clone(),
            size: f.size,
        }),
        Some(s) => Err(format!(
            "{}: {s:?} isn't a SHA-256, can't verify it",
            f.path
        )),
        None => Err(format!("{}: no SHA-256, can't verify it", f.path)),
    }
}

/// 64 lowercase hex digits, as blobs are named.
pub(crate) fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn expected(files: Vec<hf::RepoFile>, tag: &str, notes: &mut Vec<String>) -> Expected {
    let weights = hf::select(&files, Some(tag))
        .map_err(|e| e.to_string())
        .and_then(|c| c.into_iter().map(entry).collect::<Result<Vec<_>, _>>())
        .map_err(|e| notes.push(format!("can't tell which weights it should have: {e}")))
        .ok();
    let vision = hf::select_vision(&files)
        .map_err(|e| e.to_string())
        .and_then(|f| f.map(entry).transpose())
        .unwrap_or_else(|e| {
            notes.push(format!("the repo's vision file is left out: {e}"));
            None
        });
    Expected {
        files: weights,
        vision,
        all: files,
        git: HashMap::new(),
    }
}

impl Store {
    /// The files a pull of this commit takes for a bundle. Errors are notes:
    /// the files are then unknown.
    async fn expected_bundle(
        &self,
        hub: &hf::Hub,
        commit: (&str, &str),
        m: &Manifest,
        all: Vec<hf::RepoFile>,
        quick: bool,
        notes: &mut Vec<String>,
    ) -> Expected {
        let mut git = HashMap::new();
        let files = self
            .bundle_files(hub, commit, m, &all, quick, &mut git)
            .await
            .map_err(|e| notes.push(format!("can't tell which files it should have: {e}")))
            .ok();
        Expected {
            files,
            vision: None,
            all,
            git,
        }
    }

    async fn bundle_files(
        &self,
        hub: &hf::Hub,
        (repo, revision): (&str, &str),
        m: &Manifest,
        all: &[hf::RepoFile],
        quick: bool,
        git: &mut HashMap<String, hf::RepoFile>,
    ) -> Result<Vec<FileEntry>, Error> {
        let find = |n: &str| all.iter().find(|f| f.path == n);
        let have = |n: &str| m.files.iter().find(|f| f.path == n);
        let family = m
            .architecture
            .as_deref()
            .and_then(bundle::family)
            .ok_or_else(|| Error::Manifest("a model of no family this version knows".into()))?;
        let mut names = Vec::new();
        if find(bundle::WEIGHTS).is_some() {
            names.push(bundle::WEIGHTS.to_string());
        } else if let Some(f) = find(bundle::INDEX) {
            let data = self
                .small_file(hub, repo, revision, f, have(bundle::INDEX))
                .await?;
            names = bundle::shards(&data, repo)?;
            names.push(bundle::INDEX.into());
        }
        if names.is_empty() {
            return Err(Error::NotFound("no weights at this commit".into()));
        }
        family.add_files(
            &mut names,
            |n| find(n).is_some(),
            all.iter().map(|f| f.path.as_str()),
        );
        let mut out = Vec::new();
        for n in &names {
            let f = find(n).ok_or_else(|| Error::NotFound(format!("{n}: not at this commit")))?;
            if f.sha256.is_some() {
                out.push(entry(f).map_err(Error::Manifest)?);
                continue;
            }
            let Some(oid) = f.oid.as_ref().filter(|_| f.size <= bundle::MAX_SMALL) else {
                return Err(Error::Manifest(format!("{n}: no hash, can't verify it")));
            };
            // the recorded SHA-256 stands unless the installed file is
            // intact and yet not the commit's
            let mut sha256 = String::new();
            if let Some(h) = have(n).filter(|h| h.size == f.size) {
                let other = !quick
                    && self
                        .small_blob(h)
                        .await
                        .is_some_and(|data| bundle::git_blob_id(&data) != *oid);
                if !other {
                    sha256 = h.sha256.clone();
                }
            }
            git.insert(n.clone(), f.clone());
            out.push(FileEntry {
                path: n.clone(),
                sha256,
                size: f.size,
            });
        }
        Ok(out)
    }

    /// Check the files added from another repo, voices or a codec, against
    /// that repo at the commit they came from, and list them in `wanted`.
    async fn check_added(
        &self,
        hub: &hf::Hub,
        added: Added<'_>,
        quick: bool,
        report: &mut Report,
        wanted: &mut Vec<Wanted>,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<(), Error> {
        let Added {
            kind,
            repo,
            revision,
            files,
        } = added;
        let (what, max) = match kind {
            Kind::Codec => ("codec", crate::codec::MAX_WEIGHTS),
            _ => ("voices", bundle::MAX_VOICE),
        };
        // a codec added from a folder has no repo to be compared with
        let folder = revision.is_empty();
        let listed = match folder {
            true => Ok(Vec::new()),
            false => hub.files(repo, revision).await,
        };
        if let Err(e) = &listed {
            report.complete = false;
            report.notes.push(format!(
                "couldn't list the {what} repo {repo} at {revision}: {e}"
            ));
        }
        let listed = listed.map(|files| {
            files
                .into_iter()
                .map(|f| (f.path.clone(), f))
                .collect::<HashMap<_, _>>()
        });
        for (had, source) in files {
            let mut file = had.clone();
            let at_commit = listed
                .as_ref()
                .ok()
                .and_then(|l| l.get(source))
                .filter(|_| bundle::url_safe(source));
            let mut git = None;
            if let Some(f) = at_commit {
                match &f.sha256 {
                    Some(sha) => file.sha256 = sha.clone(),
                    None => {
                        let other = f.size != file.size
                            || (!quick
                                && self.small_blob(&file).await.is_some_and(|data| {
                                    f.oid.as_deref() != Some(&bundle::git_blob_id(&data))
                                }));
                        if other {
                            file.sha256 = String::new();
                        }
                        git = Some(f.clone()).filter(|f| f.size <= bundle::MAX_SMALL.min(max));
                    }
                }
                file.size = f.size;
            }
            let problem = self.check_blob(&file, quick, progress).await?;
            let stored = problem.is_none();
            let finding = if file != *had {
                Some(report.find(
                    Problem::Damaged,
                    &file.path,
                    "the manifest's size or SHA-256 differs from the commit's",
                ))
            } else {
                problem.map(|(p, d)| report.find(p, &file.path, d))
            };
            let downloadable = at_commit.is_some_and(|f| f.size <= max)
                && (is_sha256(&file.sha256) || git.is_some());
            if let Some(i) = finding {
                report.findings[i].size = file.size;
                if !stored {
                    if downloadable {
                        report.findings[i].download = file.size;
                    } else {
                        report.findings[i].unavailable = Some(match &listed {
                            Ok(_) if folder => format!(
                                "it was added from a folder; add the model again (from {repo})"
                            ),
                            Ok(_) => {
                                "the commit it was installed from doesn't have this file".into()
                            }
                            Err(e) => format!("couldn't list the {what} repo: {e}"),
                        });
                    }
                }
            } else if !folder && listed.is_ok() && at_commit.is_none() {
                report.find(
                    Problem::Extra,
                    &file.path,
                    format!("in the manifest, but not a file of the {what} repo at its commit"),
                );
            }
            wanted.push(Wanted {
                file,
                kind,
                from: Some(Origin {
                    repo: repo.to_string(),
                    revision: revision.to_string(),
                    path: source.to_string(),
                    git,
                }),
                finding,
                bad: finding.is_some(),
                stored,
                downloaded: false,
            });
        }
        Ok(())
    }

    /// The manifest of an installed model, complete or not.
    pub fn manifest(&self, r: &ModelRef) -> Result<Option<Manifest>, Error> {
        let Some((ns, tag)) = ref_key(r) else {
            return Ok(None);
        };
        let p = self.manifest_path(&ns, &tag);
        if !p.try_exists()? {
            return Ok(None);
        }
        serde_json::from_slice(&std::fs::read(&p)?)
            .map(Some)
            .map_err(|e| Error::Manifest(format!("{}: {e}", p.display())))
    }

    /// The tags of a Hugging Face repo that have a manifest here.
    pub fn hf_tags(&self, repo: &str) -> Result<Vec<String>, Error> {
        let dir = self.root.join("manifests/hf.co").join(repo);
        let entries = match std::fs::read_dir(dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        let mut tags = Vec::new();
        for e in entries {
            let p = e?.path();
            if p.extension().is_some_and(|x| x == "json")
                && let Some(t) = p.file_stem()
            {
                tags.push(t.to_string_lossy().into_owned());
            }
        }
        tags.sort();
        Ok(tags)
    }

    /// Check an installed model, and with `repair` download what is missing
    /// or damaged from the commit the model was pulled at, never another one.
    pub async fn verify(
        &self,
        hub: &hf::Hub,
        r: &ModelRef,
        opts: VerifyOptions,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Report, Error> {
        let mut m = self
            .manifest(r)?
            .ok_or_else(|| Error::NotFound(format!("not installed: {r:?}")))?;
        let (ns, tag) = m.source.key();
        let mut report = Report {
            model: m.name.clone(),
            store: self.root.clone(),
            quick: opts.quick,
            complete: true,
            findings: Vec::new(),
            notes: Vec::new(),
        };

        let source = match &m.source {
            Source::Hf {
                repo,
                tag,
                revision,
            } => Some((repo.clone(), tag.clone(), revision.clone())),
            _ => {
                report
                    .notes
                    .push("not a Hugging Face model: only the installed files are checked".into());
                None
            }
        };
        // why nothing of the model can be downloaded, if nothing can
        let mut no_download = match &m.source {
            Source::Hf { .. } => None,
            Source::Local { origin, .. } => Some(format!(
                "a local model has no repo to download from; add it again (it was added from {origin})"
            )),
            Source::Oci { .. } => Some(
                "verify doesn't download from registries; remove the model and pull it again"
                    .into(),
            ),
        };
        let mut want = None;
        if let Some((repo, tag, revision)) = &source {
            match hub.files(repo, revision).await {
                Ok(files) => {
                    want = Some(match m.format {
                        Format::Gguf => expected(files, tag, &mut report.notes),
                        Format::Safetensors => {
                            self.expected_bundle(
                                hub,
                                (repo, revision),
                                &m,
                                files,
                                opts.quick,
                                &mut report.notes,
                            )
                            .await
                        }
                    })
                }
                Err(e) => {
                    report.complete = false;
                    no_download = Some(match &e {
                        Error::NotFound(_) => {
                            format!("commit {revision} is no longer on the Hub")
                        }
                        e => format!("couldn't list the repo at {revision}: {e}"),
                    });
                    report.notes.push(match e {
                        Error::NotFound(_) => format!(
                            "commit {revision} is no longer on the Hub: only the installed files are checked, and nothing is downloaded (another commit is never used)"
                        ),
                        e => format!("couldn't list the repo at {revision}: {e}"),
                    });
                }
            }
        }
        if want.as_ref().is_some_and(|w| w.files.is_none()) {
            report.complete = false;
        }

        // The files the model should have: the commit's, where known, else
        // the manifest's. An installed file the commit has, with that hash,
        // is as good as the one a pull would choose now.
        let mut wanted: Vec<Wanted> = Vec::new();
        let at_commit = |f: &FileEntry| {
            want.as_ref().is_some_and(|w| {
                w.all.iter().any(|r| {
                    r.path == f.path
                        && r.size == f.size
                        && (r.sha256.as_ref() == Some(&f.sha256) || w.git.contains_key(&f.path))
                })
            })
        };
        let weights = match want.as_ref().and_then(|w| w.files.as_ref()) {
            Some(files) => files.clone(),
            None => m.files.clone(),
        };
        let vision = match (&m.vision, want.as_ref().and_then(|w| w.vision.as_ref())) {
            (Some(have), Some(_)) if at_commit(have) => Some(have.clone()),
            (_, Some(v)) => Some(v.clone()),
            (have, None) => have.clone(),
        };
        let listed: Vec<(FileEntry, bool)> = weights
            .into_iter()
            .map(|f| (f, false))
            .chain(vision.map(|f| (f, true)))
            .collect();

        // bundle files that are downloaded by git blob id
        let by_git = |path: &str| want.as_ref().and_then(|w| w.git.get(path));

        for (file, vision) in listed {
            let had = if vision {
                m.vision.as_ref()
            } else {
                m.files.iter().find(|f| f.path == file.path)
            };
            let had = had.filter(|h| h.path == file.path);
            let problem = self.check_blob(&file, opts.quick, progress).await?;
            let stored = problem.is_none();
            let finding = match had {
                None => Some(report.find(
                    Problem::Missing,
                    &file.path,
                    "the model should have it, and its manifest doesn't list it",
                )),
                Some(h) if *h != file => Some(report.find(
                    Problem::Damaged,
                    &file.path,
                    "the manifest's size or SHA-256 differs from the commit's",
                )),
                Some(_) => problem.map(|(p, d)| report.find(p, &file.path, d)),
            };
            if let Some(i) = finding {
                report.findings[i].size = file.size;
                if !stored {
                    // only what the commit lists can be downloaded
                    let why = no_download.clone().or_else(|| {
                        (!(at_commit(&file)
                            && (is_sha256(&file.sha256) || by_git(&file.path).is_some())))
                        .then(|| "the commit it was pulled at doesn't have this file".into())
                    });
                    match why {
                        Some(why) => report.findings[i].unavailable = Some(why),
                        None => report.findings[i].download = file.size,
                    }
                }
            }
            let from = source.as_ref().map(|(repo, _, revision)| Origin {
                repo: repo.clone(),
                revision: revision.clone(),
                path: file.path.clone(),
                git: by_git(&file.path).cloned(),
            });
            wanted.push(Wanted {
                file,
                kind: if vision { Kind::Vision } else { Kind::Weights },
                from,
                finding,
                bad: finding.is_some(),
                stored,
                downloaded: false,
            });
        }

        for added in added(&m) {
            self.check_added(hub, added, opts.quick, &mut report, &mut wanted, progress)
                .await?;
        }

        // installed and listed, but not the model's
        if want.is_some() {
            let listed = m.files.iter().filter(|_| {
                // unknown weights: nothing to call them extra against
                want.as_ref().is_some_and(|w| w.files.is_some())
            });
            for f in listed.chain(&m.vision) {
                if !wanted.iter().any(|w| w.file.path == f.path) {
                    report.find(
                        Problem::Extra,
                        &f.path,
                        "in the manifest, but not a file of this model at its commit",
                    );
                }
            }
        }
        // in the model's folder, but in no manifest entry
        let dir = self.model_dir(&ns, &tag);
        let names: HashSet<String> = m
            .files
            .iter()
            .chain(m.voice_files())
            .map(|f| m.link_name(&f.path).to_string())
            .chain(m.codec_files().map(|f| f.path.clone()))
            .chain(m.vision.iter().map(|v| vision_name(&m, v)))
            // a file the model should have isn't extra, listed or not
            .chain(wanted.iter().map(|w| link_name(&m, w)))
            .collect();
        for name in folder_names(&dir, &m)? {
            if !names.contains(&name) {
                report.find(Problem::Extra, &name, "in the model's folder");
            }
        }
        // the links of files whose blob is fine
        let mut links = Vec::new();
        for w in wanted.iter().filter(|w| !w.bad) {
            let name = link_name(&m, w);
            let link = dir.join(&name);
            let problem = match std::fs::read_link(&link) {
                Ok(to) if to == self.link_target(&dir, &name, &w.file.sha256) => continue,
                Ok(_) => Problem::Damaged,
                Err(_) if link.symlink_metadata().is_ok() => Problem::Damaged,
                Err(_) => Problem::Missing,
            };
            links.push(report.find(problem, &name, "its link in the model's folder"));
        }

        if !opts.repair {
            return Ok(report);
        }

        // files with the same content share a blob: downloaded once
        let mut fetched = Vec::new();
        for w in &mut wanted {
            let Some(i) = w.finding else { continue };
            if report.findings[i].unavailable.is_some() {
                continue;
            }
            if !w.stored && !fetched.contains(&w.file.sha256) {
                let Some(from) = &w.from else {
                    continue;
                };
                let got = match &from.git {
                    Some(f) => {
                        match bundle::download_small(hub, &from.repo, &from.revision, f).await {
                            // the SHA-256 of what the commit has is the one to keep
                            Ok(data) => {
                                self.store_bytes(&data).await.map(|sha| w.file.sha256 = sha)
                            }
                            Err(e) => Err(e),
                        }
                    }
                    None => self.restore(hub, from, &w.file, progress).await,
                };
                if let Err(e) = got {
                    report.findings[i].error = Some(e.to_string());
                    continue;
                }
                fetched.push(w.file.sha256.clone());
                w.downloaded = true;
            }
            w.bad = false;
            report.findings[i].repaired = true;
        }

        // The weights change in the manifest only as a whole set: half a new
        // one would be no model at all.
        let before = m.clone();
        let weights = || wanted.iter().filter(|w| w.kind == Kind::Weights);
        if weights().all(|w| !w.bad) {
            m.files = weights().map(|w| w.file.clone()).collect();
        }
        if let Some(v) = wanted.iter().find(|w| w.kind == Kind::Vision && !w.bad) {
            m.vision = Some(v.file.clone());
        }
        for w in wanted.iter().filter(|w| w.kind == Kind::Voice && !w.bad) {
            if let Some(v) = m
                .voices
                .iter_mut()
                .flat_map(|v| &mut v.files)
                .find(|v| v.file.path == w.file.path)
            {
                v.file = w.file.clone();
            }
        }
        for w in wanted.iter().filter(|w| w.kind == Kind::Codec && !w.bad) {
            if let Some(f) = m
                .codec
                .iter_mut()
                .flat_map(|c| &mut c.files)
                .find(|f| f.path == w.file.path)
            {
                *f = w.file.clone();
            }
        }
        // A file the manifest didn't take isn't repaired. If it was
        // downloaded just now and nothing else uses it, it is removed here,
        // rather than left for a later collection to delete unannounced.
        for w in &wanted {
            let taken = m.takes(w.kind, &w.file);
            let Some(i) = w.finding.filter(|_| !taken && !w.bad) else {
                continue;
            };
            report.findings[i].repaired = false;
            report.findings[i].error = Some(if w.downloaded && self.discard(&w.file)? {
                report.findings[i].download = w.file.size;
                "downloaded, then removed: the model takes its weight files only all together, and another one failed".into()
            } else {
                "the model takes its weight files only all together, and another one failed".into()
            });
        }

        // links first, then the manifest, each replaced in one rename
        std::fs::create_dir_all(&dir)?;
        for w in wanted.iter().filter(|w| !w.bad) {
            if !m.takes(w.kind, &w.file) {
                continue;
            }
            let name = link_name(&m, w);
            let target = self.link_target(&dir, &name, &w.file.sha256);
            let link = dir.join(&name);
            if std::fs::read_link(&link).is_ok_and(|to| to == target) {
                continue;
            }
            let parent = link.parent().unwrap_or(&dir);
            std::fs::create_dir_all(parent)?;
            let file = link.file_name().unwrap_or_default().to_string_lossy();
            let tmp = parent.join(format!(".{file}.new-{}", std::process::id()));
            let _ = std::fs::remove_file(&tmp);
            std::os::unix::fs::symlink(&target, &tmp)?;
            std::fs::rename(&tmp, &link)?;
        }
        for i in links {
            report.findings[i].repaired = true;
        }
        if m != before {
            let mp = self.manifest_path(&ns, &tag);
            let tmp = mp.with_extension("json.tmp");
            std::fs::write(
                &tmp,
                serde_json::to_vec_pretty(&m).map_err(|e| Error::Manifest(e.to_string()))?,
            )?;
            std::fs::rename(&tmp, mp)?;
        }
        Ok(report)
    }

    /// What is wrong with an installed blob, if anything.
    async fn check_blob(
        &self,
        f: &FileEntry,
        quick: bool,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<Option<(Problem, String)>, Error> {
        if !is_sha256(&f.sha256) {
            return Ok(Some((
                Problem::Damaged,
                format!("{:?} isn't a SHA-256", f.sha256),
            )));
        }
        let path = self.blob_path(&f.sha256);
        let len = match std::fs::metadata(&path) {
            Ok(md) => md.len(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Some((Problem::Missing, "not in the store".into())));
            }
            Err(e) => return Err(e.into()),
        };
        if len != f.size {
            return Ok(Some((
                Problem::Damaged,
                format!("{len} bytes, expected {}", f.size),
            )));
        }
        if quick {
            return Ok(None);
        }
        // a read error is the damage looked for, not a reason to stop
        Ok(match hash_file(&path, &f.path, progress).await {
            Ok((sha, _)) if sha == f.sha256 => None,
            Ok((sha, _)) => Some((Problem::Damaged, format!("its SHA-256 is {sha}"))),
            Err(e) => Some((Problem::Damaged, format!("can't be read: {e}"))),
        })
    }

    /// Remove the blob of `f` unless a manifest uses it.
    fn discard(&self, f: &FileEntry) -> Result<bool, Error> {
        // strict: a blob an unreadable manifest uses must not look unused
        let used = self
            .scan(true)?
            .iter()
            .any(|m| m.manifest.blobs().any(|b| b.sha256 == f.sha256));
        if !used {
            std::fs::remove_file(self.blob_path(&f.sha256))?;
        }
        Ok(!used)
    }

    /// Download the blob of `f`, which was found missing or damaged. A
    /// damaged one is set aside, and put back if the download fails.
    async fn restore(
        &self,
        hub: &hf::Hub,
        from: &Origin,
        f: &FileEntry,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<(), Error> {
        let dest = self.blob_path(&f.sha256);
        // named so that a later collection removes it if we don't
        let aside = dest.with_file_name(format!("add-damaged-{}.partial", f.sha256));
        let damaged = dest.try_exists()?;
        if damaged {
            std::fs::rename(&dest, &aside)?;
        }
        // one as long as the file can't be resumed
        let partial = dest.with_extension("partial");
        if std::fs::metadata(&partial).is_ok_and(|md| md.len() >= f.size) {
            std::fs::remove_file(&partial)?;
        }
        let url = hub.file_url(&from.repo, &from.revision, &from.path);
        let got = self
            .fetch(&|u| hub.get(u), &url, &f.path, &f.sha256, f.size, progress)
            .await;
        if damaged {
            match &got {
                Ok(()) => std::fs::remove_file(&aside)?,
                Err(_) => std::fs::rename(&aside, &dest)?,
            }
        }
        got
    }

    /// Where the link `name` in the model's folder `dir` points.
    pub(crate) fn link_target(&self, dir: &Path, name: &str, sha256: &str) -> PathBuf {
        let depth = dir
            .strip_prefix(&self.root)
            .map(|d| d.components().count())
            .unwrap_or(0)
            + name.matches('/').count();
        let up: PathBuf = std::iter::repeat_n("..", depth).collect();
        up.join("blobs/sha256").join(sha256)
    }
}

fn link_name(m: &Manifest, w: &Wanted) -> String {
    match w.kind {
        Kind::Vision => vision_name(m, &w.file),
        Kind::Codec => w.file.path.clone(),
        _ => m.link_name(&w.file.path).to_string(),
    }
}

/// The files a model has from another repo, or folder.
struct Added<'a> {
    kind: Kind,
    repo: &'a str,
    revision: &'a str,
    /// Each file, and its path where it came from.
    files: Vec<(&'a FileEntry, &'a str)>,
}

fn added(m: &Manifest) -> impl Iterator<Item = Added<'_>> {
    let voices = m.voices.as_ref().map(|v| Added {
        kind: Kind::Voice,
        repo: &v.repo,
        revision: &v.revision,
        files: v
            .files
            .iter()
            .map(|f| (&f.file, f.source.as_str()))
            .collect(),
    });
    let codec = m.codec.as_ref().map(|c| Added {
        kind: Kind::Codec,
        repo: &c.repo,
        revision: &c.revision,
        files: c
            .files
            .iter()
            .map(|f| (f, f.path.rsplit('/').next().unwrap_or(&f.path)))
            .collect(),
    });
    voices.into_iter().chain(codec)
}

/// What is in a model's folder, looking into a bundle's `voices` folder and
/// a model's `codec` folder.
fn folder_names(dir: &Path, m: &Manifest) -> Result<Vec<String>, Error> {
    let read = |d: &Path| -> Result<Vec<(String, bool)>, Error> {
        let entries = match std::fs::read_dir(d) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        entries
            .map(|e| {
                let e = e?;
                let is_dir = e.file_type()?.is_dir();
                Ok((e.file_name().to_string_lossy().into_owned(), is_dir))
            })
            .collect()
    };
    let mut names = Vec::new();
    for (name, is_dir) in read(dir)? {
        let looked_into = (name == bundle::VOICES_DIR && m.format == Format::Safetensors)
            || (name == crate::codec::DIR && m.codec.is_some());
        if is_dir && looked_into {
            let inside = read(&dir.join(&name))?;
            names.extend(inside.into_iter().map(|(n, _)| format!("{name}/{n}")));
        } else {
            names.push(name);
        }
    }
    Ok(names)
}
