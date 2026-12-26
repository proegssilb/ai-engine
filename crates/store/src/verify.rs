//! Checking an installed model against what it should be, and repairing it.
//!
//! A Hugging Face model is compared with the files its repo has at the commit
//! it was pulled at (the manifest's `revision`): the weight parts of its tag,
//! and the vision file a pull of that commit takes. Every installed blob is
//! checked for presence, size and SHA-256. Other models have nothing to be
//! compared with here, so only their blobs are checked.
//!
//! Callers serialise this with pulls, adds and removals.

use crate::{
    Error, FileEntry, Manifest, ModelRef, Progress, Source, Store, hash_file, hf, ref_key,
    vision_name,
};
use serde::Serialize;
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
            error: None,
        });
        self.findings.len() - 1
    }
}

/// A file the model should have.
struct Wanted {
    file: FileEntry,
    vision: bool,
    /// The finding about its blob, if it isn't good.
    bad: Option<usize>,
}

/// The files a repo has for a model at its recorded commit.
struct Expected {
    files: Option<Vec<FileEntry>>,
    vision: Option<FileEntry>,
    /// Every file of the commit, to tell a choice made differently from a
    /// file that isn't there.
    all: Vec<hf::RepoFile>,
}

fn base(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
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
fn is_sha256(s: &str) -> bool {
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
    }
}

impl Store {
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
        let mut want = None;
        if let Some((repo, tag, revision)) = &source {
            match hub.files(repo, revision).await {
                Ok(files) => want = Some(expected(files, tag, &mut report.notes)),
                Err(e) => {
                    report.complete = false;
                    report.notes.push(match e {
                        Error::NotFound(_) => format!(
                            "commit {revision} is no longer on the Hub: only the installed files are checked, and nothing is downloaded (another commit is never used)"
                        ),
                        e => format!("couldn't list the repo at {revision}: {e}"),
                    });
                }
            }
        }
        // only what the commit listed can be downloaded
        let download = want.is_some();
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
                    r.path == f.path && r.size == f.size && r.sha256.as_ref() == Some(&f.sha256)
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

        for (file, vision) in listed {
            let had = if vision {
                m.vision.as_ref()
            } else {
                m.files.iter().find(|f| f.path == file.path)
            };
            let had = had.filter(|h| h.path == file.path);
            let problem = self.check_blob(&file, opts.quick, progress).await?;
            let bad = match had {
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
            wanted.push(Wanted { file, vision, bad });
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
        let names: Vec<String> = m
            .files
            .iter()
            .map(|f| base(&f.path).to_string())
            .chain(m.vision.iter().map(|v| vision_name(&m, v)))
            .collect();
        match std::fs::read_dir(&dir) {
            Ok(entries) => {
                for e in entries {
                    let name = e?.file_name().to_string_lossy().into_owned();
                    if !names.contains(&name) {
                        report.find(Problem::Extra, &name, "in the model's folder");
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        // the links of files whose blob is fine
        let mut links = Vec::new();
        for w in wanted.iter().filter(|w| w.bad.is_none()) {
            let name = link_name(&m, w);
            let link = dir.join(&name);
            let problem = match std::fs::read_link(&link) {
                Ok(to) if to == self.link_target(&dir, &w.file.sha256) => continue,
                Ok(_) => Problem::Damaged,
                Err(_) if link.symlink_metadata().is_ok() => Problem::Damaged,
                Err(_) => Problem::Missing,
            };
            links.push(report.find(problem, &name, "its link in the model's folder"));
        }

        if !opts.repair {
            return Ok(report);
        }

        if let Some((repo, _, revision)) = source.as_ref().filter(|_| download) {
            for w in &mut wanted {
                let Some(i) = w.bad else { continue };
                match self
                    .restore(hub, repo, revision, &w.file, opts.quick, progress)
                    .await
                {
                    Ok(()) => {
                        w.bad = None;
                        report.findings[i].repaired = true;
                    }
                    Err(e) => report.findings[i].error = Some(e.to_string()),
                }
            }
        }

        // The weights change in the manifest only as a whole set: half a new
        // one would be no model at all.
        let before = m.clone();
        if wanted.iter().filter(|w| !w.vision).all(|w| w.bad.is_none()) {
            m.files = wanted
                .iter()
                .filter(|w| !w.vision)
                .map(|w| w.file.clone())
                .collect();
        }
        if let Some(v) = wanted.iter().find(|w| w.vision && w.bad.is_none()) {
            m.vision = Some(v.file.clone());
        }
        // a downloaded file the manifest didn't take isn't repaired
        for w in &wanted {
            let taken = if w.vision {
                m.vision.as_ref() == Some(&w.file)
            } else {
                m.files.contains(&w.file)
            };
            if !taken
                && let Some(f) = report.findings.iter_mut().find(|f| f.file == w.file.path)
                && f.repaired
            {
                f.repaired = false;
                f.error = Some("downloaded, but the other weight files weren't".into());
            }
        }

        // links first, then the manifest, each replaced in one rename
        std::fs::create_dir_all(&dir)?;
        for w in wanted.iter().filter(|w| w.bad.is_none()) {
            let used = if w.vision {
                m.vision.as_ref() == Some(&w.file)
            } else {
                m.files.contains(&w.file)
            };
            if !used {
                continue;
            }
            let name = link_name(&m, w);
            let target = self.link_target(&dir, &w.file.sha256);
            let link = dir.join(&name);
            if std::fs::read_link(&link).is_ok_and(|to| to == target) {
                continue;
            }
            let tmp = dir.join(format!(".{name}.new-{}", std::process::id()));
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

    /// Put a good blob for `f` in the store, downloading it if need be. A
    /// damaged one is set aside, and put back if the download fails.
    async fn restore(
        &self,
        hub: &hf::Hub,
        repo: &str,
        revision: &str,
        f: &FileEntry,
        quick: bool,
        progress: &mut (dyn FnMut(Progress) + Send),
    ) -> Result<(), Error> {
        let dest = self.blob_path(&f.sha256);
        if self.check_blob(f, quick, progress).await?.is_none() {
            return Ok(());
        }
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
        let url = hub.file_url(repo, revision, &f.path);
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

    /// Where a link in the model's folder `dir` points, as a pull makes it.
    fn link_target(&self, dir: &Path, sha256: &str) -> PathBuf {
        let depth = dir
            .strip_prefix(&self.root)
            .map(|d| d.components().count())
            .unwrap_or(0);
        let up: PathBuf = std::iter::repeat_n("..", depth).collect();
        up.join("blobs/sha256").join(sha256)
    }
}

fn link_name(m: &Manifest, w: &Wanted) -> String {
    if w.vision {
        vision_name(m, &w.file)
    } else {
        base(&w.file.path).to_string()
    }
}
