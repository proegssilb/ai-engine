//! `Store::verify` against a local mock of the Hugging Face Hub.

#![forbid(unsafe_code)]

use aie_store::hf::Hub;
use aie_store::{Model, ModelRef, Problem, Report, Store, VerifyOptions};
use axum::Router;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

const SHA: &str = "0123456789abcdef0123456789abcdef01234567";
const PART1: &str = "M-Q4_K_M-00001-of-00002.gguf";
const PART2: &str = "M-Q4_K_M-00002-of-00002.gguf";
const VISION: &str = "mmproj-F16.gguf";

#[derive(Default)]
struct Repo {
    files: Mutex<BTreeMap<String, Vec<u8>>>,
    /// published hashes that differ from the content's
    hashes: Mutex<BTreeMap<String, String>>,
    /// the commit is no longer there
    gone: Mutex<bool>,
    downloads: Mutex<Vec<String>>,
}

impl Repo {
    fn put(&self, path: &str, data: Vec<u8>) {
        self.files.lock().unwrap().insert(path.into(), data);
    }

    fn take(&self) -> Vec<String> {
        std::mem::take(&mut self.downloads.lock().unwrap())
    }
}

fn sha256(b: &[u8]) -> String {
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

async fn revision() -> impl IntoResponse {
    axum::Json(serde_json::json!({ "sha": SHA }))
}

async fn tree(
    State(r): State<Arc<Repo>>,
    Path((_o, _r, rev)): Path<(String, String, String)>,
) -> Response {
    if rev != SHA || *r.gone.lock().unwrap() {
        return StatusCode::NOT_FOUND.into_response();
    }
    let hashes = r.hashes.lock().unwrap().clone();
    let entries: Vec<_> = r
        .files
        .lock()
        .unwrap()
        .iter()
        .map(|(p, d)| {
            let oid = hashes.get(p).cloned().unwrap_or_else(|| sha256(d));
            serde_json::json!({ "type": "file", "path": p, "size": d.len(), "lfs": { "oid": oid } })
        })
        .collect();
    axum::Json(entries).into_response()
}

async fn resolve(
    State(r): State<Arc<Repo>>,
    Path((_o, _r, rev, path)): Path<(String, String, String, String)>,
) -> Response {
    assert_eq!(rev, SHA, "only the recorded commit is downloaded from");
    r.downloads.lock().unwrap().push(path.clone());
    match r.files.lock().unwrap().get(&path) {
        Some(d) => d.clone().into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

fn target() -> ModelRef {
    ModelRef::parse("hf.co/o/r:Q4_K_M").unwrap()
}

/// A fake Hub with `files`, and a store that has pulled from it.
async fn pulled(name: &str, files: &[(&str, Vec<u8>)]) -> (Hub, Arc<Repo>, Store, Model) {
    let repo = Arc::new(Repo::default());
    for (p, d) in files {
        repo.put(p, d.clone());
    }
    let app = Router::new()
        .route("/api/models/{o}/{r}/revision/{rev}", get(revision))
        .route("/api/models/{o}/{r}/tree/{rev}", get(tree))
        .route("/{o}/{r}/resolve/{rev}/{*path}", get(resolve))
        .with_state(repo.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    let hub = Hub::new(base, None).unwrap();
    let dir = std::env::temp_dir().join(format!("aie-verify-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = Store::open(dir).unwrap();
    let ModelRef::Hf(r) = target() else { panic!() };
    let model = store.pull(&hub, &r, &mut |_| {}).await.unwrap();
    repo.take();
    (hub, repo, store, model)
}

async fn verify(store: &Store, hub: &Hub, repair: bool, quick: bool) -> Report {
    store
        .verify(hub, &target(), VerifyOptions { repair, quick }, &mut |_| {})
        .await
        .unwrap()
}

fn found(r: &Report) -> Vec<(Problem, &str, bool)> {
    r.findings
        .iter()
        .map(|f| (f.problem, f.file.as_str(), f.repaired))
        .collect()
}

/// Every path under the store with its content or link target.
fn snapshot(store: &Store) -> BTreeMap<std::path::PathBuf, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![store.root().to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(d).unwrap() {
            let p = e.unwrap().path();
            let md = p.symlink_metadata().unwrap();
            if md.is_dir() {
                stack.push(p);
            } else if md.is_symlink() {
                let to = std::fs::read_link(&p).unwrap();
                out.insert(p, to.into_os_string().into_encoded_bytes());
            } else {
                out.insert(p.clone(), std::fs::read(&p).unwrap());
            }
        }
    }
    out
}

#[tokio::test]
async fn a_missing_vision_file_is_found_and_repaired() {
    let files = [("M-Q4_K_M.gguf", vec![1u8; 100])];
    let (hub, repo, store, model) = pulled("vision", &files).await;
    assert_eq!(model.manifest.vision, None);
    assert!(verify(&store, &hub, false, false).await.ok());

    // the commit has one the model never got
    repo.put(VISION, vec![2u8; 50]);
    let before = snapshot(&store);
    let r = verify(&store, &hub, false, false).await;
    assert_eq!(found(&r), [(Problem::Missing, VISION, false)]);
    assert!(!r.ok());
    assert_eq!(snapshot(&store), before, "report only changes nothing");
    assert!(repo.take().is_empty());

    let r = verify(&store, &hub, true, false).await;
    assert_eq!(found(&r), [(Problem::Missing, VISION, true)]);
    assert!(r.ok());
    assert_eq!(repo.take(), [VISION]);
    let now = store.get(&target()).unwrap().unwrap();
    assert_eq!(now.manifest.vision.as_ref().unwrap().path, VISION);
    assert_eq!(std::fs::read(now.vision.unwrap()).unwrap(), vec![2u8; 50]);
    assert_eq!(found(&verify(&store, &hub, false, false).await), []);
}

#[tokio::test]
async fn damaged_and_missing_blobs_are_found_and_repaired() {
    let files = [(PART1, vec![1u8; 100]), (PART2, vec![2u8; 60])];
    let (hub, repo, store, model) = pulled("damaged", &files).await;
    let blob = |i: usize| store.blob_path(&model.manifest.files[i].sha256);
    // same size, other content; and gone
    std::fs::write(blob(0), vec![9u8; 100]).unwrap();
    std::fs::remove_file(blob(1)).unwrap();

    let before = snapshot(&store);
    let r = verify(&store, &hub, false, false).await;
    assert_eq!(
        found(&r),
        [
            (Problem::Damaged, PART1, false),
            (Problem::Missing, PART2, false)
        ]
    );
    // sizes alone don't show changed content
    let quick = verify(&store, &hub, false, true).await;
    assert_eq!(found(&quick), [(Problem::Missing, PART2, false)]);
    assert_eq!(snapshot(&store), before, "report only changes nothing");
    assert!(repo.take().is_empty());

    assert_eq!(
        r.findings
            .iter()
            .map(|f| (f.size, f.download, f.unavailable.as_deref()))
            .collect::<Vec<_>>(),
        [(100, 100, None), (60, 60, None)]
    );

    // each file is read once: the damaged one checked, then downloaded
    let mut started = Vec::new();
    let opts = VerifyOptions {
        repair: true,
        quick: false,
    };
    let r = store
        .verify(&hub, &target(), opts, &mut |p| {
            if p.done == 0 {
                started.push((p.file, p.downloading));
            }
        })
        .await
        .unwrap();
    assert!(r.ok(), "{r:?}");
    assert_eq!(
        started,
        [
            (PART1.into(), false),
            (PART1.into(), true),
            (PART2.into(), true)
        ]
    );
    assert_eq!(repo.take(), [PART1, PART2]);
    assert_eq!(std::fs::read(blob(0)).unwrap(), vec![1u8; 100]);
    assert_eq!(found(&verify(&store, &hub, false, false).await), []);
}

#[tokio::test]
async fn a_failed_repair_keeps_what_was_there() {
    let files = [("M-Q4_K_M.gguf", vec![1u8; 100])];
    let (hub, repo, store, model) = pulled("failed", &files).await;
    let blob = store.blob_path(&model.manifest.files[0].sha256);
    std::fs::write(&blob, vec![9u8; 100]).unwrap();
    // the Hub serves something else than it lists
    repo.hashes.lock().unwrap().insert(
        "M-Q4_K_M.gguf".into(),
        model.manifest.files[0].sha256.clone(),
    );
    repo.put("M-Q4_K_M.gguf", vec![8u8; 100]);

    let r = verify(&store, &hub, true, false).await;
    assert!(!r.ok());
    assert!(r.findings[0].error.is_some(), "{r:?}");
    assert_eq!(std::fs::read(&blob).unwrap(), vec![9u8; 100]);
    assert_eq!(store.manifest(&target()).unwrap().unwrap(), model.manifest);
}

#[tokio::test]
async fn a_part_the_manifest_cant_take_is_removed_and_said_so() {
    let files = [(PART1, vec![1u8; 100]), (PART2, vec![2u8; 60])];
    let (hub, repo, store, model) = pulled("unadopted", &files).await;
    // a manifest with neither part's blob, nor the second part
    let mut m = model.manifest.clone();
    let second = m.files.pop().unwrap();
    m.files[0].sha256 = "0".repeat(64);
    let path = store.root().join("manifests/hf.co/o/r/Q4_K_M.json");
    std::fs::write(&path, serde_json::to_vec(&m).unwrap()).unwrap();
    std::fs::remove_file(store.blob_path(&second.sha256)).unwrap();
    std::fs::remove_file(store.blob_path(&model.manifest.files[0].sha256)).unwrap();
    // the second part fails
    repo.hashes
        .lock()
        .unwrap()
        .insert(PART2.into(), second.sha256.clone());
    repo.put(PART2, vec![8u8; 60]);

    let r = verify(&store, &hub, true, false).await;
    assert_eq!(
        found(&r),
        [
            (Problem::Damaged, PART1, false),
            (Problem::Missing, PART2, false)
        ]
    );
    let why = r.findings[0].error.as_deref().unwrap();
    assert!(why.starts_with("downloaded, then removed"), "{why}");
    assert!(!store.blob_path(&model.manifest.files[0].sha256).exists());
    assert_eq!(store.manifest(&target()).unwrap().unwrap(), m);
}

#[tokio::test]
async fn a_gone_commit_is_reported_and_nothing_downloaded() {
    let files = [("M-Q4_K_M.gguf", vec![1u8; 100])];
    let (hub, repo, store, model) = pulled("gone", &files).await;
    std::fs::remove_file(store.blob_path(&model.manifest.files[0].sha256)).unwrap();
    *repo.gone.lock().unwrap() = true;

    let before = snapshot(&store);
    let r = verify(&store, &hub, true, false).await;
    assert!(!r.complete && !r.ok());
    assert!(r.notes[0].contains("no longer on the Hub"), "{r:?}");
    let why = r.findings[0].unavailable.as_deref().unwrap();
    assert!(why.contains("no longer on the Hub"), "{r:?}");
    assert_eq!((r.findings[0].size, r.findings[0].download), (100, 0));
    assert_eq!(found(&r), [(Problem::Missing, "M-Q4_K_M.gguf", false)]);
    assert!(repo.take().is_empty());
    assert_eq!(snapshot(&store), before);
}

#[tokio::test]
async fn extra_files_and_lost_links() {
    let files = [("M-Q4_K_M.gguf", vec![1u8; 100])];
    let (hub, _repo, store, model) = pulled("extra", &files).await;
    let dir = model.path.parent().unwrap();
    std::fs::write(dir.join("notes.txt"), "mine").unwrap();
    std::fs::remove_file(&model.path).unwrap();

    let r = verify(&store, &hub, true, false).await;
    assert_eq!(
        found(&r),
        [
            (Problem::Extra, "notes.txt", false),
            (Problem::Missing, "M-Q4_K_M.gguf", true)
        ]
    );
    assert!(r.ok());
    assert!(dir.join("notes.txt").exists(), "extra files are kept");
    assert_eq!(std::fs::read(&model.path).unwrap(), vec![1u8; 100]);
}

#[tokio::test]
async fn a_hub_hash_that_is_not_sha256_never_names_a_file() {
    let files = [("M-Q4_K_M.gguf", vec![1u8; 100])];
    let (hub, repo, store, _) = pulled("hash", &files).await;
    repo.put(VISION, vec![2u8; 50]);
    repo.hashes
        .lock()
        .unwrap()
        .insert(VISION.into(), "../../evil".into());
    let r = verify(&store, &hub, true, false).await;
    assert!(r.notes[0].contains("isn't a SHA-256"), "{r:?}");
    assert_eq!(found(&r), []);
    assert!(repo.take().is_empty());
}
