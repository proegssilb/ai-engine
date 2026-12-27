//! Safetensors bundles, pulled from a local mock of the Hugging Face Hub or
//! added from a folder.

#![forbid(unsafe_code)]

use aie_store::hf::Hub;
use aie_store::{
    AddMode, Error, Format, HfRef, LocalRef, ModelRef, Problem, Report, Store, VerifyOptions,
};
use axum::Router;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use sha1::Sha1;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

const SHA: &str = "0123456789abcdef0123456789abcdef01234567";
const INDEX: &str = "model.safetensors.index.json";

#[derive(Default)]
struct Repo {
    files: Mutex<BTreeMap<String, Vec<u8>>>,
    /// git blob ids that differ from the content's
    oids: Mutex<BTreeMap<String, String>>,
    downloads: Mutex<Vec<String>>,
}

impl Repo {
    fn put(&self, path: &str, data: impl Into<Vec<u8>>) {
        self.files.lock().unwrap().insert(path.into(), data.into());
    }

    fn take(&self) -> Vec<String> {
        let mut d = std::mem::take(&mut *self.downloads.lock().unwrap());
        d.sort();
        d
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha256(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

fn git_id(b: &[u8]) -> String {
    let mut h = Sha1::new();
    h.update(format!("blob {}\0", b.len()));
    h.update(b);
    hex(&h.finalize())
}

async fn revision() -> impl IntoResponse {
    axum::Json(serde_json::json!({ "sha": SHA }))
}

/// Weights are LFS files, everything else plain git blobs, as on the Hub.
async fn tree(State(r): State<Arc<Repo>>) -> impl IntoResponse {
    let oids = r.oids.lock().unwrap().clone();
    let entries: Vec<_> = r
        .files
        .lock()
        .unwrap()
        .iter()
        .map(|(p, d)| {
            let oid = oids.get(p).cloned().unwrap_or_else(|| git_id(d));
            let lfs = (p.ends_with(".safetensors") || p.ends_with(".gguf"))
                .then(|| serde_json::json!({ "oid": sha256(d) }));
            serde_json::json!({ "type": "file", "path": p, "size": d.len(), "oid": oid, "lfs": lfs })
        })
        .collect();
    axum::Json(entries)
}

async fn resolve(
    State(r): State<Arc<Repo>>,
    Path((_o, _r, rev, path)): Path<(String, String, String, String)>,
) -> Response {
    assert_eq!(rev, SHA);
    r.downloads.lock().unwrap().push(path.clone());
    match r.files.lock().unwrap().get(&path) {
        Some(d) => d.clone().into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn serve(files: &[(&str, &[u8])]) -> (Hub, Arc<Repo>) {
    let repo = Arc::new(Repo::default());
    for (p, d) in files {
        repo.put(p, *d);
    }
    let app = Router::new()
        .route("/api/models/{o}/{r}/revision/{rev}", get(revision))
        .route("/api/models/{o}/{r}/tree/{rev}", get(tree))
        .route("/{o}/{r}/resolve/{rev}/{*path}", get(resolve))
        .with_state(repo.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    (Hub::new(base, None).unwrap(), repo)
}

struct Dir(std::path::PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dir(name: &str) -> Dir {
    let d = std::env::temp_dir().join(format!("aie-bundle-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    Dir(d)
}

fn hf(s: &str) -> HfRef {
    match ModelRef::parse(s).unwrap() {
        ModelRef::Hf(r) => r,
        _ => panic!(),
    }
}

fn target(s: &str) -> ModelRef {
    ModelRef::Hf(hf(s))
}

const CONFIG: &[u8] = br#"{"model_type":"whisper"}"#;
const WEIGHTS: &[u8] = &[7; 5000];
const TOKENIZER: &[u8] = br#"{"version":"1.0"}"#;

type Files<'a> = &'a [(&'a str, &'a [u8])];

const WHISPER: Files = &[
    ("config.json", CONFIG),
    ("tokenizer.json", TOKENIZER),
    ("merges.txt", b"a b"),
    ("model.safetensors", WEIGHTS),
    ("model.fp32-00001-of-00002.safetensors", b"no"),
    ("model.fp16.safetensors", b"no"),
    ("pytorch_model.bin", b"no"),
    ("flax_model.msgpack", b"no"),
    ("onnx/model.onnx", b"no"),
    ("README.md", b"no"),
];

async fn verify(store: &Store, hub: &Hub, name: &str, repair: bool) -> Report {
    let opts = VerifyOptions {
        repair,
        quick: false,
    };
    store
        .verify(hub, &target(name), opts, &mut |_| {})
        .await
        .unwrap()
}

#[tokio::test]
async fn pulls_a_bundle_as_latest() {
    let d = dir("pull");
    let (hub, repo) = serve(WHISPER).await;
    let store = Store::open(&d.0).unwrap();
    let m = store
        .pull(&hub, &hf("hf.co/o/r"), &mut |_| {})
        .await
        .unwrap();
    assert_eq!(m.manifest.name, "hf.co/o/r:latest");
    assert_eq!(m.format(), Format::Safetensors);
    assert_eq!(m.architecture(), Some("whisper"));
    assert_eq!(m.manifest.schema, 2);
    assert_eq!(m.bundle_dir(), Some(m.path.as_path()));
    let mut held: Vec<String> = std::fs::read_dir(&m.path)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    held.sort();
    assert_eq!(
        held,
        [
            "config.json",
            "merges.txt",
            "model.safetensors",
            "tokenizer.json"
        ]
    );
    assert_eq!(std::fs::read(m.path.join("config.json")).unwrap(), CONFIG);
    assert_eq!(m.manifest.files[0].path, "model.safetensors");
    let tokenizer = m.manifest.files.iter().find(|f| f.path == "tokenizer.json");
    assert_eq!(tokenizer.unwrap().sha256, sha256(TOKENIZER));
    assert_eq!(
        repo.take(),
        [
            "config.json",
            "merges.txt",
            "model.safetensors",
            "tokenizer.json"
        ]
    );

    // again, under its tag: nothing to download
    store
        .pull(&hub, &hf("hf.co/o/r:LATEST"), &mut |_| {})
        .await
        .unwrap();
    assert!(repo.take().is_empty());
    assert_eq!(store.get(&target("hf.co/o/r:latest")).unwrap(), Some(m));
    assert_eq!(store.list().unwrap().len(), 1);
    assert_eq!(store.gc().unwrap(), 0);
    match store.pull(&hub, &hf("hf.co/o/r:Q4_K_M"), &mut |_| {}).await {
        Err(Error::NoSuchTag { offered, .. }) => assert_eq!(offered, ["latest"]),
        other => panic!("{other:?}"),
    }

    // an older version looks for `files` and refuses the manifest
    let json = std::fs::read_to_string(d.0.join("manifests/hf.co/o/r/LATEST.json")).unwrap();
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(v.get("files").is_none(), "{json}");
    assert_eq!(
        (&v["schema"], &v["format"]),
        (&2.into(), &"safetensors".into())
    );

    assert!(store.remove(&target("hf.co/o/r:latest")).unwrap() > 5000);
    assert_eq!(
        std::fs::read_dir(d.0.join("blobs/sha256")).unwrap().count(),
        0
    );
}

/// As nvidia/parakeet-tdt-0.6b-v3 is laid out: the bundle beside a GGUF and
/// a NeMo archive.
#[tokio::test]
async fn an_untagged_pull_takes_the_bundle_beside_a_gguf() {
    let d = dir("beside-gguf");
    let (hub, repo) = serve(&[
        ("config.json", br#"{"model_type":"parakeet_tdt"}"#),
        ("tokenizer.json", TOKENIZER),
        ("processor_config.json", br#"{"decoder_type":"tdt"}"#),
        ("model.safetensors", WEIGHTS),
        ("parakeet-tdt-0.6b-v3-q8_0.gguf", b"no"),
        ("parakeet-tdt-0.6b-v3.nemo", b"no"),
    ])
    .await;
    let store = Store::open(&d.0).unwrap();
    let m = store
        .pull(&hub, &hf("hf.co/o/r"), &mut |_| {})
        .await
        .unwrap();
    assert_eq!(m.manifest.name, "hf.co/o/r:latest");
    assert_eq!(m.format(), Format::Safetensors);
    assert_eq!(m.architecture(), Some("parakeet_tdt"));
    let bundle = [
        "config.json",
        "model.safetensors",
        "processor_config.json",
        "tokenizer.json",
    ];
    assert_eq!(repo.take(), bundle);
    let mut held: Vec<&str> = m.manifest.files.iter().map(|f| f.path.as_str()).collect();
    held.sort_unstable();
    assert_eq!(held, bundle);
}

#[tokio::test]
async fn pulls_the_shards_the_index_names() {
    let d = dir("shards");
    let index = br#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors","c":"model-00001-of-00002.safetensors"}}"#;
    let (hub, repo) = serve(&[
        ("config.json", CONFIG),
        ("tokenizer.json", TOKENIZER),
        (INDEX, index),
        ("model-00001-of-00002.safetensors", &[1; 100]),
        ("model-00002-of-00002.safetensors", &[2; 100]),
        ("model-fp32-00001-of-00001.safetensors", &[3; 100]),
    ])
    .await;
    let store = Store::open(&d.0).unwrap();
    let m = store
        .pull(&hub, &hf("hf.co/o/r"), &mut |_| {})
        .await
        .unwrap();
    assert_eq!(
        repo.take(),
        [
            "config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            INDEX,
            "tokenizer.json"
        ]
    );
    assert_eq!(m.manifest.files.len(), 5);
    let shard = m.path.join("model-00002-of-00002.safetensors");
    assert_eq!(std::fs::read(shard).unwrap(), [2; 100]);
    assert!(verify(&store, &hub, "hf.co/o/r:latest", false).await.ok());
}

#[tokio::test]
async fn an_unsupported_model_downloads_no_weights() {
    let d = dir("unsupported");
    let store = Store::open(&d.0).unwrap();
    for (config, names) in [
        (&br#"{"model_type":"llama"}"#[..], "\"llama\""),
        (br#"{}"#, "no model_type"),
    ] {
        let (hub, repo) = serve(&[("config.json", config), ("model.safetensors", WEIGHTS)]).await;
        let err = store
            .pull(&hub, &hf("hf.co/o/r"), &mut |_| {})
            .await
            .unwrap_err();
        assert!(err.to_string().contains(names), "{err}");
        assert_eq!(repo.take(), ["config.json"]);
    }
    assert!(store.list().unwrap().is_empty());
    assert_eq!(
        std::fs::read_dir(d.0.join("blobs/sha256")).unwrap().count(),
        0
    );
}

#[tokio::test]
async fn a_bundle_without_tokenizer_json_downloads_no_weights() {
    let d = dir("no-tokenizer");
    let store = Store::open(d.0.join("store")).unwrap();
    let files: Files = &[
        ("config.json", CONFIG),
        ("vocab.json", b"{}"),
        ("model.safetensors", WEIGHTS),
    ];
    let (hub, repo) = serve(files).await;
    let err = store
        .pull(&hub, &hf("hf.co/o/r"), &mut |_| {})
        .await
        .unwrap_err();
    assert!(err.to_string().contains("no tokenizer.json"), "{err}");
    assert_eq!(repo.take(), ["config.json"]);

    let src = d.0.join("src");
    folder(&src, files);
    let r = LocalRef::new("w", None).unwrap();
    let err = store
        .add(&src, &r, AddMode::Copy, &mut |_| {})
        .await
        .unwrap_err();
    assert!(err.to_string().contains("no tokenizer.json"), "{err}");
    assert!(store.list().unwrap().is_empty());
    assert_eq!(
        std::fs::read_dir(d.0.join("store/blobs/sha256"))
            .unwrap()
            .count(),
        0
    );
}

#[tokio::test]
async fn refuses_a_shard_name_that_leaves_the_folder() {
    let d = dir("traversal");
    let store = Store::open(&d.0).unwrap();
    for name in [
        "../x.safetensors",
        "/tmp/x.safetensors",
        "sub/x.safetensors",
    ] {
        let index = format!(r#"{{"weight_map":{{"a":"{name}"}}}}"#);
        let (hub, repo) = serve(&[
            ("config.json", CONFIG),
            (INDEX, index.as_bytes()),
            (name, WEIGHTS),
        ])
        .await;
        let err = store
            .pull(&hub, &hf("hf.co/o/r"), &mut |_| {})
            .await
            .unwrap_err();
        assert!(err.to_string().contains("shard's file name"), "{err}");
        assert_eq!(repo.take(), ["config.json", INDEX]);
    }
    assert!(store.list().unwrap().is_empty());
}

#[tokio::test]
async fn refuses_a_small_file_that_is_not_its_git_blob() {
    let d = dir("oid");
    let (hub, repo) = serve(WHISPER).await;
    repo.oids
        .lock()
        .unwrap()
        .insert("tokenizer.json".into(), "0".repeat(40));
    let store = Store::open(&d.0).unwrap();
    let err = store
        .pull(&hub, &hf("hf.co/o/r"), &mut |_| {})
        .await
        .unwrap_err();
    assert!(err.to_string().contains("git blob id"), "{err}");
    assert!(store.list().unwrap().is_empty());
    assert!(!store.blob_path(&sha256(TOKENIZER)).exists());
}

#[tokio::test]
async fn verify_and_repair() {
    let d = dir("verify");
    let (hub, repo) = serve(WHISPER).await;
    let store = Store::open(&d.0).unwrap();
    let m = store
        .pull(&hub, &hf("hf.co/o/r"), &mut |_| {})
        .await
        .unwrap();
    // GGUF files appearing in the repo change nothing for the installed one
    repo.put("M-Q4_K_M.gguf", [9; 10]);
    let report = verify(&store, &hub, "hf.co/o/r:latest", false).await;
    assert!(report.ok() && report.findings.is_empty(), "{report:?}");

    std::fs::remove_file(store.blob_path(&sha256(CONFIG))).unwrap();
    std::fs::write(
        store.blob_path(&sha256(TOKENIZER)),
        vec![0; TOKENIZER.len()],
    )
    .unwrap();
    std::fs::write(store.blob_path(&sha256(WEIGHTS)), [0; 5000]).unwrap();
    std::fs::remove_file(m.path.join("merges.txt")).unwrap();
    std::fs::write(m.path.join("stray"), b"x").unwrap();
    repo.take();
    let report = verify(&store, &hub, "hf.co/o/r:latest", false).await;
    let found: BTreeMap<&str, Problem> = report
        .findings
        .iter()
        .map(|f| (f.file.as_str(), f.problem))
        .collect();
    assert_eq!(
        found,
        BTreeMap::from([
            ("config.json", Problem::Missing),
            ("merges.txt", Problem::Missing),
            ("model.safetensors", Problem::Damaged),
            ("stray", Problem::Extra),
            ("tokenizer.json", Problem::Damaged),
        ])
    );
    assert!(!report.ok());
    assert!(repo.take().is_empty(), "only a report");

    let report = verify(&store, &hub, "hf.co/o/r:latest", true).await;
    assert!(report.ok(), "{report:?}");
    assert_eq!(
        repo.take(),
        ["config.json", "model.safetensors", "tokenizer.json"]
    );
    assert_eq!(
        std::fs::read(m.path.join("tokenizer.json")).unwrap(),
        TOKENIZER
    );
    assert_eq!(std::fs::read(m.path.join("merges.txt")).unwrap(), b"a b");

    // a manifest that records another content than the commit's
    let other = br#"{"version":"2.0"}"#;
    std::fs::write(store.blob_path(&sha256(other)), other).unwrap();
    let path = d.0.join("manifests/hf.co/o/r/LATEST.json");
    let json = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, json.replace(&sha256(TOKENIZER), &sha256(other))).unwrap();
    let report = verify(&store, &hub, "hf.co/o/r:latest", true).await;
    assert!(report.ok() && !report.findings.is_empty(), "{report:?}");
    let now = store.get(&target("hf.co/o/r:latest")).unwrap().unwrap();
    assert_eq!(now.manifest.files, m.manifest.files);
}

fn folder(at: &std::path::Path, files: &[(&str, &[u8])]) {
    std::fs::create_dir_all(at).unwrap();
    for (n, c) in files {
        if !n.contains('/') {
            std::fs::write(at.join(n), c).unwrap();
        }
    }
}

#[tokio::test]
async fn adds_a_folder() {
    let d = dir("add");
    let src = d.0.join("src");
    folder(&src, WHISPER);
    let store = Store::open(d.0.join("store")).unwrap();
    let r = LocalRef::new("w", None).unwrap();
    let m = store
        .add(&src, &r, AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    assert_eq!(m.manifest.name, "local/w:latest");
    assert_eq!(m.format(), Format::Safetensors);
    assert_eq!(m.manifest.files.len(), 4);
    assert_eq!(
        std::fs::read(m.bundle_dir().unwrap().join("model.safetensors")).unwrap(),
        WEIGHTS
    );
    assert_eq!(store.get(&ModelRef::Added(r.clone())).unwrap(), Some(m));
    let (hub, _) = serve(&[]).await;
    let report = store
        .verify(&hub, &ModelRef::Added(r), Default::default(), &mut |_| {})
        .await
        .unwrap();
    assert!(report.ok() && report.findings.is_empty(), "{report:?}");
}

#[tokio::test]
async fn refuses_a_folder_that_is_not_a_bundle() {
    let d = dir("add-bad");
    let store = Store::open(d.0.join("store")).unwrap();
    let r = LocalRef::new("w", None).unwrap();
    let cases: [(Files, &str); 4] = [
        (&[("model.safetensors", WEIGHTS)], "no config.json"),
        (
            &[
                ("config.json", br#"{"model_type":"bert"}"#),
                ("model.safetensors", WEIGHTS),
            ],
            "\"bert\"",
        ),
        (&[("config.json", CONFIG)], "neither"),
        (
            &[
                ("config.json", CONFIG),
                (INDEX, br#"{"weight_map":{"a":"../x.safetensors"}}"#),
            ],
            "shard's file name",
        ),
    ];
    for (i, (files, why)) in cases.iter().enumerate() {
        let src = d.0.join(i.to_string());
        folder(&src, files);
        let err = store
            .add(&src, &r, AddMode::Copy, &mut |_| {})
            .await
            .unwrap_err();
        assert!(err.to_string().contains(why), "{err}");
    }
    assert_eq!(
        std::fs::read_dir(d.0.join("store/blobs/sha256"))
            .unwrap()
            .count(),
        0
    );
}

#[tokio::test]
async fn gguf_manifests_are_written_and_read_as_before() {
    let d = dir("gguf");
    let (hub, repo) = serve(&[
        ("M-Q4_K_M.gguf", &[1; 100]),
        ("config.json", br#"{"model_type":"llama"}"#),
        ("model.safetensors", WEIGHTS),
    ])
    .await;
    let store = Store::open(&d.0).unwrap();
    let m = store
        .pull(&hub, &hf("hf.co/o/r"), &mut |_| {})
        .await
        .unwrap();
    assert_eq!(m.manifest.name, "hf.co/o/r:Q4_K_M");
    assert_eq!((m.format(), m.bundle_dir()), (Format::Gguf, None));
    // its config.json is looked at, and names no bundle
    assert_eq!(repo.take(), ["M-Q4_K_M.gguf", "config.json"]);

    // exactly what earlier versions wrote
    let old = format!(
        r#"{{
  "schema": 1,
  "name": "hf.co/o/r:Q4_K_M",
  "source": {{
    "kind": "hf",
    "repo": "o/r",
    "tag": "Q4_K_M",
    "revision": "{SHA}"
  }},
  "files": [
    {{
      "path": "M-Q4_K_M.gguf",
      "sha256": "{}",
      "size": 100
    }}
  ],
  "pulled_at": {}
}}"#,
        sha256(&[1; 100]),
        m.manifest.pulled_at
    );
    let path = d.0.join("manifests/hf.co/o/r/Q4_K_M.json");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), old);
    assert_eq!(store.get(&target("hf.co/o/r:Q4_K_M")).unwrap(), Some(m));

    // one from a newer version is refused
    std::fs::write(&path, old.replace("\"schema\": 1", "\"schema\": 5")).unwrap();
    let err = store.get(&target("hf.co/o/r:Q4_K_M")).unwrap_err();
    assert!(err.to_string().contains("newer"), "{err}");
}
