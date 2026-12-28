//! What a model takes from a second repo: the voices of a bundle, the audio
//! codec of a GGUF. From a local mock of the Hugging Face Hub with several
//! repos and commits.

#![forbid(unsafe_code)]

use aie_gguf::Value;
use aie_gguf::write::Writer;
use aie_store::hf::Hub;
use aie_store::{
    AddMode, Error, Format, HfRef, LocalRef, Model, ModelRef, Problem, Report, Store, VerifyOptions,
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

type Tree = BTreeMap<String, Vec<u8>>;

#[derive(Default)]
struct Repos {
    /// repo name -> its commits, oldest first
    commits: Mutex<BTreeMap<String, Vec<Tree>>>,
    /// `repo/path` of every download
    downloads: Mutex<Vec<String>>,
}

impl Repos {
    fn commit(&self, repo: &str, files: &[(&str, &[u8])]) {
        let tree = files.iter().map(|(p, d)| (p.to_string(), d.to_vec()));
        let mut c = self.commits.lock().unwrap();
        c.entry(repo.into()).or_default().push(tree.collect());
    }

    fn tree(&self, repo: &str, sha: &str) -> Option<Tree> {
        let n: usize = sha.parse().ok()?;
        self.commits.lock().unwrap().get(repo)?.get(n).cloned()
    }

    fn take(&self) -> Vec<String> {
        let mut d = std::mem::take(&mut *self.downloads.lock().unwrap());
        d.sort();
        d
    }
}

fn sha_of_commit(n: usize) -> String {
    format!("{n:040}")
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha256(b: &[u8]) -> String {
    hex(&Sha256::digest(b))
}

async fn revision(
    State(r): State<Arc<Repos>>,
    Path((_o, repo, _)): Path<(String, String, String)>,
) -> Response {
    match r.commits.lock().unwrap().get(&repo) {
        Some(c) => {
            axum::Json(serde_json::json!({ "sha": sha_of_commit(c.len() - 1) })).into_response()
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn tree(
    State(r): State<Arc<Repos>>,
    Path((_o, repo, sha)): Path<(String, String, String)>,
) -> Response {
    let Some(files) = r.tree(&repo, &sha) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let entries: Vec<_> = files
        .iter()
        .map(|(p, d)| {
            let mut h = Sha1::new();
            h.update(format!("blob {}\0", d.len()));
            h.update(d);
            let lfs = (p.ends_with(".safetensors") || p.ends_with(".gguf") || p.ends_with(".bin"))
                .then(|| serde_json::json!({ "oid": sha256(d) }));
            serde_json::json!({ "type": "file", "path": p, "size": d.len(),
                "oid": hex(&h.finalize()), "lfs": lfs })
        })
        .collect();
    axum::Json(entries).into_response()
}

async fn resolve(
    State(r): State<Arc<Repos>>,
    Path((_o, repo, sha, path)): Path<(String, String, String, String)>,
) -> Response {
    r.downloads.lock().unwrap().push(format!("{repo}/{path}"));
    match r.tree(&repo, &sha).and_then(|t| t.get(&path).cloned()) {
        Some(d) => d.into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn serve() -> (Hub, Arc<Repos>) {
    let repos = Arc::new(Repos::default());
    let app = Router::new()
        .route("/api/models/{o}/{r}/revision/{rev}", get(revision))
        .route("/api/models/{o}/{r}/tree/{rev}", get(tree))
        .route("/{o}/{r}/resolve/{rev}/{*path}", get(resolve))
        .with_state(repos.clone());
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    (Hub::new(base, None).unwrap(), repos)
}

struct Dir(std::path::PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dir(name: &str) -> (Dir, Store) {
    let d = std::env::temp_dir().join(format!("aie-voices-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let store = Store::open(d.join("store")).unwrap();
    (Dir(d), store)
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

const CONFIG: &[u8] = br#"{"model_type":"gradium_phonon_tts","languages":["en"]}"#;

type Files<'a> = &'a [(&'a str, &'a [u8])];

const PHONON: Files = &[
    ("config.json", CONFIG),
    ("tokenizer.json", b"{}"),
    ("model.safetensors", &[7; 900]),
    ("default-voice.safetensors", b"default"),
    ("voices/own.safetensors", b"own voice"),
    ("voices/sub/deep.safetensors", b"no"),
    ("voices/.hidden.safetensors", b"no"),
    ("voices/readme.txt", b"no"),
    ("model.q8.gguf", b"q8"),
    ("model.q4k.gguf", b"q4k"),
];

const CATALOG: &str = r#"{"filename":"voices/a.safetensors","name":"Zoë","voice_id":"a","language":"en","locale":"en-us","gender":"f","age":"adult","description":"calm"}

{"filename":"voices/b.safetensors","name":"ZOË","voice_id":"b","language":"en"}
{"filename":"voices/c.safetensors","name":"Kauã","language":"pt"}
{"filename":"voices/a.safetensors","name":"../escape","language":"en"}
{"filename":"voices/a.safetensors","name":"a/b","language":"en"}
{"filename":"../x.safetensors","name":"outside","language":"en"}
{"filename":"voices/gone.safetensors","name":"gone","language":"en"}
{"filename":"voices/d.safetensors","name":"Own","locale":"en-GB"}
"#;

const VOICES: Files = &[
    ("voices.jsonl", CATALOG.as_bytes()),
    ("voices/a.safetensors", b"voice a"),
    ("voices/b.safetensors", b"voice b"),
    ("voices/c.safetensors", b"voice c"),
    ("voices/d.safetensors", b"voice d"),
];

/// What the model's folder holds, `voices/` looked into.
fn held(m: &Model) -> Vec<String> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(&m.path).unwrap() {
        let name = e.unwrap().file_name().into_string().unwrap();
        if name == "voices" {
            for e in std::fs::read_dir(m.path.join(&name)).unwrap() {
                out.push(format!(
                    "voices/{}",
                    e.unwrap().file_name().to_str().unwrap()
                ));
            }
        } else {
            out.push(name);
        }
    }
    out.sort();
    out
}

fn voices_of(m: &Model) -> Vec<String> {
    held(m)
        .into_iter()
        .filter_map(|n| Some(n.strip_prefix("voices/")?.replace(".safetensors", "")))
        .collect()
}

fn read(m: &Model, path: &str) -> Vec<u8> {
    std::fs::read(m.path.join(path)).unwrap()
}

fn blobs(store: &Store) -> usize {
    std::fs::read_dir(store.root().join("blobs/sha256"))
        .unwrap()
        .count()
}

async fn pull(store: &Store, hub: &Hub, name: &str) -> Result<Model, Error> {
    store.pull(hub, &hf(name), &mut |_| {}).await
}

async fn pull_voices(store: &Store, hub: &Hub, name: &str, voices: &str) -> Result<Model, Error> {
    store
        .pull_voices(hub, &target(name), &hf(voices), &mut |_| {})
        .await
}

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
async fn a_phonon_repo_with_gguf_files_is_a_bundle() {
    let (_d, store) = dir("phonon");
    let (hub, repos) = serve().await;
    repos.commit("tts", PHONON);
    let m = pull(&store, &hub, "hf.co/o/tts").await.unwrap();
    assert_eq!(m.manifest.name, "hf.co/o/tts:latest");
    assert_eq!(m.architecture(), Some("gradium_phonon_tts"));
    assert_eq!(m.manifest.schema, 2);
    assert_eq!(
        held(&m),
        [
            "config.json",
            "default-voice.safetensors",
            "model.safetensors",
            "tokenizer.json",
            "voices/own.safetensors",
        ]
    );
    assert_eq!(read(&m, "voices/own.safetensors"), b"own voice");
    repos.take();
    assert_eq!(
        pull(&store, &hub, "hf.co/o/tts:latest").await.unwrap().path,
        m.path
    );
    assert!(repos.take().is_empty());

    // a quantization tag still means GGUF
    let q = pull(&store, &hub, "hf.co/o/tts:model.q8").await.unwrap();
    assert_eq!(q.format(), Format::Gguf);
    assert_eq!(repos.take(), ["tts/model.q8.gguf"]);

    let report = verify(&store, &hub, "hf.co/o/tts:latest", false).await;
    assert!(report.ok() && report.findings.is_empty(), "{report:?}");
    std::fs::remove_file(store.blob_path(&sha256(b"own voice"))).unwrap();
    std::fs::remove_file(m.path.join("voices/own.safetensors")).unwrap();
    std::fs::write(m.path.join("voices/stray"), b"x").unwrap();
    let report = verify(&store, &hub, "hf.co/o/tts:latest", true).await;
    assert!(report.ok(), "{report:?}");
    let extra: Vec<&str> = report
        .findings
        .iter()
        .filter(|f| f.problem == Problem::Extra)
        .map(|f| f.file.as_str())
        .collect();
    assert_eq!(extra, ["voices/stray"]);
    assert_eq!(read(&m, "voices/own.safetensors"), b"own voice");

    store.remove(&target("hf.co/o/tts:latest")).unwrap();
    store.remove(&target("hf.co/o/tts:model.q8")).unwrap();
    assert_eq!(blobs(&store), 0);
}

#[tokio::test]
async fn phonon_needs_its_default_voice_and_small_voices() {
    let (_d, store) = dir("required");
    let (hub, repos) = serve().await;
    repos.commit("tts", &PHONON[..3]);
    let err = pull(&store, &hub, "hf.co/o/tts").await.unwrap_err();
    assert!(err.to_string().contains("default-voice"), "{err}");
    assert_eq!(repos.take(), ["tts/config.json"]);

    let big = vec![0; (16 << 20) + 1];
    let mut files = PHONON[..4].to_vec();
    files.push(("voices/big.safetensors", &big));
    repos.commit("tts", &files);
    let err = pull(&store, &hub, "hf.co/o/tts").await.unwrap_err();
    assert!(err.to_string().contains("too large for a voice"), "{err}");
    assert_eq!(repos.take(), ["tts/config.json"]);
}

#[tokio::test]
async fn other_repos_with_gguf_files_stay_gguf() {
    let gguf: (&str, &[u8]) = ("M-Q4_K_M.gguf", b"gguf");
    let weights: (&str, &[u8]) = ("model.safetensors", b"w");
    let cases: [(Files, &[&str]); 4] = [
        // no config.json: nothing more is asked for
        (&[gguf, weights], &[]),
        // no safetensors: config.json isn't looked at
        (&[gguf, ("config.json", CONFIG)], &[]),
        (
            &[gguf, weights, ("config.json", b"not json")],
            &["config.json"],
        ),
        (
            &[gguf, weights, ("config.json", br#"{"model_type":"llama"}"#)],
            &["config.json"],
        ),
    ];
    for (i, (files, asked)) in cases.iter().enumerate() {
        let (_d, store) = dir(&format!("gguf-{i}"));
        let (hub, repos) = serve().await;
        repos.commit("r", files);
        let m = pull(&store, &hub, "hf.co/o/r").await.unwrap();
        assert_eq!(m.format(), Format::Gguf, "{i}");
        let mut want: Vec<String> = vec!["r/M-Q4_K_M.gguf".into()];
        want.extend(asked.iter().map(|a| format!("r/{a}")));
        assert_eq!(repos.take(), want, "{i}");
    }
}

#[tokio::test]
async fn installs_keeps_updates_and_repairs_voices() {
    let (_d, store) = dir("install");
    let (hub, repos) = serve().await;
    repos.commit("tts", PHONON);
    repos.commit("v", VOICES);
    let m = pull_voices(&store, &hub, "hf.co/o/tts", "hf.co/o/v")
        .await
        .unwrap();
    // the model has a voice called "own" already
    assert_eq!(voices_of(&m), ["Own-2", "ZOË-2", "Zoë", "own"]);
    assert_eq!(read(&m, "voices/Zoë.safetensors"), b"voice a");
    assert_eq!(read(&m, "voices/ZOË-2.safetensors"), b"voice b");
    assert_eq!(m.manifest.schema, 3);
    let v = m.manifest.voices.as_ref().unwrap();
    assert_eq!(
        (v.repo.as_str(), v.revision.clone()),
        ("o/v", sha_of_commit(0))
    );
    assert_eq!(v.files[0].source, "voices/a.safetensors");
    assert_eq!(
        store.get(&target("hf.co/o/tts:latest")).unwrap(),
        Some(m.clone())
    );
    assert_eq!(store.gc().unwrap(), 0);
    let report = verify(&store, &hub, "hf.co/o/tts:latest", false).await;
    assert!(report.ok() && report.findings.is_empty(), "{report:?}");

    // damage, and repair from the voices repo
    std::fs::write(store.blob_path(&sha256(b"voice a")), b"voice X").unwrap();
    std::fs::remove_file(m.path.join("voices/ZOË-2.safetensors")).unwrap();
    repos.take();
    let report = verify(&store, &hub, "hf.co/o/tts:latest", false).await;
    assert_eq!(report.findings.len(), 2, "{report:?}");
    assert!(!report.ok());
    let report = verify(&store, &hub, "hf.co/o/tts:latest", true).await;
    assert!(report.ok(), "{report:?}");
    assert_eq!(repos.take(), ["v/voices/a.safetensors"]);
    assert_eq!(read(&m, "voices/Zoë.safetensors"), b"voice a");
    assert_eq!(read(&m, "voices/ZOË-2.safetensors"), b"voice b");

    // the model again, without voices: they stay
    repos.commit("tts", PHONON);
    let again = pull(&store, &hub, "hf.co/o/tts").await.unwrap();
    assert_eq!(again.manifest.voices, m.manifest.voices);
    assert_eq!(voices_of(&again), voices_of(&m));
    assert!(!repos.take().iter().any(|d| d.starts_with("v/")));

    // a new commit of the voices replaces them; only voices are asked for
    repos.commit(
        "v",
        &[
            (
                "voices.jsonl",
                br#"{"filename":"voices/a.safetensors","name":"New","language":"en"}"#,
            ),
            ("voices/a.safetensors", b"voice new"),
        ],
    );
    let new = pull_voices(&store, &hub, "hf.co/o/tts", "hf.co/o/v")
        .await
        .unwrap();
    assert_eq!(voices_of(&new), ["New", "own"]);
    assert_eq!(new.manifest.voices.unwrap().revision, sha_of_commit(1));
    assert_eq!(repos.take(), ["v/voices.jsonl", "v/voices/a.safetensors"]);
    assert!(!store.blob_path(&sha256(b"voice b")).exists());

    store.remove(&target("hf.co/o/tts:latest")).unwrap();
    assert_eq!(blobs(&store), 0);
}

#[tokio::test]
async fn kept_voices_make_way_for_the_models_own() {
    let (_d, store) = dir("collide");
    let (hub, repos) = serve().await;
    repos.commit("tts", &PHONON[..4]);
    repos.commit("v", &[("voices/own.safetensors", b"theirs")]);
    let m = pull_voices(&store, &hub, "hf.co/o/tts", "hf.co/o/v")
        .await
        .unwrap();
    assert_eq!(voices_of(&m), ["own"]);
    repos.commit("tts", &PHONON[..5]);
    let m = pull(&store, &hub, "hf.co/o/tts").await.unwrap();
    assert_eq!(voices_of(&m), ["own-2", "own"]);
    assert_eq!(read(&m, "voices/own.safetensors"), b"own voice");
    assert_eq!(read(&m, "voices/own-2.safetensors"), b"theirs");
}

#[tokio::test]
async fn without_a_catalog_voices_go_by_file_name() {
    let (_d, store) = dir("no-catalog");
    let (hub, repos) = serve().await;
    repos.commit("tts", &PHONON[..4]);
    repos.commit(
        "v",
        &[
            ("voices/Ann B.safetensors", b"ann"),
            ("voices/sub/x.safetensors", b"no"),
            ("x.safetensors", b"no"),
        ],
    );
    pull(&store, &hub, "hf.co/o/tts").await.unwrap();
    repos.take();
    // installed already: the model isn't asked about
    let m = pull_voices(&store, &hub, "hf.co/o/tts", "hf.co/o/v")
        .await
        .unwrap();
    assert_eq!(voices_of(&m), ["Ann B"]);
    assert_eq!(repos.take(), ["v/voices/Ann B.safetensors"]);
}

#[tokio::test]
async fn refuses_voices_that_cannot_be_installed() {
    let (_d, store) = dir("refuse");
    let (hub, repos) = serve().await;
    repos.commit(
        "stt",
        &[
            ("config.json", br#"{"model_type":"whisper"}"#),
            ("tokenizer.json", b"{}"),
            ("model.safetensors", b"w"),
        ],
    );
    repos.commit("llm", &[("M-Q4_K_M.gguf", b"gguf")]);
    repos.commit("tts", PHONON);
    repos.commit("v", VOICES);
    let big = vec![0; (16 << 20) + 1];
    repos.commit("big", &[("voices/big.safetensors", &big)]);
    repos.commit("none", &[("README.md", b"x")]);

    for (model, voices, why, asked) in [
        ("stt", "hf.co/o/v", "whisper model has no voices", 1),
        ("llm", "hf.co/o/v", "GGUF model has no voices", 0),
        ("tts:q8", "hf.co/o/v", "GGUF model has no voices", 0),
        ("tts", "hf.co/o/v:main", "without a tag", 0),
        ("tts", "hf.co/o/big", "too large for a voice", 1),
        ("tts", "hf.co/o/none", "no voices", 1),
        ("tts", "hf.co/o/missing", "not found", 1),
    ] {
        let err = pull_voices(&store, &hub, &format!("hf.co/o/{model}"), voices)
            .await
            .unwrap_err();
        assert!(err.to_string().contains(why), "{model} {voices}: {err}");
        // at most the model's config.json: no weights
        let downloads = repos.take();
        assert!(downloads.len() <= asked, "{model} {voices}: {downloads:?}");
    }
    assert!(store.list().unwrap().is_empty());

    // and into an installed model
    pull(&store, &hub, "hf.co/o/stt").await.unwrap();
    let err = pull_voices(&store, &hub, "hf.co/o/stt", "hf.co/o/v")
        .await
        .unwrap_err();
    assert!(err.to_string().contains("no voices"), "{err}");
}

#[tokio::test]
async fn adds_a_folder_with_voices_and_gives_it_more() {
    let (d, store) = dir("add");
    let (hub, repos) = serve().await;
    let src = d.0.join("src");
    std::fs::create_dir_all(src.join("voices")).unwrap();
    for (n, c) in PHONON {
        if !n.contains("sub/") {
            std::fs::write(src.join(n), c).unwrap();
        }
    }
    let r = LocalRef::new("t", None).unwrap();
    let m = store
        .add(&src, &r, AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    assert_eq!(voices_of(&m), ["own"]);
    assert_eq!(read(&m, "voices/own.safetensors"), b"own voice");

    repos.commit("v", VOICES);
    let added = ModelRef::Added(r);
    let m = store
        .pull_voices(&hub, &added, &hf("hf.co/o/v"), &mut |_| {})
        .await
        .unwrap();
    assert_eq!(voices_of(&m), ["Own-2", "ZOË-2", "Zoë", "own"]);
    std::fs::remove_file(store.blob_path(&sha256(b"voice a"))).unwrap();
    let opts = VerifyOptions {
        repair: true,
        quick: false,
    };
    let report = store.verify(&hub, &added, opts, &mut |_| {}).await.unwrap();
    assert!(report.ok(), "{report:?}");
    assert_eq!(read(&m, "voices/Zoë.safetensors"), b"voice a");
}

/// A header-only GGUF of `arch` with Orpheus's token layout up to `tokens`.
fn gguf(arch: &str, tokens: usize, tag: &str) -> Vec<u8> {
    let start = aie_gguf::ORPHEUS_CUSTOM_TOKEN_0;
    let list = (0..tokens)
        .map(|i| match i.checked_sub(start) {
            Some(n) => Value::String(format!("<custom_token_{n}>")),
            None => Value::String(format!("t{i}")),
        })
        .collect();
    let w = Writer::new()
        .str("general.architecture", arch)
        .str("general.name", tag)
        .kv("tokenizer.ggml.tokens", Value::Array(8, list));
    let mut out = Vec::new();
    w.write(&mut out).unwrap();
    out
}

fn orpheus(tag: &str) -> Vec<u8> {
    let tokens = aie_gguf::ORPHEUS_CUSTOM_TOKEN_0 + aie_gguf::ORPHEUS_CUSTOM_TOKENS;
    gguf("llama", tokens, tag)
}

const SNAC: &[u8] =
    br#"{"sampling_rate":24000,"encoder_dim":48,"encoder_rates":[2,4,8,8],"decoder_dim":1024,
    "decoder_rates":[8,8,4,2],"attn_window_size":null,"codebook_size":4096,"codebook_dim":8,
    "vq_strides":[4,2,1],"noise":false,"depthwise":true}"#;
const CODEC: Files = &[("config.json", SNAC), ("pytorch_model.bin", &[3; 500])];

async fn pull_codec(store: &Store, hub: &Hub, name: &str, codec: &str) -> Result<Model, Error> {
    store
        .pull_codec(hub, &target(name), &hf(codec), &mut |_| {})
        .await
}

#[tokio::test]
async fn installs_keeps_repairs_and_removes_a_codec() {
    let (hub, repos) = serve().await;
    let weights = orpheus("a");
    repos.commit("tts", &[("tts-Q8_0.gguf", &weights)]);
    repos.commit("snac", CODEC);
    let (_d, store) = dir("codec");
    let had = pull(&store, &hub, "hf.co/o/tts:Q8_0").await.unwrap();
    assert!(had.codec.is_none());
    repos.take();

    // into the installed model: no weights again
    let m = pull_codec(&store, &hub, "hf.co/o/tts", "hf.co/o/snac")
        .await
        .unwrap();
    assert_eq!(repos.take(), ["snac/config.json", "snac/pytorch_model.bin"]);
    let folder = m.codec.clone().unwrap();
    assert_eq!(std::fs::read(folder.join("config.json")).unwrap(), SNAC);
    assert_eq!(
        std::fs::read(folder.join("pytorch_model.bin")).unwrap(),
        [3; 500]
    );
    assert_eq!(m.path, had.path);
    assert_eq!(m.manifest.schema, 4);
    assert_eq!(m.manifest.size(), (weights.len() + SNAC.len() + 500) as u64);
    assert_eq!(blobs(&store), 3);
    // versions from before codecs can't read it, so they don't collect it
    let json = serde_json::to_value(&m.manifest).unwrap();
    assert!(json.get("files").is_none() && json["bundle_files"].is_array());
    assert_eq!(store.gc().unwrap(), 0);
    assert_eq!(store.list().unwrap()[0].manifest, m.manifest);

    // a new pull keeps it
    let changed = orpheus("b");
    repos.commit("tts", &[("tts-Q8_0.gguf", &changed)]);
    let m = pull(&store, &hub, "hf.co/o/tts:Q8_0").await.unwrap();
    assert!(m.codec.is_some() && m.manifest.codec.is_some());
    assert_eq!(repos.take(), ["tts/tts-Q8_0.gguf"]);

    // unless the new file doesn't take one
    repos.commit("tts", &[("tts-Q8_0.gguf", &gguf("llama", 3, "plain"))]);
    let plain = pull(&store, &hub, "hf.co/o/tts:Q8_0").await.unwrap();
    assert!(plain.codec.is_none() && plain.manifest.codec.is_none());
    assert_eq!(plain.manifest.schema, 1);
    repos.commit("tts", &[("tts-Q8_0.gguf", &changed)]);
    pull(&store, &hub, "hf.co/o/tts:Q8_0").await.unwrap();
    let m = pull_codec(&store, &hub, "hf.co/o/tts:Q8_0", "hf.co/o/snac")
        .await
        .unwrap();
    store.gc().unwrap();
    repos.take();

    // a damaged codec file is found and downloaded again
    let weights = m.codec.as_ref().unwrap().join("pytorch_model.bin");
    let blob = std::fs::canonicalize(&weights).unwrap();
    std::fs::remove_file(&blob).unwrap();
    std::fs::write(&blob, [4; 500]).unwrap();
    let report = verify(&store, &hub, "hf.co/o/tts:Q8_0", false).await;
    assert!(!report.ok() && report.complete, "{report:?}");
    assert_eq!(report.findings.len(), 1, "{report:?}");
    assert_eq!(report.findings[0].problem, Problem::Damaged);
    assert_eq!(report.findings[0].file, "codec/pytorch_model.bin");
    assert_eq!(report.findings[0].download, 500);
    let report = verify(&store, &hub, "hf.co/o/tts:Q8_0", true).await;
    assert!(report.ok(), "{report:?}");
    assert_eq!(std::fs::read(&weights).unwrap(), [3; 500]);
    assert_eq!(repos.take(), ["snac/pytorch_model.bin"]);

    // another codec replaces it, safetensors preferred
    repos.commit(
        "snac2",
        &[
            ("config.json", SNAC),
            ("pytorch_model.bin", b"pickle"),
            ("model.safetensors", &[5; 300]),
        ],
    );
    let m = pull_codec(&store, &hub, "hf.co/o/tts:Q8_0", "hf.co/o/snac2")
        .await
        .unwrap();
    // the config is the one already there
    assert_eq!(repos.take(), ["snac2/model.safetensors"]);
    assert!(!weights.exists());
    // the old weights go; the config both have stays
    assert_eq!(blobs(&store), 3);
    assert!(m.codec.is_some());
    store.remove(&target("hf.co/o/tts:Q8_0")).unwrap();
    store.gc().unwrap();
    assert_eq!(blobs(&store), 0);

    // a model that isn't installed is pulled with it
    let m = pull_codec(&store, &hub, "hf.co/o/tts", "hf.co/o/snac")
        .await
        .unwrap();
    assert!(m.codec.is_some());
    assert_eq!(m.manifest.name, "hf.co/o/tts:Q8_0");
}

#[tokio::test]
async fn refuses_codecs_that_cannot_be_installed() {
    let (hub, repos) = serve().await;
    repos.commit("tts", &[("tts-Q8_0.gguf", &orpheus("a"))]);
    repos.commit(
        "short",
        &[("short-Q8_0.gguf", &gguf("llama", 128_300, "s"))],
    );
    repos.commit("other", &[("other-Q8_0.gguf", &gguf("qwen3", 1, "o"))]);
    repos.commit("snac", CODEC);
    let other_rate: &[u8] =
        br#"{"sampling_rate":44100,"codebook_size":4096,"vq_strides":[8,4,2,1]}"#;
    repos.commit(
        "bad-config",
        &[("config.json", other_rate), ("pytorch_model.bin", b"w")],
    );
    // what the decoder can't load doesn't install
    let grouped =
        String::from_utf8_lossy(SNAC).replace(r#""depthwise":true"#, r#""depthwise":false"#);
    repos.commit(
        "not-depthwise",
        &[
            ("config.json", grouped.as_bytes()),
            ("pytorch_model.bin", b"w"),
        ],
    );
    repos.commit("no-weights", &[("config.json", SNAC)]);
    // names that lead elsewhere are never taken for the weights
    repos.commit(
        "traversal",
        &[
            ("config.json", SNAC),
            ("../model.safetensors", b"w"),
            ("sub/pytorch_model.bin", b"w"),
        ],
    );
    let (_d, store) = dir("codec-refused");
    pull(&store, &hub, "hf.co/o/tts:Q8_0").await.unwrap();
    repos.take();

    for (model, codec, why) in [
        ("tts", "bad-config", "sampling_rate must be 24000"),
        ("tts", "not-depthwise", "depthwise must be true"),
        ("tts", "no-weights", "neither"),
        ("tts", "traversal", "neither"),
        ("tts", "snac:main", "without a tag"),
        ("short", "snac", "Orpheus's audio tokens"),
        ("other", "snac", "not llama"),
    ] {
        let e = pull_codec(
            &store,
            &hub,
            &format!("hf.co/o/{model}:Q8_0"),
            &format!("hf.co/o/{codec}"),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(e.contains(why), "{model} {codec}: {e}");
    }
    let kept = store.get(&target("hf.co/o/tts:Q8_0")).unwrap().unwrap();
    assert!(kept.manifest.codec.is_none());
}

#[tokio::test]
async fn adds_a_gguf_with_a_codec_folder() {
    let (d, store) = dir("codec-add");
    let src = d.0.join("src");
    let snac = src.join("snac");
    std::fs::create_dir_all(&snac).unwrap();
    let model = src.join("tts.gguf");
    std::fs::write(&model, orpheus("a")).unwrap();
    std::fs::write(snac.join("config.json"), SNAC).unwrap();
    let add = |file: std::path::PathBuf, name: &'static str| {
        let (store, snac) = (&store, snac.clone());
        async move {
            let r = LocalRef::new(name, None).unwrap();
            store
                .add_with_codec(&file, None, Some(&snac), &r, AddMode::Copy, &mut |_| {})
                .await
        }
    };
    let e = add(model.clone(), "a").await.unwrap_err().to_string();
    assert!(e.contains("neither"), "{e}");
    std::fs::write(snac.join("pytorch_model.bin"), b"weights").unwrap();
    let plain = src.join("plain.gguf");
    std::fs::write(&plain, gguf("llama", 3, "p")).unwrap();
    let e = add(plain, "p").await.unwrap_err().to_string();
    assert!(e.contains("can't take a codec"), "{e}");
    assert_eq!(blobs(&store), 0);

    let m = add(model, "a").await.unwrap();
    assert!(m.path.with_file_name("codec").is_dir());
    let weights = m.codec.as_ref().unwrap().join("pytorch_model.bin");
    assert_eq!(std::fs::read(&weights).unwrap(), b"weights");
    let (hub, _) = serve().await;
    let opts = VerifyOptions {
        repair: false,
        quick: false,
    };
    let name = ModelRef::parse("local/a:latest").unwrap();
    let report = store.verify(&hub, &name, opts, &mut |_| {}).await.unwrap();
    assert!(report.ok(), "{report:?}");
    std::fs::remove_file(std::fs::canonicalize(&weights).unwrap()).unwrap();
    let report = store.verify(&hub, &name, opts, &mut |_| {}).await.unwrap();
    assert_eq!(report.findings[0].file, "codec/pytorch_model.bin");
    let why = report.findings[0].unavailable.as_deref().unwrap();
    assert!(why.contains("add the model again"), "{why}");
}
