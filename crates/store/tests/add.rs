//! `Store::add`: files already on this machine, into the store (issue #5).

#![forbid(unsafe_code)]

use aie_gguf::write::Writer;
use aie_gguf::{GgmlType, Value};
use aie_store::{AddMode, LocalRef, ModelRef, Progress, Source, Store};
use std::path::{Path, PathBuf};

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dir(name: &str) -> Dir {
    let d = std::env::temp_dir().join(format!("aie-add-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    Dir(d)
}

fn gguf(path: &Path, split: Option<(u16, u16)>, tensor: &str) {
    let mut w = Writer::new().str("general.architecture", "x");
    if let Some((count, no)) = split {
        w = w
            .kv("split.count", Value::U16(count))
            .kv("split.no", Value::U16(no));
    }
    w.tensor(tensor, GgmlType::F32, &[256])
        .write_file(path)
        .unwrap();
}

fn added(name: &str) -> LocalRef {
    LocalRef::new(name, None).unwrap()
}

#[tokio::test]
async fn adds_a_file_by_hard_link_and_finds_it_by_name() {
    let d = dir("one");
    let src = d.0.join("src/model.gguf");
    std::fs::create_dir_all(src.parent().unwrap()).unwrap();
    gguf(&src, None, "a");
    let store = Store::open(d.0.join("store")).unwrap();
    let mut events: Vec<Progress> = Vec::new();
    let m = store
        .add(&src, &added("mine"), AddMode::LinkOrCopy, &mut |p| {
            events.push(p)
        })
        .await
        .unwrap();
    assert_eq!(m.manifest.name, "local/mine:latest");
    assert!(
        matches!(&m.manifest.source, Source::Local { name, tag, .. } if name == "mine" && tag == "latest")
    );
    assert_eq!(
        std::fs::read(&m.path).unwrap(),
        std::fs::read(&src).unwrap()
    );
    assert_eq!(events.last().unwrap().done, events.last().unwrap().total);
    // Same filesystem: the blob is the original's inode, no copy.
    use std::os::unix::fs::MetadataExt;
    assert_eq!(
        std::fs::metadata(store.blob_path(&m.manifest.files[0].sha256))
            .unwrap()
            .ino(),
        std::fs::metadata(&src).unwrap().ino()
    );

    let r = ModelRef::parse("local/mine").unwrap();
    assert_eq!(store.get(&r).unwrap().unwrap().path, m.path);
    assert_eq!(store.list().unwrap().len(), 1);
    // Adding again under another name shares the blob; removing one keeps it.
    store
        .add(&src, &added("again"), AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    store.remove(&r).unwrap();
    assert!(store.get(&r).unwrap().is_none());
    let again = store
        .get(&ModelRef::parse("local/again").unwrap())
        .unwrap()
        .unwrap();
    assert!(again.path.exists());
    // The original is untouched by removal.
    assert!(src.exists());
}

#[tokio::test]
async fn copies_when_asked_and_keeps_split_names() {
    let d = dir("split");
    let first = d.0.join("big-00001-of-00002.gguf");
    gguf(&first, Some((2, 0)), "a");
    gguf(&d.0.join("big-00002-of-00002.gguf"), Some((2, 1)), "b");
    let store = Store::open(d.0.join("store")).unwrap();
    let m = store
        .add(&first, &added("big"), AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    let names: Vec<&str> = m.manifest.files.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        names,
        ["big-00001-of-00002.gguf", "big-00002-of-00002.gguf"]
    );
    // Opening the store's copy finds both parts by name.
    let shards = aie_gguf::open_shards(&m.path, true).unwrap();
    assert_eq!(shards.len(), 2);
    use std::os::unix::fs::MetadataExt;
    assert_ne!(
        std::fs::metadata(store.blob_path(&m.manifest.files[0].sha256))
            .unwrap()
            .ino(),
        std::fs::metadata(&first).unwrap().ino()
    );
}

#[tokio::test]
async fn names_a_blob_without_an_extension_as_gguf() {
    // Another engine's blob store names files by digest, without .gguf.
    let d = dir("blob");
    let src = d.0.join("sha256-0123abcd");
    gguf(&src, None, "a");
    let store = Store::open(d.0.join("store")).unwrap();
    let m = store
        .add(&src, &added("other"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap();
    assert!(m.path.to_string_lossy().ends_with("sha256-0123abcd.gguf"));
}

#[tokio::test]
async fn refuses_what_isnt_a_whole_gguf() {
    let d = dir("bad");
    let store = Store::open(d.0.join("store")).unwrap();
    let txt = d.0.join("notes.txt");
    std::fs::write(&txt, "hello").unwrap();
    let e = store
        .add(&txt, &added("x"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("not a usable GGUF"), "{e}");
    // A split model with a part missing.
    let first = d.0.join("m-00001-of-00002.gguf");
    gguf(&first, Some((2, 0)), "a");
    let e = store
        .add(&first, &added("x"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("part 2 of 2"), "{e}");
    // Both parts with the same tensor: nothing could load it.
    gguf(&d.0.join("m-00002-of-00002.gguf"), Some((2, 1)), "a");
    let e = store
        .add(&first, &added("x"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("more than one part"), "{e}");
    let missing = store
        .add(
            &d.0.join("nope.gguf"),
            &added("x"),
            AddMode::LinkOrCopy,
            &mut |_| {},
        )
        .await
        .unwrap_err()
        .to_string();
    assert!(missing.contains("nope.gguf"), "{missing}");
    assert!(store.list().unwrap().is_empty());
}

fn ino(p: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(p).unwrap().ino()
}

#[tokio::test]
async fn copy_mode_never_shares_the_source() {
    let d = dir("copy-after-link");
    let src = d.0.join("m.gguf");
    gguf(&src, None, "a");
    let store = Store::open(d.0.join("store")).unwrap();
    let linked = store
        .add(&src, &added("linked"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap();
    let blob = store.blob_path(&linked.manifest.files[0].sha256);
    assert_eq!(ino(&blob), ino(&src));
    // The blob is already there, as a link to src: --copy still copies.
    store
        .add(&src, &added("copied"), AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    assert_ne!(ino(&blob), ino(&src));
    assert_eq!(std::fs::read(&blob).unwrap(), std::fs::read(&src).unwrap());
}

#[tokio::test]
async fn a_blob_with_the_wrong_bytes_is_replaced() {
    let d = dir("corrupt");
    let src = d.0.join("m.gguf");
    gguf(&src, None, "a");
    let store = Store::open(d.0.join("store")).unwrap();
    let m = store
        .add(&src, &added("m"), AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    let blob = store.blob_path(&m.manifest.files[0].sha256);
    let len = std::fs::metadata(&blob).unwrap().len() as usize;
    std::fs::write(&blob, vec![0u8; len]).unwrap();
    store
        .add(&src, &added("m"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap();
    assert_eq!(std::fs::read(&blob).unwrap(), std::fs::read(&src).unwrap());
}

#[tokio::test]
async fn refuses_a_fifo_and_an_unchecked_name() {
    let d = dir("fifo");
    let store = Store::open(d.0.join("store")).unwrap();
    let fifo = d.0.join("pipe.gguf");
    assert!(
        std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success()
    );
    // returns instead of blocking on a pipe with no writer
    let e = store
        .add(&fifo, &added("x"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap_err()
        .to_string();
    assert!(e.contains("isn't a regular file"), "{e}");
    let src = d.0.join("m.gguf");
    gguf(&src, None, "a");
    let sneaky = LocalRef {
        name: "../../escape".into(),
        tag: "latest".into(),
    };
    assert!(
        store
            .add(&src, &sneaky, AddMode::LinkOrCopy, &mut |_| {})
            .await
            .is_err()
    );
}

#[tokio::test]
async fn finds_split_parts_beside_a_symlinked_first_part() {
    let d = dir("symlink-split");
    std::fs::create_dir_all(d.0.join("real")).unwrap();
    std::fs::create_dir_all(d.0.join("model")).unwrap();
    let target = d.0.join("real/big-00001-of-00002.gguf");
    gguf(&target, Some((2, 0)), "a");
    let first = d.0.join("model/big-00001-of-00002.gguf");
    std::os::unix::fs::symlink(&target, &first).unwrap();
    gguf(
        &d.0.join("model/big-00002-of-00002.gguf"),
        Some((2, 1)),
        "b",
    );
    let store = Store::open(d.0.join("store")).unwrap();
    let m = store
        .add(&first, &added("big"), AddMode::LinkOrCopy, &mut |_| {})
        .await
        .unwrap();
    assert_eq!(m.manifest.files.len(), 2);
    // linked to the real file, not to the symlink
    assert_eq!(
        ino(&store.blob_path(&m.manifest.files[0].sha256)),
        ino(&target)
    );
}

#[tokio::test]
async fn replacing_a_model_frees_its_old_blobs() {
    let d = dir("replace");
    let (a, b) = (d.0.join("a.gguf"), d.0.join("b.gguf"));
    gguf(&a, None, "a");
    gguf(&b, None, "b");
    let store = Store::open(d.0.join("store")).unwrap();
    let old = store
        .add(&a, &added("m"), AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    let new = store
        .add(&b, &added("m"), AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    assert!(!store.blob_path(&old.manifest.files[0].sha256).exists());
    assert!(store.blob_path(&new.manifest.files[0].sha256).exists());
    assert_eq!(
        std::fs::read(&new.path).unwrap(),
        std::fs::read(&b).unwrap()
    );
}

#[tokio::test]
async fn an_unreadable_manifest_is_listed_around_but_never_collected_around() {
    let d = dir("unreadable");
    let src = d.0.join("m.gguf");
    gguf(&src, None, "a");
    let store = Store::open(d.0.join("store")).unwrap();
    store
        .add(&src, &added("m"), AddMode::Copy, &mut |_| {})
        .await
        .unwrap();
    // say, a manifest a newer version wrote
    let future = d.0.join("store/manifests/future.json");
    std::fs::write(&future, r#"{"schema": 9, "source": {"Martian": {}}}"#).unwrap();
    assert_eq!(store.list().unwrap().len(), 1);
    // its blobs can't be known, so nothing is collected
    assert!(store.gc().is_err());
}

#[tokio::test]
async fn collection_drops_an_interrupted_adds_copy_but_keeps_downloads() {
    let d = dir("orphans");
    let store = Store::open(d.0.join("store")).unwrap();
    let blobs = d.0.join("store/blobs/sha256");
    std::fs::create_dir_all(&blobs).unwrap();
    // left by an add that was killed mid-copy, and by a pull that can resume
    let orphan = blobs.join("add-12345-0.partial");
    let download = blobs.join(format!("{}.partial", "ab".repeat(32)));
    std::fs::write(&orphan, "half a model").unwrap();
    std::fs::write(&download, "half a download").unwrap();
    store.gc().unwrap();
    assert!(!orphan.exists());
    assert!(download.exists());
}

fn projector(path: &Path) {
    Writer::new()
        .str("general.architecture", "clip")
        .tensor("v.patch_embd.bias", GgmlType::F32, &[4])
        .write_file(path)
        .unwrap();
}

#[tokio::test]
async fn takes_the_vision_file_named_or_beside_the_model() {
    let d = dir("vision");
    let src = d.0.join("src/model.gguf");
    std::fs::create_dir_all(src.parent().unwrap()).unwrap();
    gguf(&src, None, "a");
    let store = Store::open(d.0.join("store")).unwrap();
    let add = async |vision: Option<&Path>| {
        let r = added("seeing");
        store
            .add_with_vision(&src, vision, &r, AddMode::Copy, &mut |_| {})
            .await
    };
    assert_eq!(add(None).await.unwrap().vision, None);

    let beside = src.with_file_name("mmproj-F16.gguf");
    projector(&beside);
    let m = add(None).await.unwrap();
    assert_eq!(m.manifest.files.len(), 1);
    let vision = m.vision.unwrap();
    assert_eq!(
        std::fs::read(&vision).unwrap(),
        std::fs::read(&beside).unwrap()
    );

    // two beside it: neither is guessed
    let second = src.with_file_name("mmproj-F32.gguf");
    projector(&second);
    assert_eq!(add(None).await.unwrap().vision, None);
    assert!(add(Some(&second)).await.unwrap().vision.is_some());

    // a named file must be a vision file
    let e = add(Some(&src)).await.unwrap_err().to_string();
    assert!(e.contains("not a vision file"), "{e}");
}
