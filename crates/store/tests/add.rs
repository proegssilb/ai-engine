//! Imports of local GGUF files with `add`.

#![forbid(unsafe_code)]

use aie_store::{ModelRef, Progress, Store};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

fn tmp_store(name: &str) -> Store {
    let d = std::env::temp_dir().join(format!("aie-add-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    Store::open(d).unwrap()
}

fn write(path: &Path, content: &[u8]) {
    std::fs::write(path, content).unwrap();
}

fn noop() -> impl FnMut(Progress) + Send {
    |_| {}
}

#[tokio::test]
async fn default_and_custom_names() {
    let store = tmp_store("names");
    let dir = std::env::temp_dir().join(format!("aie-add-{}-names-src", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("M-Q4_K_M.gguf");
    write(&file, b"model content");

    // Default name: the file name without `.gguf`.
    let m = store.add(&file, None, &mut noop()).await.unwrap();
    assert_eq!(m.manifest.name, "M-Q4_K_M");
    assert!(
        m.path
            .starts_with(store.root().join("models/local/M-Q4_K_M"))
    );
    assert_eq!(std::fs::read(&m.path).unwrap(), b"model content");
    assert_eq!(
        store
            .get(&ModelRef::LocalName("M-Q4_K_M".into()))
            .unwrap()
            .map(|m| m.manifest.name),
        Some("M-Q4_K_M".to_string())
    );
    assert_eq!(store.list().unwrap().len(), 1);

    // A custom name.
    let m = store
        .add(&file, Some("renamed"), &mut noop())
        .await
        .unwrap();
    assert_eq!(m.manifest.name, "renamed");
    assert_eq!(store.list().unwrap().len(), 2);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn same_filesystem_hard_links() {
    let store = tmp_store("hardlink");
    let dir = std::env::temp_dir().join(format!("aie-add-{}-hardlink-src", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("M.gguf");
    let content: Vec<u8> = (0..50_000u32).map(|i| (i % 251) as u8).collect();
    write(&file, &content);

    store.add(&file, None, &mut noop()).await.unwrap();
    let sha = {
        use sha2::{Digest, Sha256};
        Sha256::digest(&content)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect::<String>()
    };
    let blob = store.blob_path(&sha);
    assert!(blob.exists());
    assert_eq!(
        std::fs::metadata(&blob).unwrap().ino(),
        std::fs::metadata(&file).unwrap().ino(),
        "the blob is a hard link to the source"
    );

    // Re-importing the same content under another name reuses the blob.
    store.add(&file, Some("again"), &mut noop()).await.unwrap();
    assert_eq!(store.list().unwrap().len(), 2);
    assert_eq!(std::fs::metadata(&blob).unwrap().nlink(), 2);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn removal_keeps_the_source() {
    let store = tmp_store("removal");
    let dir = std::env::temp_dir().join(format!("aie-add-{}-removal-src", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("M.gguf");
    write(&file, b"keep me");

    store.add(&file, Some("first"), &mut noop()).await.unwrap();
    store.add(&file, Some("second"), &mut noop()).await.unwrap();
    let sha = {
        use sha2::{Digest, Sha256};
        Sha256::digest(b"keep me")
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect::<String>()
    };
    let blob = store.blob_path(&sha);

    // Removing one model keeps the blob for the other...
    store.remove(&ModelRef::LocalName("first".into())).unwrap();
    assert!(blob.exists());
    assert!(
        store
            .get(&ModelRef::LocalName("first".into()))
            .unwrap()
            .is_none()
    );
    // ...and the source file survives every removal and the final gc.
    store.remove(&ModelRef::LocalName("second".into())).unwrap();
    assert!(!blob.exists(), "gc freed the last reference");
    assert_eq!(std::fs::read(&file).unwrap(), b"keep me");
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn split_set_imported_in_order_from_any_shard() {
    let store = tmp_store("split");
    let dir = std::env::temp_dir().join(format!("aie-add-{}-split-src", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write(&dir.join("M-BF16-00001-of-00002.gguf"), &[1u8; 300]);
    write(&dir.join("M-BF16-00002-of-00002.gguf"), &[2u8; 200]);

    // Any shard discovers the whole set, in numeric order.
    let m = store
        .add(&dir.join("M-BF16-00002-of-00002.gguf"), None, &mut noop())
        .await
        .unwrap();
    assert_eq!(m.manifest.name, "M-BF16");
    assert!(m.path.ends_with("M-BF16-00001-of-00002.gguf"));
    assert_eq!(
        m.manifest
            .files
            .iter()
            .map(|f| f.path.as_str())
            .collect::<Vec<_>>(),
        vec!["M-BF16-00001-of-00002.gguf", "M-BF16-00002-of-00002.gguf"]
    );
    assert_eq!(m.manifest.size(), 500);
    let sibling = m.path.with_file_name("M-BF16-00002-of-00002.gguf");
    assert_eq!(std::fs::read(sibling).unwrap(), vec![2u8; 200]);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn missing_shard_is_an_error() {
    let store = tmp_store("missing-shard");
    let dir = std::env::temp_dir().join(format!("aie-add-{}-missing-src", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write(&dir.join("M-00002-of-00002.gguf"), b"only the second shard");

    let e = store
        .add(&dir.join("M-00002-of-00002.gguf"), None, &mut noop())
        .await;
    let msg = e.unwrap_err().to_string();
    assert!(msg.contains("M-00001-of-00002.gguf"), "{msg}");
    assert_eq!(store.list().unwrap().len(), 0);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn missing_file_and_unsafe_names() {
    let store = tmp_store("bad-input");
    let dir = std::env::temp_dir().join(format!("aie-add-{}-bad-src", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("M.gguf");
    write(&file, b"x");

    assert!(
        store
            .add(&dir.join("nope.gguf"), None, &mut noop())
            .await
            .is_err()
    );
    for bad in ["", "a/b", "a:b", ".", ".."] {
        assert!(
            store.add(&file, Some(bad), &mut noop()).await.is_err(),
            "name {bad:?} should be rejected"
        );
    }
    assert_eq!(store.list().unwrap().len(), 0);
    std::fs::remove_dir_all(&dir).ok();
}
