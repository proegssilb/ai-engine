//! Imports of local GGUF files with `add`.

#![forbid(unsafe_code)]

use aie_store::Store;
use std::os::unix::fs::MetadataExt;

fn tmp_store(name: &str) -> Store {
    let d = std::env::temp_dir().join(format!("aie-add-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    Store::open(d).unwrap()
}

fn tmp_dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("aie-add-{}-{name}-src", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn sha256(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(b)
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

#[tokio::test]
async fn default_and_custom_names() {
    let store = tmp_store("names");
    let dir = tmp_dir("names");
    let file = dir.join("M-Q4_K_M.gguf");
    std::fs::write(&file, b"model content").unwrap();

    // Default name: the file name without `.gguf` (and any split suffix).
    let m = store.add(&file, None).await.unwrap();
    assert_eq!(m.manifest.name, "M-Q4_K_M");
    assert!(
        m.path
            .starts_with(store.root().join("models/local/M-Q4_K_M"))
    );
    assert_eq!(std::fs::read(&m.path).unwrap(), b"model content");
    assert!(store.get_local("M-Q4_K_M").unwrap().is_some());
    assert!(store.get_local("nope").unwrap().is_none());
    assert_eq!(store.list().unwrap().len(), 1);

    // A custom name, and a split suffix removed from the default.
    let m = store.add(&file, Some("renamed")).await.unwrap();
    assert_eq!(m.manifest.name, "renamed");
    assert_eq!(store.list().unwrap().len(), 2);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn same_filesystem_hard_links_and_blob_reuse() {
    let store = tmp_store("hardlink");
    let dir = tmp_dir("hardlink");
    let file = dir.join("M.gguf");
    let content: Vec<u8> = (0..50_000u32).map(|i| (i % 251) as u8).collect();
    std::fs::write(&file, &content).unwrap();

    store.add(&file, None).await.unwrap();
    let blob = store.blob_path(&sha256(&content));
    assert_eq!(
        std::fs::metadata(&blob).unwrap().ino(),
        std::fs::metadata(&file).unwrap().ino(),
        "the blob is a hard link to the source"
    );

    // Re-importing the same content under another name reuses the blob.
    store.add(&file, Some("again")).await.unwrap();
    assert_eq!(store.list().unwrap().len(), 2);
    assert_eq!(std::fs::metadata(&blob).unwrap().nlink(), 2);

    // Removal gc's the blob once no manifest references it; the source stays.
    store.remove_local("again").unwrap();
    assert!(blob.exists(), "the other model still uses it");
    store.remove_local("M").unwrap();
    assert!(!blob.exists(), "gc freed the last reference");
    assert_eq!(std::fs::read(&file).unwrap(), content);
    assert!(store.remove_local("M").is_err(), "nothing left to remove");
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn split_set_imported_in_order_from_any_shard() {
    let store = tmp_store("split");
    let dir = tmp_dir("split");
    std::fs::write(dir.join("M-BF16-00001-of-00002.gguf"), [1u8; 300]).unwrap();
    std::fs::write(dir.join("M-BF16-00002-of-00002.gguf"), [2u8; 200]).unwrap();

    // Any shard discovers the whole set, in numeric order, under the
    // original file names llama.cpp needs.
    let m = store
        .add(&dir.join("M-BF16-00002-of-00002.gguf"), None)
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
    assert_eq!(
        m.manifest.files.iter().map(|f| f.size).collect::<Vec<_>>(),
        vec![300, 200]
    );
    assert_eq!(m.manifest.size(), 500);
    assert_eq!(
        std::fs::read(m.path.with_file_name("M-BF16-00002-of-00002.gguf")).unwrap(),
        vec![2u8; 200]
    );

    // The store's copies outlive the user's files.
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(std::fs::read(&m.path).unwrap(), vec![1u8; 300]);
    assert_eq!(
        std::fs::read(m.path.with_file_name("M-BF16-00002-of-00002.gguf")).unwrap(),
        vec![2u8; 200]
    );
}

#[tokio::test]
async fn missing_shard_is_an_error() {
    let store = tmp_store("missing-shard");
    let dir = tmp_dir("missing-shard");
    std::fs::write(dir.join("M-00002-of-00002.gguf"), b"only the second shard").unwrap();

    let e = store
        .add(&dir.join("M-00002-of-00002.gguf"), None)
        .await
        .unwrap_err();
    assert!(e.to_string().contains("M-00001-of-00002.gguf"), "{e}");
    assert_eq!(store.list().unwrap().len(), 0);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn bad_names_and_non_gguf_paths() {
    let store = tmp_store("bad-input");
    let dir = tmp_dir("bad-input");
    let file = dir.join("M.gguf");
    std::fs::write(&file, b"x").unwrap();
    std::fs::write(dir.join("notes.txt"), b"x").unwrap();

    assert!(store.add(&dir.join("nope.gguf"), None).await.is_err());
    for bad in ["", "a/b", "a:b", ".", "..", "a b"] {
        assert!(
            store.add(&file, Some(bad)).await.is_err(),
            "name {bad:?} should be rejected"
        );
    }
    // A non-GGUF path is refused, whatever the name.
    assert!(store.add(&dir.join("notes.txt"), Some("ok")).await.is_err());
    assert_eq!(store.list().unwrap().len(), 0);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn duplicate_name_is_refused() {
    let store = tmp_store("duplicate");
    let dir = tmp_dir("duplicate");
    let file = dir.join("M.gguf");
    std::fs::write(&file, b"one").unwrap();

    store.add(&file, Some("twin")).await.unwrap();
    std::fs::write(&file, b"two").unwrap();
    let e = store.add(&file, Some("twin")).await.unwrap_err();
    assert!(e.to_string().contains("twin"), "{e}");
    assert_eq!(store.list().unwrap().len(), 1);
    // After removal the name is free again.
    store.remove_local("twin").unwrap();
    store.add(&file, Some("twin")).await.unwrap();
    assert_eq!(store.list().unwrap().len(), 1);
    std::fs::remove_dir_all(&dir).ok();
}
