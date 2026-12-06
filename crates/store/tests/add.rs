//! Adds of local GGUF files into a store: single files, split sets, names.

#![forbid(unsafe_code)]

use aie_store::{Error, ModelRef, Progress, Store};
use std::path::{Path, PathBuf};

fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("aie-add-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn tmp_store(name: &str) -> Store {
    let d = std::env::temp_dir().join(format!("aie-add-store-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    Store::open(d).unwrap()
}

fn noop() -> impl FnMut(Progress) + Send {
    |_| {}
}

fn ino(p: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(p).unwrap().ino()
}

#[tokio::test]
async fn adds_a_local_gguf_hard_linked_and_found_by_name() {
    let data = vec![9u8; 4096];
    let src = tmp_dir("single").join("M-Q4_K_M.gguf");
    std::fs::write(&src, &data).unwrap();
    let store = tmp_store("single");

    let model = store.add(&src, None, &mut noop()).await.unwrap();
    // the default name is the file's stem without .gguf
    assert_eq!(model.manifest.name, "M-Q4_K_M");
    assert_eq!(
        std::fs::read(&model.path).unwrap(),
        data,
        "symlink resolves to the blob"
    );
    assert_eq!(
        ino(&model.path),
        ino(&src),
        "the blob is hard-linked to the original"
    );
    assert!(
        store
            .get(&ModelRef::LocalName("M-Q4_K_M".into()))
            .unwrap()
            .is_some()
    );
    assert_eq!(store.list().unwrap().len(), 1);

    // re-adding under another name: one blob, two names
    let other = store.add(&src, Some("renamed"), &mut noop()).await.unwrap();
    assert_eq!(other.manifest.name, "renamed");
    assert_eq!(store.list().unwrap().len(), 2);

    // removing one model frees nothing: the blob is shared with the other name
    assert_eq!(
        store
            .remove(&ModelRef::LocalName("renamed".into()))
            .unwrap(),
        0
    );
    assert!(
        store
            .get(&ModelRef::LocalName("M-Q4_K_M".into()))
            .unwrap()
            .is_some(),
        "the other name still resolves"
    );
    assert_eq!(store.list().unwrap().len(), 1);
    // removing the last name that needs the blob frees it
    assert_eq!(
        store
            .remove(&ModelRef::LocalName("M-Q4_K_M".into()))
            .unwrap(),
        4096
    );
    assert!(store.list().unwrap().is_empty());
    assert!(src.exists(), "the original file is left alone");
}

#[tokio::test]
async fn adds_a_split_set_in_order() {
    let (a, b) = (vec![1u8; 700], vec![2u8; 300]);
    let dir = tmp_dir("split");
    // written out of order, like a download that finished backwards
    std::fs::write(dir.join("M-BF16-00002-of-00002.gguf"), &b).unwrap();
    std::fs::write(dir.join("M-BF16-00001-of-00002.gguf"), &a).unwrap();
    let store = tmp_store("split");

    // naming any part imports the whole set, first part first
    let model = store
        .add(&dir.join("M-BF16-00002-of-00002.gguf"), None, &mut noop())
        .await
        .unwrap();
    assert!(model.path.ends_with("M-BF16-00001-of-00002.gguf"));
    assert_eq!(model.manifest.files.len(), 2);
    assert_eq!(model.manifest.size(), 1000);
    let sibling = model.path.with_file_name("M-BF16-00002-of-00002.gguf");
    assert_eq!(std::fs::read(sibling).unwrap(), b);

    // a set missing a part is refused, naming what's missing
    std::fs::remove_file(dir.join("M-BF16-00002-of-00002.gguf")).unwrap();
    let err = store
        .add(&dir.join("M-BF16-00001-of-00002.gguf"), None, &mut noop())
        .await
        .unwrap_err();
    assert!(
        matches!(err, Error::NotFound(ref p) if p.ends_with("M-BF16-00002-of-00002.gguf")),
        "{err}"
    );
}

#[tokio::test]
async fn rejects_a_missing_file_and_a_name_that_couldnt_be_a_reference() {
    let store = tmp_store("refused");
    let missing = tmp_dir("missing").join("gone.gguf");
    assert!(matches!(
        store.add(&missing, None, &mut noop()).await,
        Err(Error::NotFound(_))
    ));
    let src = tmp_dir("bad-name").join("M-Q4_K_M.gguf");
    std::fs::write(&src, vec![0u8; 8]).unwrap();
    for bad in ["a/b", "a:b"] {
        assert!(
            store.add(&src, Some(bad), &mut noop()).await.is_err(),
            "{bad:?} was accepted"
        );
    }
    assert!(store.list().unwrap().is_empty());
}
