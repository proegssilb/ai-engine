//! `prepare`'s resizing against transformers, on the files
//! `tools/goldens/dump_image_goldens.py` writes.

use aie_image::{Params, prepare, smart_resize};
use std::path::PathBuf;

fn data(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

#[test]
fn smart_resize_matches_transformers() {
    let table = std::fs::read_to_string(data("smart_resize.txt")).unwrap();
    assert!(table.lines().count() > 500);
    for line in table.lines() {
        let n: Vec<usize> = line.split(' ').map(|v| v.parse().unwrap()).collect();
        let got = smart_resize(n[0], n[1], n[2], n[3], n[4]).unwrap();
        assert_eq!(got, (n[5], n[6]), "{line}");
    }
}

#[test]
fn resizing_matches_transformers() {
    for (name, min_pixels, max_pixels) in [
        ("down", 512, 1024),
        ("up", 4096, 8192),
        ("noise", 512, 3072),
    ] {
        let source = std::fs::read(data(&format!("source-{name}.png"))).unwrap();
        let want = image::open(data(&format!("resized-{name}.png")))
            .unwrap()
            .into_rgb8();
        let (width, height) = (want.width() as usize, want.height() as usize);
        let params = Params {
            patch: 4,
            merge: 2,
            min_pixels,
            max_pixels,
            mean: [0.5; 3],
            std: [0.5; 3],
        };
        let got = prepare(&source, &params).unwrap();
        assert_eq!((got.width, got.height), (width, height), "{name}");
        let diffs: Vec<u8> = got
            .rgb
            .iter()
            .zip(want.as_raw())
            .map(|(a, b)| a.abs_diff(*b))
            .collect();
        let worst = *diffs.iter().max().unwrap();
        let differing = diffs.iter().filter(|&&d| d != 0).count();
        println!(
            "{name}: largest difference {worst}, {differing} of {} values differ",
            diffs.len()
        );
        assert!(worst <= 1, "{name}: off by {worst}");
    }
}
