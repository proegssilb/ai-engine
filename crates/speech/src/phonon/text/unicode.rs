//! The general categories and decompositions that `std` does not give.

use icu_normalizer::DecomposingNormalizerBorrowed;
use icu_properties::CodePointMapData;
use icu_properties::props::{GeneralCategory, GeneralCategoryGroup};

fn category(c: char) -> GeneralCategory {
    CodePointMapData::<GeneralCategory>::new().get(c)
}

pub(super) fn is_letter(c: char) -> bool {
    GeneralCategoryGroup::Letter.contains(category(c))
}

/// `c` in compatibility decomposition, without its non-spacing marks.
pub(super) fn unmarked(c: char) -> String {
    let mut buf = [0; 4];
    DecomposingNormalizerBorrowed::new_nfkd()
        .normalize(c.encode_utf8(&mut buf))
        .chars()
        .filter(|&c| category(c) != GeneralCategory::NonspacingMark)
        .collect()
}

/// A voice's name as it is compared: in any case, with or without accents.
pub(crate) fn fold_name(name: &str) -> String {
    DecomposingNormalizerBorrowed::new_nfd()
        .normalize(name)
        .chars()
        .filter(|&c| category(c) != GeneralCategory::NonspacingMark)
        .flat_map(char::to_lowercase)
        .collect()
}
