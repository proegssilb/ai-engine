//! Cutting a long text into parts the model can speak: groups of whole
//! sentences, each generated on its own.

/// The most characters of a part: about 16 s of speech.
pub(super) const PART_CHARS: usize = 240;

const SENTENCE: [char; 7] = ['.', '!', '?', '…', '。', '！', '？'];
const CLAUSE: [char; 7] = [',', ';', ':', '—', '，', '；', '：'];

/// Where `text` can be cut after the characters of `marks`, with what closes
/// them. A Latin mark ends nothing unless a space follows ("3.5").
fn cut<'a>(text: &'a str, marks: &[char]) -> Vec<&'a str> {
    let mut out = Vec::new();
    let mut from = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let mut end = at + c.len_utf8();
        if c != '\n' {
            if !marks.contains(&c) {
                continue;
            }
            while let Some(&(at, next)) = chars.peek() {
                if !marks.contains(&next) && !"\"')]}”’»".contains(next) {
                    break;
                }
                end = at + next.len_utf8();
                chars.next();
            }
            if c.is_ascii() && chars.peek().is_some_and(|(_, n)| !n.is_whitespace()) {
                continue;
            }
        }
        out.push(&text[from..end]);
        from = end;
    }
    out.push(&text[from..]);
    out
}

/// Pieces of at most [`PART_CHARS`] characters: a sentence, or what a long
/// one is cut into at clauses, then spaces, then anywhere.
fn pieces<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    for sentence in cut(text, &SENTENCE) {
        if sentence.chars().count() <= PART_CHARS {
            out.push(sentence);
            continue;
        }
        for clause in cut(sentence, &CLAUSE) {
            let mut rest = clause;
            while let Some((end, _)) = rest.char_indices().nth(PART_CHARS) {
                let at = rest[..end]
                    .rfind(char::is_whitespace)
                    .filter(|&at| at > 0)
                    .unwrap_or(end);
                out.push(&rest[..at]);
                rest = &rest[at..];
            }
            out.push(rest);
        }
    }
}

/// The parts of `text`; none if there is nothing in it to say.
pub(super) fn parts(text: &str) -> Vec<String> {
    let mut all = Vec::new();
    pieces(text, &mut all);
    let mut parts: Vec<String> = Vec::new();
    let mut length = 0;
    let mut part = String::new();
    for piece in all {
        let n = piece.chars().count();
        if length + n > PART_CHARS && !part.is_empty() {
            parts.push(std::mem::take(&mut part));
            length = 0;
        }
        part.push_str(piece);
        length += n;
    }
    parts.push(part);
    parts
        .iter()
        .map(|p| p.trim())
        .filter(|p| p.chars().any(char::is_alphanumeric))
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_are_whole_sentences() {
        assert_eq!(
            parts(" Hi there. <laugh> Bye! "),
            ["Hi there. <laugh> Bye!"]
        );
        assert!(parts(" \n ... ?! ").is_empty());
        let sentence = "It costs 3.5 euros, \"really.\" ";
        let got = parts(&sentence.repeat(20));
        assert!(got.len() > 1);
        for part in &got {
            assert!(part.chars().count() <= PART_CHARS, "{part}");
            assert!(part.starts_with("It costs") && part.ends_with("\"really.\""));
        }
        assert_eq!(got.join(" "), sentence.repeat(20).trim());
    }

    #[test]
    fn a_long_sentence_is_cut_at_clauses_then_spaces() {
        for text in ["word, ".repeat(100), "word ".repeat(100), "é".repeat(1000)] {
            let got = parts(&text);
            assert!(got.iter().all(|p| p.chars().count() <= PART_CHARS));
            let kept = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
            assert_eq!(kept(&got.concat()), kept(&text));
        }
    }
}
