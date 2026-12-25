//! A cap on thinking: count the tokens of the reply's `<think>` block and,
//! at the budget, write its end for the model.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use aie_backend::{Constraint, Token};

use crate::tokens::{Start, Vocab, reasoning_end, reasoning_start};

/// What the model is made to think last, before `</think>`. Without it, the
/// thinking stops in the middle of a thought, and the model may take that
/// for its answer. The words are those Qwen gives for its own models.
const WRAP_UP: &str = "Considering the limited time by the user, I have to give the solution \
     based on the thinking directly now.";

/// The tokens that end a model's reasoning: a newline, [`WRAP_UP`], then
/// `</think>`, on a line of its own if that is how the model writes it.
pub struct ThinkClose {
    tokens: Vec<Token>,
    /// Where in them the sentence starts, after the newline.
    sentence: usize,
    /// Where the tag starts.
    tag: usize,
}

impl ThinkClose {
    /// `own_line`: the model's template puts a newline before the tag. A model
    /// that never saw one there may lose its way. `tokenize` reads text as the model would write it. The tag is the
    /// model's special token where it has one. `None` if any part gives
    /// no tokens.
    pub fn new(
        vocab: &Vocab,
        own_line: bool,
        tokenize: impl Fn(&str) -> Option<Vec<Token>>,
    ) -> Option<ThinkClose> {
        let part = |text| tokenize(text).filter(|t| !t.is_empty());
        let mut tokens = part("\n")?;
        let sentence = tokens.len();
        tokens.extend(part(WRAP_UP)?);
        if own_line {
            tokens.extend(part("\n")?);
        }
        let tag = tokens.len();
        match vocab.think_close() {
            Some(t) => tokens.push(t),
            None => tokens.extend(part("</think>")?),
        }
        Some(ThinkClose {
            tokens,
            sentence,
            tag,
        })
    }

    /// The most tokens it takes.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// The most tokens past the budget that may finish a character.
const FINISH_CHAR: usize = 3;

#[derive(Clone, Copy, Debug)]
enum Phase {
    /// The model may still open `<think>` itself.
    Before,
    Thinking,
    /// The budget is spent: the next token to write.
    Closing(usize),
    /// The reasoning is over, or there is none: nothing left to do.
    After,
}

/// One generation's thinking budget, around the constraint that holds its
/// answer, if any. That one sees every token, the forced ones too.
pub struct ThinkingBudget {
    vocab: Arc<Vocab>,
    close: Arc<ThinkClose>,
    inner: Option<Box<dyn Constraint>>,
    budget: usize,
    /// Tokens of reasoning so far.
    used: usize,
    phase: Phase,
    /// The end of the text so far, to find a tag across tokens.
    tail: Vec<u8>,
    /// Whether the answer began, so `<think>` is only text now.
    begun: bool,
    /// See [`ThinkingBudget::forced`].
    forced: Arc<AtomicBool>,
}

impl ThinkingBudget {
    pub fn new(
        vocab: Arc<Vocab>,
        close: Arc<ThinkClose>,
        inner: Option<Box<dyn Constraint>>,
        start: Start,
        budget: u32,
    ) -> ThinkingBudget {
        let mut b = ThinkingBudget {
            vocab,
            close,
            inner,
            budget: budget as usize,
            used: 0,
            phase: match start {
                Start::Reasoning => Phase::Thinking,
                Start::Answer { may_think: true } => Phase::Before,
                Start::Answer { may_think: false } => Phase::After,
            },
            tail: Vec::new(),
            begun: false,
            forced: Arc::default(),
        };
        b.check();
        b
    }

    /// Whether the last token accepted was written for the model, for whoever
    /// reads the output token by token: it isn't the model's own text.
    pub fn forced(&self) -> Arc<AtomicBool> {
        self.forced.clone()
    }

    /// Start closing once the budget is spent.
    fn check(&mut self) {
        if !matches!(self.phase, Phase::Thinking) || self.used < self.budget {
            return;
        }
        if self.used < self.budget.saturating_add(FINISH_CHAR) && cut_off(&self.tail) {
            return;
        }
        self.phase = Phase::Closing(match self.tail.last() {
            // nothing was thought: nothing to wrap up
            None => self.close.tag,
            Some(b'\n') => self.close.sentence,
            Some(_) => 0,
        });
    }

    /// One token of reasoning.
    fn think(&mut self, bytes: &[u8]) {
        if reasoning_end(&mut self.tail, bytes).is_some() {
            self.phase = Phase::After;
            return;
        }
        self.used += 1;
        self.check();
    }

    fn follow(&mut self, token: Token) {
        let vocab = self.vocab.clone();
        let Some(bytes) = vocab.bytes(token) else {
            return;
        };
        match self.phase {
            Phase::Before => {
                self.tail.extend_from_slice(bytes);
                if let Some(rest) = reasoning_start(&self.tail, &mut self.begun) {
                    let rest = rest.to_vec();
                    self.tail.clear();
                    self.phase = Phase::Thinking;
                    if rest.is_empty() {
                        self.check();
                    } else {
                        self.think(&rest);
                    }
                } else if self.begun {
                    self.phase = Phase::After;
                } else {
                    // whitespace before `<think>` doesn't matter
                    let space = self.tail.len() - self.tail.trim_ascii_start().len();
                    self.tail.drain(..space);
                }
            }
            Phase::Thinking => self.think(bytes),
            Phase::Closing(next) => {
                if self.close.tokens.get(next) == Some(&token) {
                    self.phase = if next + 1 == self.close.tokens.len() {
                        Phase::After
                    } else {
                        Phase::Closing(next + 1)
                    };
                }
            }
            Phase::After => {}
        }
    }
}

/// Whether `text` ends part of the way through a UTF-8 character.
fn cut_off(text: &[u8]) -> bool {
    // the last byte that starts a character
    let Some(at) = text.iter().rposition(|&b| b & 0xc0 != 0x80) else {
        return false;
    };
    std::str::from_utf8(&text[at..]).is_err_and(|e| e.error_len().is_none())
}

impl Constraint for ThinkingBudget {
    fn active(&self) -> bool {
        matches!(self.phase, Phase::Closing(_)) || self.inner.as_ref().is_some_and(|c| c.active())
    }

    fn finished(&self) -> bool {
        !matches!(self.phase, Phase::Closing(_))
            && self.inner.as_ref().is_some_and(|c| c.finished())
    }

    fn allows(&mut self, token: Token) -> bool {
        match self.phase {
            Phase::Closing(next) => self.close.tokens.get(next) == Some(&token),
            _ => self.inner.as_mut().is_none_or(|c| c.allows(token)),
        }
    }

    fn allowed(&mut self) -> Vec<Token> {
        match self.phase {
            Phase::Closing(next) => self.close.tokens.get(next).copied().into_iter().collect(),
            _ => match &mut self.inner {
                Some(c) => c.allowed(),
                None => (0..self.vocab.len() as Token).collect(),
            },
        }
    }

    fn accept(&mut self, token: Token) {
        let forced = matches!(self.phase, Phase::Closing(_));
        self.forced.store(forced, Ordering::Relaxed);
        self.follow(token);
        if let Some(c) = &mut self.inner {
            c.accept(token);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{CallSyntax, Schema, TokenConstraint, Tool};

    const EOS: Token = 0;

    /// What is written at the budget, after thinking that ends in no newline.
    /// (`Model::new` has the tag on its own line when `special`.)
    fn ending(own_line: bool) -> Vec<u8> {
        let newline = if own_line { "\n" } else { "" };
        format!("\n{WRAP_UP}{newline}</think>").into_bytes()
    }

    /// A model of EOS, every byte, and the think tags as one token each when
    /// `special`.
    struct Model {
        pieces: Vec<Vec<u8>>,
        vocab: Arc<Vocab>,
        close: Arc<ThinkClose>,
    }

    impl Model {
        fn new(special: bool) -> Model {
            let mut pieces = vec![b"<eos>".to_vec()];
            pieces.extend((0..=255u8).map(|b| vec![b]));
            if special {
                pieces.push(b"<think>".to_vec());
                pieces.push(b"</think>".to_vec());
            }
            let vocab = Arc::new(Vocab::new(
                pieces.len(),
                |t, _| pieces[t as usize].clone(),
                |t| t == EOS,
            ));
            let close =
                ThinkClose::new(&vocab, special, |s| Some(s.bytes().map(byte).collect())).unwrap();
            Model {
                pieces,
                vocab,
                close: Arc::new(close),
            }
        }

        fn token(&self, piece: &str) -> Token {
            let at = self.pieces.iter().position(|p| p == piece.as_bytes());
            at.unwrap() as Token
        }

        fn budget(
            &self,
            inner: Option<Box<dyn Constraint>>,
            start: Start,
            n: u32,
        ) -> ThinkingBudget {
            ThinkingBudget::new(self.vocab.clone(), self.close.clone(), inner, start, n)
        }

        /// What the model is made to write, from here.
        fn forced(&self, c: &mut ThinkingBudget) -> Vec<u8> {
            let mut out = Vec::new();
            while matches!(c.phase, Phase::Closing(_)) {
                assert!(c.active() && !c.finished());
                let next = c.allowed();
                assert_eq!(next.len(), 1);
                assert!(c.allows(next[0]) && !c.allows(EOS));
                out.extend_from_slice(&self.pieces[next[0] as usize]);
                c.accept(next[0]);
            }
            out
        }

        /// The model writes `text`, byte by byte, never made to do otherwise.
        fn write(&self, c: &mut ThinkingBudget, text: &[u8]) {
            for &b in text {
                assert!(!matches!(c.phase, Phase::Closing(_)), "closing early");
                assert!(!c.active() || c.allows(byte(b)), "{:?} refused", b as char);
                c.accept(byte(b));
            }
        }

        /// The model writes a whole answer the constraint holds it to.
        fn answer(&self, c: &mut ThinkingBudget, text: &str) {
            self.write(c, text.as_bytes());
        }
    }

    fn byte(b: u8) -> Token {
        Token::from(b) + 1
    }

    fn closed(c: &ThinkingBudget) -> bool {
        matches!(c.phase, Phase::After)
    }

    #[test]
    fn closes_at_exactly_the_budget() {
        for special in [true, false] {
            let m = Model::new(special);
            let mut c = m.budget(None, Start::Reasoning, 3);
            let written_for_it = c.forced();
            m.write(&mut c, b"ab");
            assert!(!c.active() && !closed(&c));
            m.write(&mut c, b"c");
            assert!(!written_for_it.load(Ordering::Relaxed));
            assert_eq!(m.forced(&mut c), ending(special));
            assert!(written_for_it.load(Ordering::Relaxed));
            // nothing is held after it
            assert!(closed(&c) && !c.active() && !c.finished());
            m.write(&mut c, b"a long answer, as long as it likes");
            assert!(!written_for_it.load(Ordering::Relaxed));
            assert!(c.allows(EOS));
        }
    }

    #[test]
    fn no_newline_after_a_newline_or_nothing() {
        let m = Model::new(true);
        let mut c = m.budget(None, Start::Reasoning, 2);
        m.write(&mut c, b"a\n");
        assert_eq!(m.forced(&mut c), &ending(true)[1..]);
        // a budget of 0 closes at once, with no thought to wrap up
        let mut c = m.budget(None, Start::Reasoning, 0);
        assert_eq!(m.forced(&mut c), b"</think>");
        assert!(closed(&c));
    }

    #[test]
    fn a_model_that_closes_in_time_is_left_alone() {
        let m = Model::new(true);
        let tag = m.token("</think>");
        // at budget - 1, and as the token that would reach the budget
        for n in [3, 2] {
            let mut c = m.budget(None, Start::Reasoning, n);
            m.write(&mut c, b"a");
            c.accept(tag);
            assert!(closed(&c) && !c.active(), "{n}");
        }
        // at the budget it can't any more: the tag is written for it
        let mut c = m.budget(None, Start::Reasoning, 2);
        m.write(&mut c, b"ab");
        assert!(c.allows(byte(b'\n')) && !c.allows(tag));
        assert_eq!(m.forced(&mut c), ending(true));
        // split over tokens, the last of which closes
        let mut c = m.budget(None, Start::Reasoning, 9);
        m.write(&mut c, b"a</think>");
        assert!(closed(&c));
    }

    #[test]
    fn a_tag_half_written_gets_one_whole_tag() {
        for special in [true, false] {
            let m = Model::new(special);
            for half in ["<", "</thi", "</think"] {
                let mut c = m.budget(None, Start::Reasoning, half.len() as u32);
                m.write(&mut c, half.as_bytes());
                let mut text = half.as_bytes().to_vec();
                text.extend(m.forced(&mut c));
                let text = String::from_utf8(text).unwrap();
                assert_eq!(text.matches("</think>").count(), 1, "{text}");
                assert!(text.ends_with("</think>") && closed(&c));
            }
        }
    }

    #[test]
    fn the_model_may_open_the_block_itself() {
        let m = Model::new(true);
        let may = Start::Answer { may_think: true };
        // as one token or several, after any whitespace
        let mut c = m.budget(None, may, 2);
        m.write(&mut c, b"\n\n");
        c.accept(m.token("<think>"));
        m.write(&mut c, b"ab");
        assert_eq!(m.forced(&mut c), ending(true));
        let mut c = m.budget(None, may, 2);
        m.write(&mut c, b" <think>ab");
        assert_eq!(m.forced(&mut c), ending(true));
        let mut c = m.budget(None, may, 0);
        c.accept(m.token("<think>"));
        assert_eq!(m.forced(&mut c), b"</think>");
        // the answer came first: the tag is only text
        let mut c = m.budget(None, may, 2);
        m.write(&mut c, b"a <think> tag, and more");
        assert!(closed(&c));
        // switched off
        let mut c = m.budget(None, Start::Answer { may_think: false }, 0);
        assert!(!c.active());
        m.write(&mut c, b"<think>abc");
        assert!(closed(&c));
    }

    #[test]
    fn a_character_is_finished_first_but_not_for_ever() {
        let m = Model::new(true);
        let emoji = "\u{1f600}".as_bytes();
        let mut c = m.budget(None, Start::Reasoning, 1);
        m.write(&mut c, emoji);
        assert_eq!(m.forced(&mut c), ending(true));
        // bytes that never make a character: three more and no further
        let mut c = m.budget(None, Start::Reasoning, 1);
        m.write(&mut c, &[0xf0]);
        m.write(&mut c, &[0x9f, 0x98]);
        assert!(!matches!(c.phase, Phase::Closing(_)));
        let mut c = m.budget(None, Start::Reasoning, 0);
        assert_eq!(m.forced(&mut c), b"</think>");
        let mut c = m.budget(None, Start::Reasoning, 1);
        m.write(&mut c, &[0xf0, 0xf0, 0xf0, 0xf0]);
        assert!(matches!(c.phase, Phase::Closing(_)));
    }

    fn weather() -> Schema {
        let parameters = json!({ "type": "object", "additionalProperties": false,
            "properties": { "city": { "type": "string" } }, "required": ["city"] });
        let tool = Tool {
            name: "f",
            parameters: &parameters,
            strict: true,
        };
        Schema::tool_calls(CallSyntax::Json, &[tool], false).unwrap()
    }

    #[test]
    fn the_answers_constraint_goes_on_after_the_close() {
        let call =
            "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>";
        for special in [true, false] {
            let m = Model::new(special);
            let after = |inner: TokenConstraint| {
                let mut c = m.budget(Some(Box::new(inner)), Start::Reasoning, 2);
                m.write(&mut c, b"hm");
                assert_eq!(m.forced(&mut c), ending(special));
                c
            };
            // a JSON schema
            let schema = Schema::json_object();
            let json = TokenConstraint::new(m.vocab.clone(), schema, Start::Reasoning, false);
            let mut c = after(json);
            assert!(c.active() && !c.allows(byte(b'x')) && !c.allows(EOS));
            m.answer(&mut c, "{\"ok\": true}");
            assert!(c.finished());
            // a forced call
            let forced = TokenConstraint::tool_calls(m.vocab.clone(), weather(), Start::Reasoning);
            let mut c = after(forced);
            assert!(c.active() && !c.allows(byte(b'x')));
            m.answer(&mut c, call);
            assert!(c.finished());
            // the model's own strict call, after free text
            let strict =
                TokenConstraint::strict_calls(m.vocab.clone(), weather(), Start::Reasoning);
            let mut c = after(strict);
            m.answer(&mut c, "Here: <tool_call>\n{\"name\": ");
            assert!(c.active() && !c.allows(byte(b'x')));
            m.answer(
                &mut c,
                "\"f\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call> ok",
            );
            assert!(c.allows(EOS) && !c.finished());
        }
    }
}
