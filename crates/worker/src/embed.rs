//! The `Embed` call, for embedding models on the candle engine.
//!
//! Every input is tokenized and checked first. They are then computed in
//! groups (see [`aie_candle::Model::embed_groups`]), one group at a time
//! over all requests, which take turns: a huge request holds up no other
//! for longer than one group. A client that hangs up stops its request.

use crate::{InFlight, Loaded, RESTARTS, Serving, exit_soon};
use aie_backend::Token;
use aie_proto::worker::{self as pb, embed_input::Input};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use tokio::sync::{Semaphore, mpsc};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Response, Status};

/// How an embedding model is served.
pub(crate) struct Embedder {
    model: Arc<aie_candle::Model>,
    /// The model's name, for errors.
    name: String,
    /// The most tokens of one input.
    n_ctx: u32,
    /// The EOS the tokenizer puts at the end of a text, if the file asks
    /// for one: a text cut to fit keeps it.
    eos: Option<Token>,
    /// Whose group is computed now; the others wait in order.
    pub(crate) turn: Arc<Semaphore>,
    /// A kernel panicked: nothing more can be computed in this process.
    failed: AtomicBool,
}

/// Sets the flag if it is dropped by a panic.
pub(crate) struct FailOnPanic<'a>(pub(crate) &'a AtomicBool);

impl Drop for FailOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::SeqCst);
        }
    }
}

impl Embedder {
    pub(crate) fn new(
        model: Arc<aie_candle::Model>,
        name: String,
        n_ctx: u32,
        header: &aie_gguf::Gguf,
    ) -> Embedder {
        let adds_eos = matches!(
            header.get("tokenizer.ggml.add_eos_token"),
            Some(aie_gguf::Value::Bool(true))
        );
        let eos = header
            .get_u64("tokenizer.ggml.eos_token_id")
            .and_then(|id| Token::try_from(id).ok())
            .filter(|_| adds_eos);
        Embedder {
            model,
            name,
            n_ctx,
            eos,
            turn: Arc::new(Semaphore::new(1)),
            failed: AtomicBool::new(false),
        }
    }

    /// After a panic, the error for every other request, which the daemon
    /// takes to a fresh worker (as `serve_batched` does for a dead engine).
    fn check_alive(&self) -> Result<(), Status> {
        if self.failed.load(Ordering::SeqCst) {
            return Err(Status::internal(format!(
                "an earlier embedding panicked{RESTARTS}"
            )));
        }
        Ok(())
    }

    /// Why nothing can be generated with this model.
    pub(crate) fn cannot_generate(&self) -> Status {
        Status::invalid_argument(format!(
            "{} is an embedding model: it can't generate text",
            self.name
        ))
    }

    /// Every input's tokens, at most `n_ctx` of them each.
    fn tokens(
        &self,
        inputs: Vec<pb::EmbedInput>,
        truncate: bool,
    ) -> Result<Vec<Vec<Token>>, Status> {
        let n_vocab = self.model.tokenizer().n_vocab();
        let n_ctx = self.n_ctx as usize;
        inputs
            .into_iter()
            .enumerate()
            .map(|(i, input)| {
                let (mut tokens, eos) = match input.input {
                    Some(Input::Text(text)) => {
                        let tokens = self
                            .model
                            .tokenizer()
                            .tokenize(&text, true)
                            .map_err(|e| Status::invalid_argument(format!("input {i}: {e}")))?;
                        (tokens, self.eos)
                    }
                    Some(Input::Tokens(list)) => {
                        let known = |t: &&Token| usize::try_from(**t).is_ok_and(|t| t < n_vocab);
                        if let Some(t) = list.tokens.iter().find(|t| !known(t)) {
                            return Err(Status::invalid_argument(format!(
                                "input {i}: token {t} is outside the vocabulary"
                            )));
                        }
                        (list.tokens, None)
                    }
                    None => {
                        return Err(Status::invalid_argument(format!("input {i} is missing")));
                    }
                };
                if tokens.is_empty() {
                    return Err(Status::invalid_argument(format!("input {i} has no tokens")));
                }
                if tokens.len() > n_ctx {
                    if !truncate {
                        // the daemon's `context_length_exceeded`
                        return Err(Status::out_of_range(format!(
                            "input {i} is {} tokens, context is {n_ctx}; shorten it, allow truncation, or load the model with a larger n_ctx",
                            tokens.len()
                        )));
                    }
                    tokens.truncate(n_ctx);
                    if let (Some(eos), Some(last)) = (eos, tokens.last_mut()) {
                        *last = eos;
                    }
                }
                Ok(tokens)
            })
            .collect()
    }
}

/// Serve one `Embed` request.
pub(crate) async fn embed(
    loaded: &Arc<Loaded>,
    req: pb::EmbedRequest,
) -> Result<Response<ReceiverStream<Result<pb::Embedding, Status>>>, Status> {
    let Serving::Embed(embedder) = &loaded.llm()?.serving else {
        return Err(Status::invalid_argument(
            "this model isn't an embedding model (its GGUF names no pooling type)",
        ));
    };
    let embedder = embedder.clone();
    embedder.check_alive()?;
    // counted from now, so that an exit waits for it
    let counted = InFlight::new(loaded);
    // a lot of text takes a while to tokenize
    let worker = embedder.clone();
    let inputs = tokio::task::spawn_blocking(move || worker.tokens(req.inputs, req.truncate))
        .await
        .map_err(|e| Status::internal(format!("tokenizing: {e}")))??;
    let (tx, rx) = mpsc::channel(64);
    let loaded = loaded.clone();
    tokio::spawn(async move {
        let _counted = counted;
        run(loaded, embedder, inputs, tx).await;
    });
    Ok(Response::new(ReceiverStream::new(rx)))
}

/// Compute checked `inputs` group by group and send each embedding.
async fn run(
    loaded: Arc<Loaded>,
    embedder: Arc<Embedder>,
    inputs: Vec<Vec<Token>>,
    tx: mpsc::Sender<Result<pb::Embedding, Status>>,
) {
    let inputs = Arc::new(inputs);
    let lengths: Vec<usize> = inputs.iter().map(Vec::len).collect();
    let (mut tokens, mut ns) = (0u64, 0u64);
    for group in embedder.model.embed_groups(&lengths) {
        // tokio's semaphore is fair: requests take turns, group by group
        let permit = tokio::select! {
            permit = embedder.turn.clone().acquire_owned() => permit,
            _ = tx.closed() => break,
        };
        let Ok(permit) = permit else { break };
        if let Err(status) = embedder.check_alive() {
            let _ = tx.send(Err(status)).await;
            break;
        }
        let (this, all, client) = (embedder.clone(), inputs.clone(), tx.clone());
        let range = group.clone();
        let result = tokio::task::spawn_blocking(move || {
            // given back when this ends, however it ends
            let _permit = permit;
            // dropped before the permit: the next in line sees it
            let _fail = FailOnPanic(&this.failed);
            let t0 = Instant::now();
            let slices: Vec<&[Token]> = all[range].iter().map(Vec::as_slice).collect();
            let out = this.model.embed(&slices, &|| client.is_closed());
            (out, t0.elapsed())
        })
        .await;
        let vectors = match result {
            Ok((Ok(Some(vectors)), took)) => {
                let n: u64 = lengths[group.clone()].iter().map(|&n| n as u64).sum();
                tokens += n;
                ns += took.as_nanos() as u64;
                let mut s = loaded.stats.lock().unwrap_or_else(|e| e.into_inner());
                s.prompt_tokens += n;
                s.prefill_ns += took.as_nanos() as u64;
                vectors
            }
            // the client has gone
            Ok((Ok(None), _)) => break,
            Ok((Err(e), _)) => {
                let status = if e.is_out_of_memory() {
                    Status::resource_exhausted(e.to_string())
                } else {
                    Status::internal(e.to_string())
                };
                let _ = tx.send(Err(status)).await;
                break;
            }
            Err(e) => {
                // a panic in a kernel can leave candle unusable
                exit_soon(&loaded, &format!("embedding panicked: {e}"));
                let status = Status::internal(format!("embedding panicked: {e}"));
                let _ = tx.send(Err(status)).await;
                break;
            }
        };
        for (values, &n) in vectors.into_iter().zip(&lengths[group]) {
            let reply = pb::Embedding {
                values,
                prompt_tokens: n as u32,
            };
            if tx.send(Ok(reply)).await.is_err() {
                break;
            }
        }
    }
    let mut s = loaded.stats.lock().unwrap_or_else(|e| e.into_inner());
    s.requests += 1;
    if ns > 0 {
        s.last_prefill_tps = (tokens as f64 * 1e9 / ns as f64) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn after_a_panic_requests_are_sent_to_a_fresh_worker() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/goldens/tiny-qwen3.gguf");
        let options = aie_candle::LoadOptions::with_threads(1);
        let model = aie_candle::Model::load(&path, &options).unwrap();
        let header = aie_gguf::Gguf::open_header(&path).unwrap();
        let e = Embedder::new(model, "m".into(), 8, &header);
        drop(FailOnPanic(&e.failed));
        assert!(e.check_alive().is_ok());
        let panicked = std::thread::scope(|s| {
            s.spawn(|| {
                let _fail = FailOnPanic(&e.failed);
                panic!("a kernel");
            })
            .join()
        });
        assert!(panicked.is_err());
        let status = e.check_alive().unwrap_err();
        assert!(status.message().ends_with(RESTARTS), "{status}");
    }
}
