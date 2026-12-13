//! Optional in-process CPU sampling profiler (cargo feature `profile`, uses
//! pprof). Only the code passed to `Prof::time` is sampled; the samples of
//! several calls are merged into one report.

use anyhow::Result;

#[cfg(feature = "profile")]
pub struct Prof {
    acc: Option<pprof::Report>,
}

#[cfg(feature = "profile")]
impl Prof {
    pub fn new() -> Prof {
        Prof { acc: None }
    }

    /// Runs `f` under a ~999 Hz sampler and adds the samples to this profile.
    pub fn time<T>(&mut self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        let guard = pprof::ProfilerGuardBuilder::default()
            .frequency(999)
            .blocklist(&["libc", "libgcc", "pthread", "vdso"])
            .build()?;
        let out = f();
        let report = guard.report().build()?;
        drop(guard);
        match &mut self.acc {
            None => self.acc = Some(report),
            Some(acc) => {
                for (k, v) in report.data {
                    *acc.data.entry(k).or_insert(0) += v;
                }
                acc.timing.duration += report.timing.duration;
            }
        }
        out
    }

    /// Writes `<prefix>-<name>.svg`, `-top.txt`, `-callers.txt` and `-main.txt`.
    pub fn write(&self, prefix: &str, name: &str) -> Result<()> {
        use std::collections::HashMap;
        use std::fmt::Write as _;
        let Some(rep) = &self.acc else { return Ok(()) };
        let svg = format!("{prefix}-{name}.svg");
        rep.flamegraph(std::fs::File::create(&svg)?)?;
        let mut leaf: HashMap<String, isize> = HashMap::new();
        let mut total = 0;
        for (fr, n) in &rep.data {
            total += n;
            // frames[0] is the innermost frame; its first symbol is the
            // innermost inlined function
            let who = fr
                .frames
                .first()
                .and_then(|f| f.first())
                .map_or_else(|| "?".to_string(), |s| s.name());
            *leaf.entry(who).or_insert(0) += n;
        }
        let mut rows: Vec<_> = leaf.into_iter().collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut text = format!(
            "{name}: {total} samples at {} Hz over {:.2?}; top 30 leaf functions\n",
            rep.timing.frequency, rep.timing.duration
        );
        for (who, n) in rows.into_iter().take(30) {
            let _ = writeln!(text, "{n:>7} {:>5.1}%  {who}", 100.0 * n as f64 / total.max(1) as f64);
        }
        let top = format!("{prefix}-{name}-top.txt");
        std::fs::write(&top, text)?;

        // callers: for the top leaves, the 5 most common chains of the 5
        // frames above the leaf (inlined frames included), by samples
        let mut by_leaf: HashMap<String, HashMap<Vec<String>, isize>> = HashMap::new();
        for (fr, n) in &rep.data {
            let names: Vec<String> = fr
                .frames
                .iter()
                .flat_map(|f| f.iter().map(|s| s.name()))
                .collect();
            let Some((leaf, rest)) = names.split_first() else { continue };
            let chain: Vec<String> = rest.iter().take(5).cloned().collect();
            *by_leaf.entry(leaf.clone()).or_default().entry(chain).or_insert(0) += n;
        }
        let mut leaves: Vec<_> = by_leaf.into_iter().collect();
        leaves.sort_by_key(|(l, c)| (std::cmp::Reverse(c.values().sum::<isize>()), l.clone()));
        let mut callers = format!("{name}: top leaf functions with their top 5 caller chains (innermost first)\n");
        for (leaf, chains) in leaves.into_iter().take(12) {
            let sum: isize = chains.values().sum();
            let _ = writeln!(callers, "\n{sum} {:.1}%  {leaf}", 100.0 * sum as f64 / total.max(1) as f64);
            let mut chains: Vec<_> = chains.into_iter().collect();
            chains.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (chain, n) in chains.into_iter().take(5) {
                let _ = writeln!(callers, "  {n:>7}  {}", chain.join(" <- "));
            }
        }
        // inclusive samples per function on the threads that are not pool
        // workers (the serial part of the model between pool jobs)
        let mut incl: HashMap<String, isize> = HashMap::new();
        let mut main_total = 0;
        for (fr, n) in &rep.data {
            if fr.thread_name.starts_with("candle-bp-") {
                continue;
            }
            main_total += n;
            let mut seen = std::collections::HashSet::new();
            for s in fr.frames.iter().flat_map(|f| f.iter()) {
                if seen.insert(s.name()) {
                    *incl.entry(s.name()).or_insert(0) += n;
                }
            }
        }
        let mut incl: Vec<_> = incl.into_iter().collect();
        incl.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut mtext = format!(
            "{name}: {main_total} of {total} samples are on non-worker threads; top 160 functions by inclusive samples there\n"
        );
        for (who, n) in incl.into_iter().take(160) {
            let _ = writeln!(mtext, "{n:>7} {:>5.1}%  {who}", 100.0 * n as f64 / main_total.max(1) as f64);
        }
        std::fs::write(format!("{prefix}-{name}-main.txt"), mtext)?;
        let cfile = format!("{prefix}-{name}-callers.txt");
        std::fs::write(&cfile, callers)?;
        eprintln!("profile: wrote {svg}, {top} and {cfile}");
        Ok(())
    }
}

#[cfg(not(feature = "profile"))]
pub struct Prof;

#[cfg(not(feature = "profile"))]
impl Prof {
    pub fn new() -> Prof {
        Prof
    }
    pub fn time<T>(&mut self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        f()
    }
    pub fn write(&self, _prefix: &str, _name: &str) -> Result<()> {
        Ok(())
    }
}
