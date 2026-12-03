#![forbid(unsafe_code)]
//! Tessera's dependency evidence, import graph and BUILD generator, in Rust.
//!
//! `tools/bazel/graph_rs.py` runs it when `TESSERA_GRAPH_RS` names it. The
//! repository files arrive on stdin, NUL-separated, exactly as Python listed
//! them; the answer is one JSON object on stdout:
//!
//!     tessera-graph-rs generate --root DIR   {BUILD key: text} or a refusal
//!     tessera-graph-rs measure --root DIR    graph_impact_tessera.measure_tree
//!     tessera-graph-rs facts --root DIR      every module's facts (differential tests)
//!     tessera-graph-rs ast --root DIR        each .py file's CPython-shaped AST dump (same)

mod evidence;
mod graph;
mod measure;
mod ppath;
mod pyast;
mod pyjson;
mod render;
mod scan;
mod shard;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::process::ExitCode;

pub const SCHEMA: &str = "tessera-graph-rs.v1";

fn files_from_stdin() -> Result<Vec<String>> {
    let mut bytes = Vec::new();
    std::io::stdin()
        .read_to_end(&mut bytes)
        .context("read the file list")?;
    let text = String::from_utf8(bytes).context("file list is not UTF-8")?;
    Ok(text
        .split('\0')
        .filter(|f| !f.is_empty())
        .map(str::to_string)
        .collect())
}

fn run(args: &[String]) -> Result<Value> {
    let (command, rest) = args
        .split_first()
        .context("usage: tessera-graph-rs generate|measure|facts|ast --root DIR")?;
    let ["--root", root] = rest.iter().map(String::as_str).collect::<Vec<_>>()[..] else {
        bail!("usage: tessera-graph-rs {command} --root DIR");
    };
    if !["generate", "measure", "facts", "ast"].contains(&command.as_str()) {
        bail!("unknown command {command}");
    }
    let files = files_from_stdin()?;
    if command == "ast" {
        let root = std::path::Path::new(root);
        let mut trees = serde_json::Map::new();
        for file in files.iter().filter(|f| f.ends_with(".py")) {
            let source = evidence::read_text(&root.join(file), false)?;
            let tree = pyast::parse(&source).with_context(|| format!("parse {file}"))?;
            trees.insert(file.clone(), json!(pyast::dump(&tree)));
        }
        return Ok(json!({"schema": SCHEMA, "command": command, "result": trees}));
    }
    let evidence = evidence::Evidence::new(std::path::Path::new(root), files)?;
    let envelope =
        |key: &str, value: Value| json!({"schema": SCHEMA, "command": command, key: value});
    if command == "facts" {
        return Ok(envelope("result", evidence::facts_record(&evidence)));
    }
    let graph = graph::Graph::new(&evidence)?;
    if command == "measure" {
        return Ok(envelope(
            "result",
            measure::measure_tree(&evidence, &graph)?,
        ));
    }
    match render::generate(&evidence, &graph) {
        Ok(outputs) => Ok(envelope("result", json!(outputs))),
        Err(render::Refused::Generation(message)) => Ok(envelope("refusal", json!(message))),
        Err(render::Refused::Failure(error)) => Err(error),
    }
}

/// The arguments as text, or None when one is not UTF-8.
fn utf8_args(args: impl Iterator<Item = std::ffi::OsString>) -> Option<Vec<String>> {
    args.map(|arg| arg.into_string().ok()).collect()
}

fn main() -> ExitCode {
    let Some(args) = utf8_args(std::env::args_os().skip(1)) else {
        eprintln!("tessera-graph-rs: an argument is not UTF-8; this request is malformed");
        return ExitCode::from(2);
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .stack_size(256 << 20)
        .build();
    let outcome = match pool {
        Ok(pool) => pool.install(|| run(&args)),
        Err(error) => Err(error.into()),
    };
    match outcome.and_then(|value| {
        let mut stdout = std::io::stdout().lock();
        serde_json::to_writer(&mut stdout, &value)?;
        stdout.flush()?;
        Ok(())
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("tessera-graph-rs: {error:#}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStringExt;

    #[test]
    fn an_argument_that_is_not_utf8_is_refused_not_a_panic() {
        let bad = [
            std::ffi::OsString::from("measure"),
            std::ffi::OsString::from_vec(vec![0xff]),
        ];
        assert!(utf8_args(bad.into_iter()).is_none());
        assert_eq!(
            utf8_args([std::ffi::OsString::from("measure")].into_iter()),
            Some(vec!["measure".to_string()])
        );
    }
}
