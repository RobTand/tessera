//! `tessera-srcdeps-rs`: the repository scan of `tessera._dev.source_dependencies`.
//!
//! Reads one JSON request on stdin and writes one JSON reply on stdout:
//!
//! ```text
//! {"version": 1, "mode": "scan" | "facts", "root": str, "jobs": int,
//!  "files": [[path, module], ...], "spellings": {module: [path, ...]}}
//! ```
//!
//! `scan` answers what `scan_files` returns for each path; `facts` answers the
//! ordered calls and scope bindings of each file, for differential checks. A
//! file this port cannot answer exactly makes the reply `{"declined": ...}`
//! for the whole batch, because one file's source execution changes others'.

mod pypath;
mod scan;
mod tree;

use std::collections::BTreeMap;
use std::io::{Read, Write};

use serde_json::{Map, Value, json};

use scan::{Resolver, Scanner, Stop};
use tree::Tree;

const VERSION: u64 = 1;
/// Each worker's stack: ruff's parser recurses once per nesting level before
/// the depth bound can refuse the tree.
const STACK: usize = 512 << 20;

struct Request {
    facts: bool,
    root: String,
    jobs: usize,
    files: Vec<(String, Option<String>)>,
    spellings: BTreeMap<String, Vec<usize>>,
}

fn parse_request(text: &str) -> Result<Request, String> {
    let value: Value =
        serde_json::from_str(text).map_err(|e| format!("request is not JSON: {e}"))?;
    if value["version"] != json!(VERSION) {
        return Err(format!("request version is not {VERSION}"));
    }
    let facts = match value["mode"].as_str() {
        Some("scan") => false,
        Some("facts") => true,
        _ => return Err("mode is neither scan nor facts".into()),
    };
    let root = value["root"]
        .as_str()
        .ok_or("root is not a string")?
        .to_owned();
    let jobs = value["jobs"]
        .as_u64()
        .filter(|j| *j > 0)
        .ok_or("jobs is not a positive int")? as usize;
    let mut files = Vec::new();
    let mut index = BTreeMap::new();
    for entry in value["files"].as_array().ok_or("files is not a list")? {
        let path = entry[0].as_str().ok_or("a file path is not a string")?;
        let module = match &entry[1] {
            Value::Null => None,
            Value::String(m) => Some(m.clone()),
            _ => return Err("a module name is neither a string nor null".into()),
        };
        if index.insert(path.to_owned(), files.len()).is_some() {
            return Err(format!("{path} is listed twice"));
        }
        files.push((path.to_owned(), module));
    }
    let mut spellings = BTreeMap::new();
    for (module, paths) in value["spellings"]
        .as_object()
        .ok_or("spellings is not an object")?
    {
        let mut targets: Vec<usize> = Vec::new();
        for path in paths.as_array().ok_or("a spelling is not a list")? {
            let path = path.as_str().ok_or("a spelled path is not a string")?;
            targets.push(
                *index
                    .get(path)
                    .ok_or_else(|| format!("{path} is spelled but not listed"))?,
            );
        }
        targets.sort_by(|a, b| files[*a].0.cmp(&files[*b].0));
        spellings.insert(module.clone(), targets);
    }
    Ok(Request {
        facts,
        root,
        jobs,
        files,
        spellings,
    })
}

/// `work(i)` for every index, on `jobs` threads with large stacks, in index order.
fn parallel<T: Send>(count: usize, jobs: usize, work: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    let jobs = jobs.min(count).max(1);
    let mut slots: Vec<Option<T>> = std::iter::repeat_with(|| None).take(count).collect();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..jobs)
            .map(|worker| {
                std::thread::Builder::new()
                    .stack_size(STACK)
                    .spawn_scoped(scope, move || {
                        (worker..count)
                            .step_by(jobs)
                            .map(|i| (i, work(i)))
                            .collect::<Vec<_>>()
                    })
                    .expect("spawn a scan worker")
            })
            .collect();
        for handle in handles {
            for (i, result) in handle.join().expect("a scan worker panicked") {
                slots[i] = Some(result);
            }
        }
    });
    slots
        .into_iter()
        .map(|s| s.expect("every index ran"))
        .collect()
}

fn declined(reasons: Vec<(String, String)>) -> Value {
    json!({"version": VERSION, "declined": reasons})
}

fn facts(path: &str, scanner: &Scanner) -> Value {
    let mut ranks = vec![0usize];
    let mut calls = Vec::new();
    for &(call, scope) in &scanner.calls {
        let rank = ranks.iter().position(|s| *s == scope).unwrap_or_else(|| {
            ranks.push(scope);
            ranks.len() - 1
        });
        let node = &scanner.tree.nodes[call];
        calls.push(json!([node.line, node.col, rank]));
    }
    let scopes: Vec<Value> = ranks
        .iter()
        .map(|s| {
            let bindings: Map<String, Value> = scanner.scopes[*s]
                .bindings
                .iter()
                .map(|(name, binds)| {
                    (
                        name.clone(),
                        binds
                            .iter()
                            .map(|b| scan::describe(scanner.tree, b))
                            .collect(),
                    )
                })
                .collect();
            Value::Object(bindings)
        })
        .collect();
    let mut functions: Vec<&String> = scanner.functions.keys().collect();
    functions.sort();
    json!({"path": path, "calls": calls, "scopes": scopes, "functions": functions})
}

fn run(request: &Request) -> Value {
    let files = &request.files;
    let trees: Vec<Result<Tree, String>> = parallel(files.len(), request.jobs, &|i| {
        tree::parse_file(&files[i].0)
    });
    let reasons: Vec<(String, String)> = trees
        .iter()
        .zip(files)
        .filter_map(|(t, f)| t.as_ref().err().map(|e| (f.0.clone(), e.clone())))
        .collect();
    if !reasons.is_empty() {
        return declined(reasons);
    }
    let trees: Vec<Tree> = trees
        .into_iter()
        .map(|t| t.expect("checked above"))
        .collect();
    let scanners: Vec<Scanner> = parallel(files.len(), request.jobs, &|i| {
        Scanner::scan(&trees[i], &files[i].0, files[i].1.clone())
    });
    if request.facts {
        let all: Vec<Value> = scanners
            .iter()
            .zip(files)
            .map(|(s, f)| facts(&f.0, s))
            .collect();
        return json!({"version": VERSION, "files": all});
    }
    let executing = scan::source_execution_modules(&scanners, &request.spellings);
    let results = parallel(files.len(), request.jobs, &|i| {
        let own = || scan::sole_plain_definitions(&trees[i]);
        Resolver::new(&scanners[i], &request.root).file_imports(executing[i], &own)
    });
    let mut out = Map::new();
    let mut reasons = Vec::new();
    for ((path, _), (result, executes)) in files.iter().zip(results.into_iter().zip(executing)) {
        match result {
            Ok(r) => {
                let value = json!({"found": r.found, "unknown": r.unknown, "unplaced": r.unplaced, "unnamed": r.unnamed, "executes": executes});
                out.insert(path.clone(), value);
            }
            Err(Stop::Decline(reason)) => reasons.push((path.clone(), reason)),
            Err(Stop::Raise) => unreachable!("file_imports catches every raise"),
        }
    }
    if !reasons.is_empty() {
        return declined(reasons);
    }
    json!({"version": VERSION, "files": out})
}

fn main() {
    let mut text = String::new();
    if let Err(e) = std::io::stdin().read_to_string(&mut text) {
        eprintln!("tessera-srcdeps-rs: cannot read the request: {e}");
        std::process::exit(2);
    }
    let request = match parse_request(&text) {
        Ok(request) => request,
        Err(e) => {
            eprintln!("tessera-srcdeps-rs: {e}");
            std::process::exit(2);
        }
    };
    let reply = run(&request);
    let mut stdout = std::io::stdout().lock();
    if writeln!(stdout, "{reply}")
        .and_then(|()| stdout.flush())
        .is_err()
    {
        std::process::exit(2);
    }
}
