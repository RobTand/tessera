//! `tools/bazel/evidence.py`: each module's facts, resolved against the files.

use crate::ppath::{Matcher, PPath, dirname, join, normpath, realpath};
use crate::pyast::{self, CompKind, Const, Id, K, Tree};
use crate::scan::{ENUMERATIONS, READ_METHODS, Scanner, Value};
use anyhow::{Context, Result, anyhow, bail};
use rayon::prelude::*;
use regex::Regex;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;
use std::sync::{LazyLock, Mutex};

pub type Set = FxHashSet<String>;

pub const PACKAGES: [&str; 4] = ["src/tessera", "tools", "tests", "experiments"];
pub const HANDWRITTEN: &str = "tools/bazel/";
const SKIPPED: [&str; 2] = [".git/", "bazel-"];
pub const SERVING: &str = "src/tessera/serving/";
pub const CSRC: &str = "src/tessera/serving/csrc/";
pub const CONTRACT: &str = "src/tessera/serving/runtime_contract.json";
const NAME_IMPORTERS: [&str; 3] = ["import_module", "__import__", "run_module"];
const LITERAL_IMPORTERS: [&str; 4] = ["import_module", "__import__", "run_module", "importorskip"];
const LAUNCHERS: &[&str] = &[
    "run",
    "Popen",
    "call",
    "check_call",
    "check_output",
    "getoutput",
    "getstatusoutput",
    "execv",
    "execve",
    "execvp",
    "execvpe",
    "execl",
    "execle",
    "execlp",
    "execlpe",
    "spawnv",
    "spawnve",
    "spawnvp",
    "spawnvpe",
    "posix_spawn",
    "posix_spawnp",
    "system",
    "run_path",
    "spec_from_file_location",
    "SourceFileLoader",
    "create_subprocess_exec",
    "create_subprocess_shell",
];
const LAUNCH_MODULES: [&str; 5] = ["subprocess", "os", "runpy", "importlib", "asyncio"];

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("static regex")
}

static LOCAL_INCLUDE: LazyLock<Regex> =
    LazyLock::new(|| re(r#"(?m)^[ \t]*#[ \t]*include[ \t]*"([^"\n]+)""#));
static IMPORT_LINE: LazyLock<Regex> = LazyLock::new(|| {
    re(r"^\s*(import\s+[A-Za-z_][\w.]*|from\s+[A-Za-z_.][\w.]*\s+import\s+[\w*(])")
});
static MODULE_NAME: LazyLock<Regex> =
    LazyLock::new(|| re(r"^(?:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)$"));
/// A literal importer argument, which may be relative: `import_module('.x', package)`.
static IMPORTED_NAME: LazyLock<Regex> =
    LazyLock::new(|| re(r"^\.*(?:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)$"));
static SCRIPT_IMPORT: LazyLock<Regex> = LazyLock::new(|| {
    re(
        r#"(?:^|[\s;"'(])(?:from\s+([A-Za-z_][\w.]*)\s+import\s+([\w, ]+)|import\s+([A-Za-z_][\w., ]*))"#,
    )
});
static SCRIPT_PATH: LazyLock<Regex> =
    LazyLock::new(|| re(r"[\w./-]*[\w-]\.(?:sh|py|json|txt|toml)\b"));
static MODULE_FILE: LazyLock<Regex> = LazyLock::new(|| re(r"^(?:[\w][\w.+-]*)$"));

fn launcher(name: &str) -> bool {
    LAUNCHERS.contains(&name)
}

pub fn basename(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or("")
}

pub fn package_of(path: &str) -> &'static str {
    if path.starts_with(HANDWRITTEN) {
        return "tools/bazel";
    }
    PACKAGES
        .iter()
        .find(|p| path.starts_with(&format!("{p}/")))
        .copied()
        .unwrap_or("")
}

pub fn is_module(path: &str) -> bool {
    path.ends_with(".py")
        && !path.starts_with(HANDWRITTEN)
        && PACKAGES.iter().any(|p| path.starts_with(&format!("{p}/")))
}

pub fn is_test(path: &str) -> bool {
    path.starts_with("tests/") && basename(path).starts_with("test_") && path.ends_with(".py")
}

pub fn is_test_side(path: &str) -> bool {
    path.starts_with("tests/")
}

fn module_aliases(path: &str) -> Vec<String> {
    let stem = path.strip_suffix(".py").unwrap_or(path);
    let mut parts: Vec<&str> = stem.split('/').collect();
    if parts.last() == Some(&"__init__") {
        parts.pop();
    }
    if path.starts_with("src/") {
        return vec![parts[1..].join(".")];
    }
    (0..parts.len())
        .map(|start| parts[start..].join("."))
        .collect()
}

fn alias_index(modules: &[String]) -> FxHashMap<String, Vec<String>> {
    let mut aliases: FxHashMap<String, Vec<String>> = FxHashMap::default();
    for path in modules {
        for name in module_aliases(path) {
            let entry = aliases.entry(name).or_default();
            if !entry.contains(path) {
                entry.push(path.clone());
            }
        }
    }
    aliases
}

/// `str.isspace`.
fn isspace(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

fn py_strip(text: &str) -> &str {
    text.trim_matches(isspace)
}

/// `str.splitlines()`.
fn splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((index, c)) = chars.next() {
        if matches!(
            c,
            '\n' | '\r'
                | '\x0b'
                | '\x0c'
                | '\x1c'
                | '\x1d'
                | '\x1e'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        ) {
            lines.push(&text[start..index]);
            let mut end = index + c.len_utf8();
            if c == '\r' && chars.peek().is_some_and(|&(_, n)| n == '\n') {
                chars.next();
                end += 1;
            }
            start = end;
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// `textwrap.dedent` (CPython 3.14).
fn dedent(text: &str) -> String {
    let lines: Vec<&str> = text.split('\n').collect();
    let blank = |l: &str| !l.is_empty() && l.chars().all(isspace);
    let non_blank: Vec<&str> = lines
        .iter()
        .copied()
        .filter(|l| !l.is_empty() && !blank(l))
        .collect();
    let l1 = non_blank.iter().min().copied().unwrap_or("");
    let l2: Vec<char> = non_blank
        .iter()
        .max()
        .copied()
        .unwrap_or("")
        .chars()
        .collect();
    let mut margin = 0;
    for (index, c) in l1.chars().enumerate() {
        margin = index;
        if l2.get(index) != Some(&c) || !matches!(c, ' ' | '\t') {
            break;
        }
    }
    lines
        .iter()
        .map(|l| {
            if blank(l) {
                String::new()
            } else {
                l.chars().skip(margin).collect()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// A file's bytes, read like Python reads them (through a symbolic link), except
/// that anything but a regular file is refused: the open never blocks on a FIFO.
pub fn read_regular(path: &std::path::Path) -> Result<Vec<u8>> {
    use rustix::fs::{Mode, OFlags, open};
    use std::io::Read;
    let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::CLOEXEC;
    let descriptor =
        open(path, flags, Mode::empty()).with_context(|| format!("open {}", path.display()))?;
    let mut file = std::fs::File::from(descriptor);
    if !file.metadata()?.is_file() {
        bail!("{} is not a regular file", path.display());
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .with_context(|| format!("read {}", path.display()))?;
    Ok(bytes)
}

/// `Path.read_text()`: universal newlines, strict or replacing decode.
pub fn read_text(path: &std::path::Path, replace: bool) -> Result<String> {
    let bytes = read_regular(path)?;
    let text = if replace {
        String::from_utf8_lossy(&bytes).into_owned()
    } else {
        String::from_utf8(bytes).map_err(|e| anyhow!("{}: {e}", path.display()))?
    };
    Ok(if text.contains('\r') {
        text.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        text
    })
}

fn callee_name(tree: &Tree, node: Id) -> &str {
    match tree.k(node) {
        K::Attribute { attr, .. } => attr,
        K::Name { id, .. } => id,
        _ => "",
    }
}

fn callee(tree: &Tree, call: Id) -> &str {
    let K::Call { func, .. } = tree.k(call) else {
        return "";
    };
    callee_name(tree, *func)
}

/// Whether `ast.unparse(func)` ends with "path.join".
fn unparse_ends_path_join(tree: &Tree, node: Id) -> bool {
    fn ends_with_path(tree: &Tree, node: Id) -> bool {
        match tree.k(node) {
            K::Name { id, .. } => id.ends_with("path"),
            K::Attribute { attr, .. } => attr.ends_with("path"),
            _ => false,
        }
    }
    match tree.k(node) {
        K::Attribute { value, attr, .. } => attr == "join" && ends_with_path(tree, *value),
        K::IfExp { orelse: last, .. }
        | K::Lambda { body: last, .. }
        | K::Await { value: last }
        | K::UnaryOp { operand: last, .. }
        | K::BinOp { right: last, .. } => {
            matches!(tree.k(*last), K::Attribute { .. }) && unparse_ends_path_join(tree, *last)
        }
        K::BoolOp { values } => values.last().is_some_and(|&v| {
            matches!(tree.k(v), K::Attribute { .. }) && unparse_ends_path_join(tree, v)
        }),
        K::Compare { comparators, .. } => comparators.last().is_some_and(|&v| {
            matches!(tree.k(v), K::Attribute { .. }) && unparse_ends_path_join(tree, v)
        }),
        _ => false,
    }
}

fn is_expr(k: &K) -> bool {
    matches!(
        k,
        K::BoolOp { .. }
            | K::NamedExpr { .. }
            | K::BinOp { .. }
            | K::UnaryOp { .. }
            | K::Lambda { .. }
            | K::IfExp { .. }
            | K::Dict { .. }
            | K::Set { .. }
            | K::Comp { .. }
            | K::Await { .. }
            | K::Yield { .. }
            | K::YieldFrom { .. }
            | K::Compare { .. }
            | K::Call { .. }
            | K::FormattedValue { .. }
            | K::Interpolation { .. }
            | K::JoinedStr { .. }
            | K::TemplateStr { .. }
            | K::Constant(_)
            | K::Attribute { .. }
            | K::Subscript { .. }
            | K::Starred { .. }
            | K::Name { .. }
            | K::List { .. }
            | K::Tuple { .. }
            | K::Slice { .. }
    )
}

fn import_names(tree: &Tree, node: Id, path: &str) -> Set {
    match tree.k(node) {
        K::Import { names } => names
            .iter()
            .filter_map(|&a| {
                if let K::Alias { name, .. } = tree.k(a) {
                    Some(name.clone())
                } else {
                    None
                }
            })
            .collect(),
        K::ImportFrom {
            module,
            names,
            level,
        } => {
            let mut prefix = module.clone().unwrap_or_default();
            if *level > 0 {
                let package: Vec<String> = PPath::new(path.strip_prefix("src/").unwrap_or(path))
                    .parent()
                    .parts;
                let len = package.len() as i64;
                let mut end = len - *level as i64 + 1;
                if end < 0 {
                    end = (len + end).max(0);
                }
                let mut parts: Vec<String> = package[..(end.min(len)) as usize].to_vec();
                if !prefix.is_empty() {
                    parts.push(prefix);
                }
                prefix = parts.join(".");
            }
            names
                .iter()
                .filter_map(|&a| {
                    if let K::Alias { name, .. } = tree.k(a) {
                        Some(if prefix.is_empty() {
                            name.clone()
                        } else {
                            format!("{prefix}.{name}")
                        })
                    } else {
                        None
                    }
                })
                .collect()
        }
        _ => Set::default(),
    }
}

fn statement_imports(tree: &Tree, nodes: &[Id], path: &str) -> Set {
    let mut names = Set::default();
    for &node in nodes {
        match tree.k(node) {
            K::Import { .. } | K::ImportFrom { .. } => names.extend(import_names(tree, node, path)),
            K::Assign { targets, value }
                if targets
                    .iter()
                    .any(|&t| tree.name_id(t) == Some("pytest_plugins")) =>
            {
                names.extend(
                    tree.walk(*value)
                        .into_iter()
                        .filter_map(|v| tree.str_const(v).map(str::to_string)),
                );
            }
            _ => {}
        }
    }
    names
}

fn named_imports(tree: &Tree, nodes: &[Id]) -> Set {
    let mut names = Set::default();
    for &call in nodes {
        let K::Call {
            func,
            args,
            keywords,
        } = tree.k(call)
        else {
            continue;
        };
        let name = callee_name(tree, *func);
        if LITERAL_IMPORTERS.contains(&name) {
            let arg = args.first().copied().or_else(|| {
                (name == "importorskip").then(|| {
                    keywords.iter().find_map(|&kw| match tree.k(kw) {
                        K::Keyword { arg, value } if arg.as_deref() == Some("modname") => {
                            Some(*value)
                        }
                        _ => None,
                    })
                })?
            });
            if let Some(arg) = arg
                && let Some(value) = tree.str_const(arg)
                && IMPORTED_NAME.is_match(value)
            {
                names.insert(value.to_string());
            }
        } else if tree.name_id(*func) == Some("map")
            && args.len() == 2
            && LITERAL_IMPORTERS.contains(&callee_name(tree, args[0]))
        {
            let elts = match tree.k(args[1]) {
                K::Tuple { elts, .. } | K::List { elts, .. } | K::Set { elts } => elts.as_slice(),
                _ => &[],
            };
            for &item in elts {
                if let Some(value) = tree.str_const(item)
                    && IMPORTED_NAME.is_match(value)
                {
                    names.insert(value.to_string());
                }
            }
        }
    }
    names
}

fn parse_snippets(text: &str) -> Vec<Tree> {
    if let Ok(tree) = pyast::parse(&dedent(text)) {
        return vec![tree];
    }
    splitlines(text)
        .into_iter()
        .filter(|line| IMPORT_LINE.is_match(line))
        .filter_map(|line| pyast::parse(py_strip(line.split(';').next().unwrap_or(""))).ok())
        .collect()
}

fn snippet_imports(tree: &Tree, nodes: &[Id], path: &str) -> Set {
    let mut names = Set::default();
    for &node in nodes {
        if let Some(value) = tree.str_const(node)
            && value.contains("import ")
        {
            for snippet in parse_snippets(value) {
                let walked = snippet.walk(snippet.root);
                names.extend(statement_imports(&snippet, &walked, path));
                // A string has no package to resolve a relative importer name
                // against: it may be a test's fixture source (#2591).
                names.extend(
                    named_imports(&snippet, &walked)
                        .into_iter()
                        .filter(|name| !name.starts_with('.')),
                );
            }
        }
    }
    names
}

fn launches(tree: &Tree, nodes: &[Id]) -> bool {
    let imported = nodes.iter().flat_map(|&node| match tree.k(node) {
        K::Import { names } => names
            .iter()
            .filter_map(|&a| {
                if let K::Alias { name, .. } = tree.k(a) {
                    Some(name.split('.').next().unwrap_or("").to_string())
                } else {
                    None
                }
            })
            .collect(),
        K::ImportFrom { module, .. } => vec![
            module
                .clone()
                .unwrap_or_default()
                .split('.')
                .next()
                .unwrap_or("")
                .to_string(),
        ],
        _ => vec![],
    });
    let mut imported = imported;
    imported.any(|name| LAUNCH_MODULES.contains(&name.as_str()))
        && nodes
            .iter()
            .any(|&n| matches!(tree.k(n), K::Call { .. }) && launcher(callee(tree, n)))
}

fn deferred_imports(tree: &Tree, nodes: &[Id], path: &str) -> Set {
    let mut nested = FxHashSet::default();
    for &node in nodes {
        if tree.is_function(node) {
            nested.extend(tree.walk(node));
        }
    }
    let (mut inside, mut outside) = (Set::default(), Set::default());
    for &node in nodes {
        if matches!(tree.k(node), K::Import { .. } | K::ImportFrom { .. }) {
            (if nested.contains(&node) {
                &mut inside
            } else {
                &mut outside
            })
            .extend(import_names(tree, node, path));
        }
    }
    inside.retain(|name| !outside.contains(name));
    inside
}

/// Sub-expressions that may evaluate to a path, below containers (`_leaves`).
fn leaves(tree: &Tree, expression: Id, out: &mut Vec<Id>) {
    match tree.k(expression) {
        K::List { elts, .. } | K::Tuple { elts, .. } | K::Set { elts } => {
            elts.iter().for_each(|&e| leaves(tree, e, out))
        }
        K::Starred { value, .. } => leaves(tree, *value, out),
        K::Dict { keys, values } => keys
            .iter()
            .flatten()
            .chain(values)
            .for_each(|&e| leaves(tree, e, out)),
        K::Call { args, .. }
            if ["str", "fspath", "Path", "resolve"].contains(&callee(tree, expression)) =>
        {
            out.push(expression);
            args.iter().for_each(|&a| leaves(tree, a, out));
        }
        _ => out.push(expression),
    }
}

#[derive(Default, Clone, Debug)]
pub struct Facts {
    pub names: Set,
    pub paths: Set,
    pub spec_files: Set,
    pub directories: Set,
    pub patterns: Set,
    pub bases: Set,
    pub weak: Set,
    pub deferred: Set,
    pub tabled: Set,
    pub dynamic: bool,
    pub launches: bool,
}

pub struct Evidence {
    pub root: PPath,
    pub files: Vec<String>,
    pub file_set: Set,
    directories: Set,
    files_by_name: FxHashMap<String, Vec<String>>,
    files_by_depth: FxHashMap<usize, Vec<(Vec<String>, String)>>,
    disk_names: Mutex<FxHashMap<PPath, Option<FxHashSet<String>>>>,
    pub modules: Vec<String>,
    aliases: FxHashMap<String, Vec<String>>,
    inventory: Set,
    native: Set,
    includes: Mutex<FxHashMap<String, Vec<String>>>,
    pub facts: FxHashMap<String, Facts>,
    pub scripts: BTreeMap<String, (Set, Set)>,
}

/// Map `items` in parallel. The error is that of the first failing item in the
/// order of `items`, as Python's loop gives it, not of the first in time.
pub fn ordered<T: Sync, R: Send, C: FromIterator<R>>(
    items: &[T],
    map: impl Fn(&T) -> Result<R> + Sync + Send,
) -> Result<C> {
    let results: Vec<Result<R>> = items.par_iter().map(map).collect();
    results.into_iter().collect()
}

/// One module scan's private state (`self._weak`).
struct Read<'e> {
    evidence: &'e Evidence,
    aliases: &'e FxHashMap<String, Vec<String>>,
    path: &'e str,
    weak: Set,
}

impl Evidence {
    pub fn new(root: &std::path::Path, files: Vec<String>) -> Result<Self> {
        let canonical =
            std::fs::canonicalize(root).with_context(|| format!("resolve {}", root.display()))?;
        let root = PPath::new(&canonical.to_string_lossy());
        let file_set: Set = files.iter().cloned().collect();
        let mut directories = Set::default();
        let mut files_by_name: FxHashMap<String, Vec<String>> = FxHashMap::default();
        let mut files_by_depth: FxHashMap<usize, Vec<(Vec<String>, String)>> = FxHashMap::default();
        for file in &files {
            let parts: Vec<String> = file.split('/').map(str::to_string).collect();
            for end in 1..parts.len() {
                directories.insert(parts[..end].join("/") + "/");
            }
            files_by_name
                .entry(PPath::new(file).name().to_string())
                .or_default()
                .push(file.clone());
            files_by_depth
                .entry(parts.len())
                .or_default()
                .push((parts, file.clone()));
        }
        let mut modules: Vec<String> = files.iter().filter(|p| is_module(p)).cloned().collect();
        modules.sort();
        let aliases = alias_index(&modules);
        let inventory = package_data(&root, &files)?;
        let native = files
            .iter()
            .filter(|f| f.starts_with(CSRC) && (f.ends_with(".cu") || f.ends_with(".cuh")))
            .cloned()
            .collect();
        let mut evidence = Self {
            root,
            files,
            file_set,
            directories,
            files_by_name,
            files_by_depth,
            disk_names: Mutex::default(),
            modules,
            aliases,
            inventory,
            native,
            includes: Mutex::default(),
            facts: FxHashMap::default(),
            scripts: BTreeMap::new(),
        };
        let facts: Vec<Facts> = ordered(&evidence.modules, |path| {
            evidence.read(path, &evidence.aliases)
        })?;
        evidence.facts = evidence.modules.iter().cloned().zip(facts).collect();
        let scripts: Vec<String> = evidence
            .files
            .iter()
            .filter(|p| p.ends_with(".sh"))
            .cloned()
            .collect();
        let read: Vec<(Set, Set)> = ordered(&scripts, |path| evidence.read_script(path))?;
        evidence.scripts = scripts.into_iter().zip(read).collect();
        evidence.contract()?;
        Ok(evidence)
    }

    fn contract(&mut self) -> Result<()> {
        if !self.facts.contains_key(&format!("{SERVING}contract.py"))
            || !self.file_set.contains(CONTRACT)
        {
            return Ok(());
        }
        let text = read_text(&self.root.join(CONTRACT).os(), false)?;
        let contract: serde_json::Value =
            serde_json::from_str(&text).context("runtime contract")?;
        let list = |key: &str| {
            contract
                .get(key)
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default()
        };
        let extensions = list("native_extensions");
        let mut overrides = list("stock_kernel_overrides");
        overrides.extend(list("stock_activation_overrides"));
        let mut sources = Vec::new();
        for library in extensions.iter().chain(
            overrides
                .iter()
                .filter_map(|e| e.get("library").filter(|l| truthy(l))),
        ) {
            let source = library
                .get("source")
                .and_then(|s| s.as_str())
                .context("contract library without source")?;
            sources.push(format!("{SERVING}{source}"));
        }
        let mut specs = Vec::new();
        for entry in extensions.iter().chain(&overrides) {
            let loaded_by = entry
                .get("loaded_by")
                .and_then(|s| s.as_str())
                .context("contract entry without loaded_by")?;
            specs.extend(self.aliases.get(loaded_by).cloned().unwrap_or_default());
        }
        let in_tree: Vec<String> = sources
            .into_iter()
            .filter(|s| self.file_set.contains(s))
            .collect();
        let reader = self
            .facts
            .get_mut(&format!("{SERVING}contract.py"))
            .context("contract reader")?;
        reader.paths.insert(CONTRACT.into());
        reader.paths.extend(in_tree);
        reader.spec_files.extend(specs);
        Ok(())
    }

    fn read(&self, path: &str, aliases: &FxHashMap<String, Vec<String>>) -> Result<Facts> {
        let absolute = self.root.join(path);
        let source = read_text(&absolute.os(), false)?;
        let tree = pyast::parse(&source).with_context(|| format!("parse {path}"))?;
        let mut state = Read {
            evidence: self,
            aliases,
            path,
            weak: Set::default(),
        };
        state
            .facts(&tree, &absolute)
            .with_context(|| format!("scan {path}"))
    }

    pub fn place(&self, value: &Value) -> Option<String> {
        let value = match value {
            Value::Str(s) if !s.is_empty() && !s.contains('\n') && s.chars().count() < 300 => {
                PPath::new(s)
            }
            Value::Path(p) => p.clone(),
            _ => return None,
        };
        let mut relative = if value.is_absolute() {
            value.relative_to(&self.root)?
        } else {
            value
        };
        if relative.parts.iter().any(|p| p == "..") {
            let resolved = PPath::new(&realpath(&self.root.join_path(&relative).to_string()));
            relative = resolved.relative_to(&self.root)?;
        }
        if relative.parts.is_empty() {
            return None;
        }
        let text = relative.to_string();
        if self.file_set.contains(&text) {
            return Some(text);
        }
        if SKIPPED.iter().any(|s| text.starts_with(s)) {
            return None;
        }
        let directory = format!("{text}/");
        if self.directories.contains(&directory) || self.unlisted_directory(&relative) {
            return Some(directory);
        }
        None
    }

    fn unlisted_directory(&self, relative: &PPath) -> bool {
        let (mut child, mut parent) = (relative.clone(), relative.parent());
        while !parent.parts.is_empty() && !self.directories.contains(&format!("{parent}/")) {
            child = parent.clone();
            parent = parent.parent();
        }
        let is_dir = || self.root.join_path(relative).os().is_dir();
        let names = {
            let mut cache = self.disk_names.lock().unwrap_or_else(|e| e.into_inner());
            cache
                .entry(parent.clone())
                .or_insert_with(|| {
                    std::fs::read_dir(self.root.join_path(&parent).os())
                        .ok()
                        .map(|d| {
                            d.filter_map(|e| e.ok())
                                .map(|e| e.file_name().to_string_lossy().into_owned())
                                .collect()
                        })
                })
                .clone()
        };
        match names {
            None => is_dir(),
            Some(names) => names.contains(child.name()) && is_dir(),
        }
    }

    fn matching(&self, pattern: &str) -> Set {
        let wanted: Vec<&str> = pattern.split('/').collect();
        if !wanted.iter().any(|p| !p.contains('*') && !p.contains('?')) {
            return Set::default();
        }
        let matchers: Vec<Matcher> = wanted.iter().map(|w| Matcher::fnmatch(w)).collect();
        self.files_by_depth
            .get(&wanted.len())
            .map(|rows| {
                rows.iter()
                    .filter(|(parts, _)| {
                        parts
                            .iter()
                            .zip(&matchers)
                            .all(|(have, m)| m.is_match(have))
                    })
                    .map(|(_, f)| f.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    fn read_script(&self, path: &str) -> Result<(Set, Set)> {
        let text = read_text(&self.root.join(path).os(), true)?;
        let mut names = Set::default();
        for captures in SCRIPT_IMPORT.captures_iter(&text) {
            if let (Some(module), Some(members)) = (captures.get(1), captures.get(2)) {
                names.insert(module.as_str().to_string());
                for name in members.as_str().split(',') {
                    let name = py_strip(name);
                    if !name.is_empty() {
                        names.insert(format!("{}.{name}", module.as_str()));
                    }
                }
            } else if let Some(imported) = captures.get(3) {
                for name in imported.as_str().split(',') {
                    let name = py_strip(name);
                    if !name.is_empty() {
                        names.insert(name.split(' ').next().unwrap_or("").to_string());
                    }
                }
            }
        }
        let mut modules = Set::default();
        for name in &names {
            modules.extend(self.imported(name, &self.aliases, &self.facts, &[]));
        }
        let here = dirname(path);
        let mut files = Set::default();
        for token in SCRIPT_PATH.find_iter(&text) {
            let token = token.as_str().trim_start_matches('-');
            let token = token.strip_prefix("./").unwrap_or(token).trim_matches('/');
            for candidate in [token.to_string(), normpath(&join(here, token))] {
                if self.file_set.contains(&candidate) {
                    files.insert(candidate);
                }
            }
            if !token.contains('/') {
                files.extend(
                    self.files_by_name
                        .get(token)
                        .into_iter()
                        .flatten()
                        .filter(|f| f.starts_with(&format!("{here}/")))
                        .cloned(),
                );
            }
        }
        files.remove(path);
        modules.extend(files.iter().filter(|f| is_module(f)).cloned());
        files.retain(|f| !modules.contains(f));
        Ok((modules, files))
    }

    /// The modules importing `name` runs. A relative name such as
    /// `import_module('.x', package)` can name, when the package is computed,
    /// every module whose name ends in `.x` (#2591).
    pub fn imported(
        &self,
        name: &str,
        aliases: &FxHashMap<String, Vec<String>>,
        facts: &FxHashMap<String, Facts>,
        seen: &[String],
    ) -> Set {
        if name.starts_with('.') {
            let suffix = name.trim_start_matches('.');
            let dotted = format!(".{suffix}");
            let mut found = Set::default();
            for key in aliases
                .keys()
                .filter(|k| *k == suffix || k.ends_with(&dotted))
            {
                found.extend(self.imported(key, aliases, facts, seen));
            }
            return found;
        }
        let parts: Vec<&str> = name.split('.').collect();
        let mut found = Set::default();
        let mut held: Vec<String> = Vec::new();
        for end in 1..=parts.len() {
            let modules = aliases
                .get(&parts[..end].join("."))
                .cloned()
                .unwrap_or_default();
            found.extend(modules.iter().cloned());
            if !modules.is_empty() {
                held = modules;
            }
        }
        let mut deeper: Vec<String> = seen.to_vec();
        deeper.extend(held.iter().cloned());
        for package in held.iter().filter(|p| !seen.contains(p)) {
            if let Some(package_facts) = facts.get(package) {
                for deferred in &package_facts.deferred {
                    found.extend(self.imported(deferred, aliases, facts, &deeper));
                }
            }
        }
        found
    }

    pub fn edges_with(
        &self,
        path: &str,
        aliases: &FxHashMap<String, Vec<String>>,
        all: &FxHashMap<String, Facts>,
    ) -> Result<Set> {
        let facts = &all[path];
        let mut modules = Set::default();
        for name in facts.names.iter().filter(|n| !facts.deferred.contains(*n)) {
            let found = self.imported(name, aliases, all, &[]);
            if name.starts_with('.') && found.is_empty() {
                bail!("{path} imports {name:?}, and no repository module name ends in it (#2591)");
            }
            modules.extend(found);
        }
        if facts.dynamic {
            let mut tables = facts.tabled.clone();
            for module in &modules {
                if let Some(other) = all.get(module) {
                    tables.extend(other.tabled.iter().cloned());
                }
            }
            for name in &tables {
                modules.extend(self.imported(name, aliases, all, &[]));
            }
        }
        if is_test_side(path) {
            modules.extend(facts.paths.iter().filter(|p| all.contains_key(*p)).cloned());
            if facts.launches {
                modules.extend(
                    facts
                        .patterns
                        .iter()
                        .filter(|p| all.contains_key(*p))
                        .cloned(),
                );
            }
        }
        modules.remove(path);
        Ok(modules)
    }

    pub fn edges(&self, path: &str) -> Result<Set> {
        self.edges_with(path, &self.aliases, &self.facts)
    }

    pub fn programs(&self, path: &str) -> Set {
        let facts = &self.facts[path];
        if is_test_side(path) || !facts.launches {
            return Set::default();
        }
        facts
            .paths
            .iter()
            .chain(&facts.patterns)
            .filter(|f| is_module(f) && *f != path)
            .cloned()
            .collect()
    }

    fn with_includes(&self, files: Set, bases: &Set) -> Result<Set> {
        let mut found = files.clone();
        let mut pending: Vec<String> = files
            .into_iter()
            .filter(|f| f.ends_with(".cu") || f.ends_with(".cuh") || f.ends_with(".hip"))
            .collect();
        let mut seen = Set::default();
        while let Some(file) = pending.pop() {
            if !seen.insert(file.clone()) {
                continue;
            }
            let names = {
                let cached = self
                    .includes
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&file)
                    .cloned();
                match cached {
                    Some(names) => names,
                    None => {
                        let text = read_text(&self.root.join(&file).os(), true)?;
                        let names: Vec<String> = LOCAL_INCLUDE
                            .captures_iter(&text)
                            .map(|c| c[1].to_string())
                            .collect();
                        self.includes
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(file.clone(), names.clone());
                        names
                    }
                }
            };
            for name in names {
                let mut header = normpath(&join(dirname(&file), &name));
                if !self.file_set.contains(&header) && bases.contains(CSRC) {
                    header = normpath(&format!("{CSRC}{name}"));
                }
                if self.file_set.contains(&header) {
                    found.insert(header.clone());
                    pending.push(header);
                }
            }
        }
        Ok(found)
    }

    pub fn data(&self, path: &str) -> Result<Set> {
        let facts = &self.facts[path];
        let mut imports = self.edges(path)?;
        imports.extend(self.programs(path));
        let mut files: Set = facts
            .paths
            .iter()
            .filter(|p| !imports.contains(*p))
            .chain(&facts.spec_files)
            .cloned()
            .collect();
        if is_test_side(path) && basename(path) != "conftest.py" {
            files.extend(
                facts
                    .patterns
                    .iter()
                    .chain(&facts.weak)
                    .filter(|f| !imports.contains(*f))
                    .cloned(),
            );
            for directory in &facts.directories {
                files.extend(
                    self.files
                        .iter()
                        .filter(|f| f.starts_with(directory.as_str()))
                        .cloned(),
                );
            }
        }
        self.with_includes(files, &facts.bases)
    }

    pub fn tree_reads(&self, path: &str) -> Result<Set> {
        let facts = &self.facts[path];
        let mut imports = self.edges(path)?;
        imports.extend(self.programs(path));
        let mut found: Set = facts
            .patterns
            .iter()
            .chain(&facts.weak)
            .filter(|f| !imports.contains(*f))
            .cloned()
            .collect();
        if !facts.directories.is_empty() {
            found.extend(
                self.files
                    .iter()
                    .filter(|f| facts.directories.iter().any(|d| f.starts_with(d.as_str())))
                    .cloned(),
            );
        }
        self.with_includes(found, &facts.bases)
    }

    /// Imports through handwritten tools and standalone scripts as well.
    pub fn repository_edges(&self) -> Result<BTreeMap<String, Set>> {
        let modules: Vec<String> = self
            .files
            .iter()
            .filter(|p| p.ends_with(".py"))
            .cloned()
            .collect();
        let aliases = alias_index(&modules);
        let extra: Vec<&String> = modules
            .iter()
            .filter(|p| !self.facts.contains_key(*p))
            .collect();
        let read: Vec<Facts> = ordered(&extra, |path| self.read(path, &aliases))?;
        let mut facts = self.facts.clone();
        facts.extend(extra.into_iter().cloned().zip(read));
        modules
            .iter()
            .map(|path| Ok((path.clone(), self.edges_with(path, &aliases, &facts)?)))
            .collect()
    }
}

fn truthy(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(b) => *b,
        serde_json::Value::Number(n) => n.as_f64() != Some(0.0),
        serde_json::Value::String(s) => !s.is_empty(),
        serde_json::Value::Array(a) => !a.is_empty(),
        serde_json::Value::Object(o) => !o.is_empty(),
    }
}

/// `PurePath.match` of an absolute pattern: every part matches, same length.
fn pure_match(path: &PPath, pattern: &PPath) -> bool {
    let (have, want) = (path.all_parts(), pattern.all_parts());
    have.len() == want.len()
        && have.iter().zip(&want).all(|(h, w)| {
            if *w == "*" {
                !h.is_empty()
            } else {
                Matcher::component(w).is_match(h)
            }
        })
}

fn package_data(root: &PPath, files: &[String]) -> Result<Set> {
    let text = read_text(&root.join("pyproject.toml").os(), false)?;
    let table: toml::Table = text.parse().context("pyproject.toml")?;
    let mut found = Set::default();
    let Some(data) = table
        .get("tool")
        .and_then(|t| t.get("setuptools"))
        .and_then(|t| t.get("package-data"))
        .and_then(|t| t.as_table())
    else {
        return Ok(found);
    };
    for (package, patterns) in data {
        let directory = PPath::new(&format!("/src/{}", package.replace('.', "/")));
        for pattern in patterns.as_array().into_iter().flatten() {
            let pattern = directory.join(pattern.as_str().context("package-data pattern")?);
            found.extend(
                files
                    .iter()
                    .filter(|f| pure_match(&PPath::new(&format!("/{f}")), &pattern))
                    .cloned(),
            );
        }
    }
    Ok(found)
}

impl Read<'_> {
    fn note(&self, facts: &mut Facts, value: &Value, directories: bool) {
        let Some(placed) = self.evidence.place(value) else {
            return;
        };
        if !placed.ends_with('/') {
            facts.paths.insert(placed);
        } else {
            facts.bases.insert(placed.clone());
            if directories {
                facts.directories.insert(placed);
            }
        }
    }

    fn facts(&mut self, tree: &Tree, absolute: &PPath) -> Result<Facts> {
        let evidence = self.evidence;
        let path = self.path;
        let nodes = tree.walk(tree.root);
        let mut facts = Facts {
            launches: launches(tree, &nodes),
            ..Facts::default()
        };
        facts.names = statement_imports(tree, &nodes, path);
        facts.names.extend(named_imports(tree, &nodes));
        (facts.tabled, facts.dynamic) = self.tabled_imports(tree, &nodes);
        if basename(path) == "__init__.py" {
            facts.deferred = deferred_imports(tree, &nodes, path);
        }
        let scanner = Scanner::scan(tree, &absolute.to_string(), evidence.root.clone());
        for &(call, scope) in &scanner.calls {
            let K::Call {
                func,
                args,
                keywords,
            } = tree.k(call)
            else {
                continue;
            };
            let mut arguments: Vec<Id> = args.clone();
            arguments.extend(keywords.iter().filter_map(|&k| {
                if let K::Keyword { value, .. } = tree.k(k) {
                    Some(*value)
                } else {
                    None
                }
            }));
            if let K::Attribute { value, .. } = tree.k(*func) {
                arguments.push(*value);
            }
            for argument in arguments {
                let mut found = Vec::new();
                leaves(tree, argument, &mut found);
                for leaf in found {
                    if matches!(tree.k(leaf), K::Constant(c) if !matches!(c, Const::Str(_))) {
                        continue;
                    }
                    for value in scanner
                        .values(leaf, scope, &mut Default::default())
                        .unwrap_or_default()
                    {
                        self.note(&mut facts, &value, false);
                    }
                }
            }
        }
        for &(call, scope) in &scanner.calls {
            let K::Call { func, args, .. } = tree.k(call) else {
                continue;
            };
            let name = callee(tree, call);
            if !ENUMERATIONS.contains(&name) {
                continue;
            }
            let base = match tree.k(*func) {
                K::Attribute { value, .. }
                    if ["glob", "rglob", "iterdir"].contains(&name)
                        && tree.name_id(*value) != Some("glob") =>
                {
                    *value
                }
                _ => match args.first() {
                    Some(&first) => first,
                    None => continue,
                },
            };
            for value in scanner
                .values(base, scope, &mut Default::default())
                .unwrap_or_default()
            {
                let value = match value {
                    Value::Str(s) if s.contains(['*', '?', '[']) => {
                        let head = s.split('*').next().unwrap_or("");
                        let head = head.rsplit_once('/').map_or(head, |(h, _)| h);
                        Value::Str(if head.is_empty() {
                            ".".into()
                        } else {
                            head.into()
                        })
                    }
                    other => other,
                };
                self.note(&mut facts, &value, true);
            }
        }
        for value in scanner.file_imports() {
            self.note(&mut facts, &Value::Path(value), true);
        }
        let here = dirname(path);
        for &node in &nodes {
            if let K::Subscript { slice, .. } = tree.k(node)
                && tree.str_const(*slice) == Some("package-data")
                && facts.paths.contains("pyproject.toml")
            {
                facts.paths.extend(evidence.inventory.iter().cloned());
            }
            let Some(value) = tree.str_const(node) else {
                continue;
            };
            if value.chars().count() > 200 {
                continue;
            }
            if value.contains('/') {
                self.note(&mut facts, &Value::Str(value.into()), false);
            }
            if MODULE_FILE.is_match(&value.replace('/', "")) && value.contains('.') {
                let sibling = normpath(&join(here, value));
                if evidence.file_set.contains(&sibling) {
                    facts.paths.insert(sibling);
                } else if value.ends_with(".cu") || value.ends_with(".cuh") {
                    let candidate = if !value.contains('/') {
                        format!("{CSRC}{value}")
                    } else {
                        format!(
                            "{SERVING}{}",
                            value.strip_prefix("serving/").unwrap_or(value)
                        )
                    };
                    if evidence.native.contains(&candidate) {
                        facts.paths.insert(candidate);
                    }
                }
            }
        }
        for &node in &nodes {
            if let K::List { elts, .. } | K::Tuple { elts, .. } = tree.k(node) {
                for pair in elts.windows(2) {
                    if tree.str_const(pair[0]) == Some("-m")
                        && let Some(modules) = tree
                            .str_const(pair[1])
                            .and_then(|name| self.aliases.get(name))
                    {
                        facts.paths.extend(modules.iter().cloned());
                    }
                }
            }
        }
        self.weak = Set::default();
        let mut patterns = self.built_paths(tree, &nodes, &scanner, &mut facts)?;
        patterns.extend(self.siblings(tree, &nodes));
        patterns.extend(self.tabled(tree, &nodes, &facts.bases));
        patterns.retain(|p| !facts.paths.contains(p));
        facts.patterns = patterns;
        facts.weak = self
            .weak
            .iter()
            .filter(|w| {
                !facts.paths.contains(*w) && !facts.patterns.contains(*w) && w.as_str() != path
            })
            .cloned()
            .collect();
        facts.paths.remove(path);
        facts.patterns.remove(path);
        facts.names.extend(snippet_imports(tree, &nodes, path));
        Ok(facts)
    }

    fn tabled_imports(&self, tree: &Tree, nodes: &[Id]) -> (Set, bool) {
        let dynamic = nodes.iter().any(|&call| match tree.k(call) {
            K::Call { args, .. } => {
                NAME_IMPORTERS.contains(&callee(tree, call))
                    && args
                        .first()
                        .is_some_and(|&a| !matches!(tree.k(a), K::Constant(_)))
            }
            _ => false,
        });
        if is_test_side(self.path) && !dynamic {
            return (Set::default(), false);
        }
        let names = nodes
            .iter()
            .filter_map(|&n| tree.str_const(n))
            .filter(|v| {
                MODULE_NAME.is_match(v)
                    && self.aliases.contains_key(*v)
                    && if is_test_side(self.path) {
                        dynamic
                    } else {
                        v.starts_with("tessera.")
                    }
            })
            .map(str::to_string)
            .collect();
        (names, dynamic)
    }

    fn tabled(&self, tree: &Tree, nodes: &[Id], bases: &Set) -> Set {
        let names: Set = nodes
            .iter()
            .filter_map(|&n| tree.str_const(n))
            .filter(|v| {
                !v.is_empty()
                    && !v.contains('/')
                    && v.chars().count() < 120
                    && MODULE_FILE.is_match(v)
            })
            .map(str::to_string)
            .collect();
        let mut found = Set::default();
        for base in bases {
            let trimmed = base.trim_end_matches('/');
            if !trimmed.contains('/')
                && ["", "src", "tests", "tools", "experiments", "docs"].contains(&trimmed)
            {
                continue;
            }
            for name in &names {
                for candidate in [format!("{base}{name}"), format!("{base}{name}.py")] {
                    if self.evidence.file_set.contains(&candidate) {
                        found.insert(candidate);
                    }
                }
            }
        }
        found
    }

    fn siblings(&self, tree: &Tree, nodes: &[Id]) -> Set {
        let mut found = Set::default();
        for &call in nodes {
            let K::Call { args, .. } = tree.k(call) else {
                continue;
            };
            if callee(tree, call) != "with_name" {
                continue;
            }
            if let Some(name) = args.first().and_then(|&a| tree.str_const(a)) {
                found.extend(
                    self.evidence
                        .files_by_name
                        .get(name)
                        .into_iter()
                        .flatten()
                        .cloned(),
                );
            }
        }
        found
    }

    fn built_paths(
        &mut self,
        tree: &Tree,
        nodes: &[Id],
        scanner: &Scanner,
        facts: &mut Facts,
    ) -> Result<Set> {
        let evidence = self.evidence;
        let text = |node: Id| -> Option<String> {
            match tree.k(node) {
                K::Constant(Const::Str(s)) => Some(s.clone()),
                K::JoinedStr { values } => Some(
                    values
                        .iter()
                        .map(|&v| tree.str_const(v).unwrap_or("*"))
                        .collect(),
                ),
                _ => None,
            }
        };
        let mut operands = FxHashSet::default();
        for &node in nodes {
            if let K::BinOp {
                left,
                op: pyast::Op::Div,
                right,
            } = tree.k(node)
            {
                operands.insert(*left);
                operands.insert(*right);
            }
        }
        let mut chains: Vec<(Id, Vec<Id>)> = Vec::new();
        for &node in nodes {
            match tree.k(node) {
                K::BinOp {
                    op: pyast::Op::Div, ..
                } => {
                    if operands.contains(&node) {
                        continue;
                    }
                    let mut rest = Vec::new();
                    let mut current = node;
                    while let K::BinOp {
                        left,
                        op: pyast::Op::Div,
                        right,
                    } = tree.k(current)
                    {
                        rest.push(*right);
                        current = *left;
                    }
                    rest.reverse();
                    chains.push((current, rest));
                }
                K::Call {
                    func,
                    args,
                    keywords,
                } if !args.is_empty() && keywords.is_empty() => {
                    let name = callee(tree, node);
                    if (name == "join" || name.is_empty()) && unparse_ends_path_join(tree, *func) {
                        chains.push((args[0], args[1..].to_vec()));
                    } else if let (true, K::Attribute { value, .. }) =
                        (name == "joinpath", tree.k(*func))
                    {
                        chains.push((*value, args.clone()));
                    }
                }
                _ => {}
            }
        }
        let scopes: FxHashMap<Id, usize> = if chains.is_empty() {
            FxHashMap::default()
        } else {
            scanner.references.iter().copied().collect()
        };
        let mut parents: Option<Vec<Option<Id>>> = None;
        let mut found = Set::default();
        for (base, rest) in &chains {
            let scope = tree
                .walk(*base)
                .into_iter()
                .find_map(|n| scopes.get(&n).copied())
                .unwrap_or(scanner.scope);
            let Some(values) = scanner.values(*base, scope, &mut Default::default()) else {
                continue;
            };
            if values.is_empty()
                || !values
                    .iter()
                    .all(|v| matches!(v, Value::Path(_) | Value::Str(_)))
            {
                continue;
            }
            let parts: Vec<Option<String>> = rest.iter().map(|&o| text(o)).collect();
            let tail = parts
                .iter()
                .map(|p| p.clone().unwrap_or_else(|| "*".into()))
                .collect::<Vec<_>>()
                .join("/");
            for value in &values {
                let value = match value {
                    Value::Path(p) => p.clone(),
                    Value::Str(s) => PPath::new(s),
                    _ => continue,
                };
                if !value.is_absolute() {
                    continue;
                }
                let Some(relative) = value.relative_to(&evidence.root) else {
                    continue;
                };
                let base_text = relative.to_string();
                if base_text != "." && evidence.directories.contains(&format!("{base_text}/")) {
                    facts.bases.insert(format!("{base_text}/"));
                }
                let pattern = if tail.is_empty() {
                    base_text.clone()
                } else {
                    normpath(&join(&base_text, &tail))
                };
                if !pattern.contains('*') {
                    if evidence.file_set.contains(&pattern) {
                        found.insert(pattern);
                    }
                    continue;
                }
                let literal = parts.iter().any(|p| {
                    p.as_deref()
                        .is_some_and(|p| !p.trim_matches('*').is_empty())
                });
                if !literal && base_text.matches('/').count() < 2 {
                    continue;
                }
                if pattern.starts_with("..") || pattern == "." || pattern == "*" {
                    continue;
                }
                let (directory, filename) = pattern.rsplit_once('/').unwrap_or(("", &pattern));
                if filename.trim_matches(['*', '?']).is_empty() && !directory.contains('/') {
                    self.weak.extend(evidence.matching(&pattern));
                    continue;
                }
                if pattern == format!("{CSRC}*") && rest.len() == 1 {
                    let parents = parents.get_or_insert_with(|| parent_map(tree, nodes));
                    if let Some(filenames) =
                        caller_file_list(tree, rest[0], parents, &scopes, scanner)?
                    {
                        let exact: Vec<String> =
                            filenames.iter().map(|f| format!("{CSRC}{f}")).collect();
                        if exact.iter().all(|e| evidence.file_set.contains(e)) {
                            facts.paths.extend(exact);
                            continue;
                        }
                    }
                    if caller_supplied_file_list(tree, rest[0], parents) {
                        continue;
                    }
                }
                found.extend(evidence.matching(&pattern));
            }
        }
        Ok(found)
    }
}

fn parent_map(tree: &Tree, nodes: &[Id]) -> Vec<Option<Id>> {
    let mut parents = vec![None; tree.nodes.len()];
    for &node in nodes {
        for child in tree.child_list(node) {
            parents[child as usize] = Some(node);
        }
    }
    parents
}

fn parent(parents: &[Option<Id>], node: Id) -> Result<Id> {
    parents[node as usize].ok_or_else(|| anyhow!("KeyError: node without a parent"))
}

fn caller_supplied_file_list(tree: &Tree, name: Id, parents: &[Option<Id>]) -> bool {
    let Some(comp) = parents[name as usize].and_then(|p| parents[p as usize]) else {
        return false;
    };
    let K::Name { id, .. } = tree.k(name) else {
        return false;
    };
    let K::Comp {
        kind: CompKind::List,
        generators,
        ..
    } = tree.k(comp)
    else {
        return false;
    };
    if generators.len() != 1 {
        return false;
    }
    let K::Comprehension { target, iter, .. } = tree.k(generators[0]) else {
        return false;
    };
    let mut function = Some(comp);
    while let Some(f) = function {
        if tree.is_function(f) {
            break;
        }
        function = parents[f as usize];
    }
    let Some(function) = function else {
        return false;
    };
    let (Some(target_id), K::Tuple { elts, .. }) = (tree.name_id(*target), tree.k(*iter)) else {
        return false;
    };
    if target_id != id {
        return false;
    }
    let K::FunctionDef { args, .. } = tree.k(function) else {
        return false;
    };
    let K::Arguments {
        posonly,
        args,
        kwonly,
        ..
    } = tree.k(*args)
    else {
        return false;
    };
    let parameters: Vec<&str> = posonly
        .iter()
        .chain(args)
        .chain(kwonly)
        .filter_map(|&a| {
            if let K::Arg { arg, .. } = tree.k(a) {
                Some(arg.as_str())
            } else {
                None
            }
        })
        .collect();
    elts.iter().any(|&e| matches!(tree.k(e), K::Starred { .. }))
        && elts.iter().all(|&e| match tree.k(e) {
            K::Constant(Const::Str(_)) => true,
            K::Starred { value, .. } => tree
                .name_id(*value)
                .is_some_and(|n| parameters.contains(&n)),
            _ => false,
        })
}

fn literal_iteration_source(
    tree: &Tree,
    expression: Id,
    parents: &[Option<Id>],
    scopes: &FxHashMap<Id, usize>,
    scanner: &Scanner,
) -> Result<Option<Id>> {
    let Some(id) = tree.name_id(expression) else {
        return Ok(matches!(
            tree.k(expression),
            K::Tuple { .. } | K::List { .. } | K::Set { .. }
        )
        .then_some(expression));
    };
    let scope = *scopes
        .get(&expression)
        .ok_or_else(|| anyhow!("KeyError: unscoped name {id}"))?;
    let bindings = scanner
        .binding_scope(scope, id, true)
        .map(|s| scanner.bindings(s, id))
        .unwrap_or(&[]);
    let [crate::scan::Binding::Node(sequence)] = bindings else {
        return Ok(None);
    };
    if !matches!(tree.k(*sequence), K::Tuple { .. }) {
        return Ok(None);
    }
    let assignment = parent(parents, *sequence)?;
    let targets = match tree.k(assignment) {
        K::Assign { targets, .. } => targets.clone(),
        K::AnnAssign { target, .. } => vec![*target],
        _ => return Ok(None),
    };
    if !matches!(
        tree.k(parent(parents, assignment)?),
        K::Module { .. } | K::FunctionDef { .. }
    ) || tree.line(assignment) >= tree.line(expression)
    {
        return Ok(None);
    }
    Ok(targets
        .iter()
        .any(|&t| tree.name_id(t) == Some(id))
        .then_some(*sequence))
}

fn caller_file_list(
    tree: &Tree,
    name: Id,
    parents: &[Option<Id>],
    scopes: &FxHashMap<Id, usize>,
    scanner: &Scanner,
) -> Result<Option<Vec<String>>> {
    let Some(name_id) = tree.name_id(name) else {
        return Ok(None);
    };
    let (mut child, mut owner) = (name, parent(parents, name)?);
    while is_expr(tree.k(owner)) || matches!(tree.k(owner), K::Keyword { .. }) {
        if matches!(tree.k(owner), K::Comp { .. } | K::Lambda { .. }) {
            break;
        }
        if let K::Attribute { attr, .. } = tree.k(owner)
            && !READ_METHODS.contains(&attr.as_str())
        {
            return Ok(None);
        }
        (child, owner) = (owner, parent(parents, owner)?);
    }
    if matches!(
        tree.k(owner),
        K::ExprStmt { .. }
            | K::Assign { .. }
            | K::AnnAssign { .. }
            | K::Assert { .. }
            | K::Return { .. }
    ) {
        (child, owner) = (owner, parent(parents, owner)?);
    }
    let for_loop = tree.nodes[owner as usize].is_async;
    let (loop_target, loop_iter, is_for) = match tree.k(owner) {
        K::For {
            target, iter, body, ..
        } if !for_loop && body.contains(&child) => (*target, *iter, true),
        K::Comp {
            kind: CompKind::List | CompKind::Dict,
            generators,
            ..
        } if generators.len() == 1 => {
            let K::Comprehension {
                target,
                iter,
                ifs,
                is_async,
            } = tree.k(generators[0])
            else {
                return Ok(None);
            };
            if !ifs.is_empty() || *is_async {
                return Ok(None);
            }
            (*target, *iter, false)
        }
        _ => return Ok(None),
    };
    let mut ancestor = owner;
    while let Some(up) = parents[ancestor as usize] {
        ancestor = up;
        if matches!(tree.k(up), K::Comp { .. } | K::For { .. } | K::While { .. }) {
            return Ok(None);
        }
    }
    let Some(sequence) = literal_iteration_source(tree, loop_iter, parents, scopes, scanner)?
    else {
        return Ok(None);
    };
    let sequence_elts = match tree.k(sequence) {
        K::Tuple { elts, .. } | K::List { elts, .. } | K::Set { elts } => elts.clone(),
        _ => return Ok(None),
    };
    let (names, items): (Vec<String>, Vec<Id>) = match tree.k(loop_target) {
        K::Name { id, .. } => {
            if id != name_id {
                return Ok(None);
            }
            (vec![id.clone()], sequence_elts)
        }
        K::Tuple { elts, .. } | K::List { elts, .. }
            if elts.iter().all(|&e| tree.name_id(e).is_some()) =>
        {
            let names: Vec<String> = elts
                .iter()
                .filter_map(|&e| tree.name_id(e).map(str::to_string))
                .collect();
            let unique: FxHashSet<&String> = names.iter().collect();
            if !names.iter().any(|n| n == name_id) || unique.len() != names.len() {
                return Ok(None);
            }
            let tuples_only = tree.name_id(loop_iter).is_some();
            let mut items = Vec::new();
            let index = names.iter().position(|n| n == name_id).unwrap_or(0);
            for &row in &sequence_elts {
                let row_elts = match tree.k(row) {
                    K::Tuple { elts, .. } => elts,
                    K::List { elts, .. } if !tuples_only => elts,
                    _ => return Ok(None),
                };
                if row_elts.len() != names.len()
                    || !row_elts
                        .iter()
                        .all(|&e| matches!(tree.k(e), K::Constant(_)))
                {
                    return Ok(None);
                }
                items.push(row_elts[index]);
            }
            (names, items)
        }
        _ => return Ok(None),
    };
    let mut bindings = vec![crate::scan::Binding::Unknown];
    if is_for && tree.name_id(loop_target).is_some() {
        bindings = match tree.k(loop_iter) {
            K::Tuple { elts, .. } | K::List { elts, .. } | K::Set { elts } => elts
                .iter()
                .map(|&e| crate::scan::Binding::Node(e))
                .collect(),
            _ => vec![crate::scan::Binding::Node(loop_iter)],
        };
    }
    let scope = *scopes
        .get(&name)
        .ok_or_else(|| anyhow!("KeyError: unscoped name {name_id}"))?;
    if !bindings.is_empty()
        && names.iter().any(|n| {
            scanner.binding_scope(scope, n, true) != Some(scope)
                || scanner.bindings(scope, n) != bindings.as_slice()
        })
    {
        return Ok(None);
    }
    let strings: Option<Vec<String>> = items
        .iter()
        .map(|&i| tree.str_const(i).map(|s| PPath::new(s).to_string()))
        .collect();
    Ok(strings)
}

/// A dump of every module's facts, sorted, for differential tests.
pub fn facts_record(evidence: &Evidence) -> serde_json::Value {
    let sorted = |set: &Set| {
        let mut v: Vec<&String> = set.iter().collect();
        v.sort();
        serde_json::json!(v)
    };
    let mut out = serde_json::Map::new();
    for path in &evidence.modules {
        let f = &evidence.facts[path];
        out.insert(
            path.clone(),
            serde_json::json!({
                "names": sorted(&f.names), "paths": sorted(&f.paths), "spec_files": sorted(&f.spec_files),
                "directories": sorted(&f.directories), "patterns": sorted(&f.patterns), "bases": sorted(&f.bases),
                "weak": sorted(&f.weak), "deferred": sorted(&f.deferred), "tabled": sorted(&f.tabled),
                "dynamic": f.dynamic, "launches": f.launches,
            }),
        );
    }
    let scripts: serde_json::Map<String, serde_json::Value> = evidence
        .scripts
        .iter()
        .map(|(k, (m, f))| (k.clone(), serde_json::json!([sorted(m), sorted(f)])))
        .collect();
    serde_json::json!({"facts": out, "scripts": scripts})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedent_and_splitlines_follow_python() {
        assert_eq!(dedent("  a\n    b\n  \n"), "a\n  b\n\n");
        assert_eq!(dedent("\ta\n  b"), "\ta\n  b");
        assert_eq!(splitlines("a\r\nb\rc\x0bd\n"), vec!["a", "b", "c", "d"]);
    }

    #[test]
    fn relative_imports_climb_like_python() {
        let tree =
            pyast::parse("from ..x import y\nfrom . import z\nfrom ..... import w\n").unwrap();
        let nodes = tree.walk(tree.root);
        let mut names: Vec<String> = statement_imports(&tree, &nodes, "src/tessera/a/b/c.py")
            .into_iter()
            .collect();
        names.sort();
        assert_eq!(names, vec!["tessera.a.b.z", "tessera.a.w", "tessera.a.x.y"]);
    }

    #[test]
    fn type_checking_imports_are_imports() {
        let tree = pyast::parse("from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from tessera.x import Y\n    import tessera.z\n").unwrap();
        let nodes = tree.walk(tree.root);
        let names = statement_imports(&tree, &nodes, "src/tessera/a.py");
        assert!(
            names.contains("tessera.x.Y")
                && names.contains("tessera.z")
                && names.contains("typing.TYPE_CHECKING")
        );
    }

    #[test]
    fn only_regular_files_are_read_and_links_are_followed() {
        use rustix::fs::{CWD, FileType, Mode, mknodat};
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("a.py");
        std::fs::write(&file, "x = 1\r\ny = 2\r").unwrap();
        assert_eq!(read_text(&file, false).unwrap(), "x = 1\ny = 2\n");
        let link = directory.path().join("link.py");
        std::os::unix::fs::symlink(&file, &link).unwrap();
        assert_eq!(read_text(&link, false).unwrap(), "x = 1\ny = 2\n");
        let fifo = directory.path().join("fifo.py");
        mknodat(CWD, &fifo, FileType::Fifo, Mode::RUSR | Mode::WUSR, 0).unwrap();
        assert!(
            read_text(&fifo, false)
                .unwrap_err()
                .to_string()
                .contains("not a regular file")
        );
        assert!(read_text(directory.path(), false).is_err());
    }

    #[test]
    fn a_relative_importer_name_that_ends_no_module_is_an_error_not_a_panic() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("src/tessera")).unwrap();
        std::fs::write(root.path().join("pyproject.toml"), "").unwrap();
        let source = "from importlib import import_module\nimport_module('.absent', __name__)\n";
        std::fs::write(root.path().join("src/tessera/a.py"), source).unwrap();
        let files = vec!["pyproject.toml".to_string(), "src/tessera/a.py".to_string()];
        let evidence = Evidence::new(root.path(), files).unwrap();
        assert_eq!(
            evidence.edges("src/tessera/a.py").unwrap_err().to_string(),
            "src/tessera/a.py imports \".absent\", and no repository module name ends in it (#2591)"
        );
    }

    #[test]
    fn the_error_is_that_of_the_first_failing_item_not_of_the_first_in_time() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let both = std::sync::Barrier::new(2);
        let failed: Result<Vec<()>> = pool.install(|| {
            ordered(&["first", "last"], |name| {
                both.wait();
                if *name == "first" {
                    // Only a collect that keeps the first error in time needs this pause.
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                bail!("{name}")
            })
        });
        assert_eq!(failed.unwrap_err().to_string(), "first");
    }

    #[test]
    fn module_aliases_cover_suffixes() {
        assert_eq!(
            module_aliases("src/tessera/a/__init__.py"),
            vec!["tessera.a"]
        );
        assert_eq!(
            module_aliases("experiments/x/bench.py"),
            vec!["experiments.x.bench", "x.bench", "bench"]
        );
    }

    #[test]
    fn unparse_suffix_matches_path_join() {
        let tree = pyast::parse("os.path.join(a, b)\nposixpath.join(a)\n'x'.join(a)\n").unwrap();
        let calls: Vec<Id> = tree
            .walk(tree.root)
            .into_iter()
            .filter(|&n| matches!(tree.k(n), K::Call { .. }))
            .collect();
        let ends: Vec<bool> = calls
            .iter()
            .map(|&c| {
                if let K::Call { func, .. } = tree.k(c) {
                    unparse_ends_path_join(&tree, *func)
                } else {
                    false
                }
            })
            .collect();
        assert_eq!(ends, vec![true, true, false]);
    }
}
