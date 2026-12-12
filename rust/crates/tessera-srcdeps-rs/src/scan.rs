//! `tessera._dev.source_dependencies`, function for function.
//!
//! Each function names the Python function it ports; read the two side by
//! side. A Python exception that `file_imports` catches is `Stop::Raise`; a
//! case whose Python result is not determined by the source (set order with a
//! NUL path, recursion limits, reprs this port does not render) is
//! `Stop::Decline`, and the caller then gives the whole batch to Python.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use crate::pypath::{PyPath, normpath};
use crate::tree::{Const, Ctx, Id, Kind, Op, Tree};

pub enum Stop {
    Decline(String),
    Raise,
}

pub type R<T> = Result<T, Stop>;

fn decline<T>(reason: impl Into<String>) -> R<T> {
    Err(Stop::Decline(reason.into()))
}

const LOADERS: [(&str, usize, &str, &str); 3] = [
    (
        "spec_from_file_location",
        1,
        "location",
        "importlib.util.spec_from_file_location",
    ),
    (
        "SourceFileLoader",
        1,
        "path",
        "importlib.machinery.SourceFileLoader",
    ),
    ("run_path", 0, "path_name", "runpy.run_path"),
];
const READ_METHODS: [&str; 3] = ["read_text", "read_bytes", "open"];
const ENUMERATIONS: [&str; 7] = [
    "glob", "iglob", "rglob", "iterdir", "listdir", "scandir", "walk",
];
const FILESYSTEM_OWNERS: [&str; 3] = ["os.", "glob.", "pathlib."];
const SOURCE_BUILTINS: [&str; 5] = ["exec", "eval", "compile", "execfile", "__import__"];
const SOURCE_ATTRIBUTES: [&str; 9] = [
    "run_path",
    "run_module",
    "spec_from_file_location",
    "SourceFileLoader",
    "SourcelessFileLoader",
    "exec_module",
    "source_to_code",
    "get_code",
    "compile_command",
];
const SOURCE_QUALIFIED: [(&str, &str); 2] = [("ast", "parse"), ("py_compile", "compile")];
const BUILTIN_VALUES: [&str; 6] = ["str", "sorted", "list", "tuple", "set", "open"];
const MAX_LINK_DEPTH: u32 = 40;
const LINK_SCAN_BUDGET: i64 = 20000;
/// Deepest `_values` recursion accepted; past it Python's own limit could decide.
const MAX_VALUES_DEPTH: usize = 200;

fn is_kind(name: &str) -> bool {
    LOADERS.iter().any(|l| l.0 == name)
        || READ_METHODS.contains(&name)
        || ENUMERATIONS.contains(&name)
}

fn rpartition(symbol: &str) -> (&str, &str) {
    symbol.rsplit_once('.').unwrap_or(("", symbol))
}

fn has_wildcard(text: &str) -> bool {
    text.contains(['*', '?', '['])
}

/// A scope binding: an expression, an import tuple, or `None`.
#[derive(Clone, Debug)]
pub enum Bind {
    Node(Id),
    Symbol(String),
    Qualified(String),
    Null,
    /// The synthesized `ast.Constant(str(path))` bound to `__file__`.
    File(String),
}

pub struct Scope {
    pub parent: Option<usize>,
    class_body: bool,
    comprehension: bool,
    pub bindings: HashMap<String, Vec<Bind>>,
}

impl Scope {
    fn push(&mut self, name: &str, value: Bind) {
        self.bindings
            .entry(name.to_owned())
            .or_default()
            .push(value);
    }
}

/// `_Scanner`: the lexical facts of one file.
pub struct Scanner<'t> {
    pub tree: &'t Tree,
    module: Option<String>,
    path_is_package: bool,
    pub scopes: Vec<Scope>,
    current: usize,
    pub calls: Vec<(Id, usize)>,
    pub functions: HashMap<String, Vec<Id>>,
    aliases: HashMap<String, BTreeSet<String>>,
    alias_targets: HashMap<String, BTreeSet<String>>,
}

impl<'t> Scanner<'t> {
    pub fn scan(tree: &'t Tree, path: &str, module: Option<String>) -> Self {
        let mut scanner = Scanner {
            tree,
            module,
            path_is_package: PyPath::parse(path)
                .tail()
                .last()
                .is_some_and(|n| n == "__init__.py"),
            scopes: Vec::new(),
            current: 0,
            calls: Vec::new(),
            functions: HashMap::new(),
            aliases: HashMap::new(),
            alias_targets: HashMap::new(),
        };
        scanner.new_scope(None, false, false);
        scanner.scopes[0].push("__file__", Bind::File(path.to_owned()));
        scanner.visit(tree.root);
        scanner
    }

    fn new_scope(&mut self, parent: Option<usize>, class_body: bool, comprehension: bool) -> usize {
        self.scopes.push(Scope {
            parent,
            class_body,
            comprehension,
            bindings: HashMap::new(),
        });
        self.scopes.len() - 1
    }

    fn kind(&self, id: Id) -> &'t Kind {
        &self.tree.nodes[id].kind
    }

    fn bind_here(&mut self, name: &str, value: Bind) {
        let scope = self.current;
        self.scopes[scope].push(name, value);
    }

    /// `ast.walk`: every node under `id`, itself included.
    fn walk(&self, id: Id) -> Vec<Id> {
        let mut out = vec![id];
        let mut index = 0;
        while index < out.len() {
            out.extend(self.tree.nodes[out[index]].children.iter().copied());
            index += 1;
        }
        out
    }

    /// `_Scope.bind` in scope `scope`.
    fn bind(&mut self, scope: usize, target: Id, value: Bind, delete: bool) {
        match self.kind(target) {
            Kind::Name { id, ctx } if delete || *ctx == Ctx::Store => {
                self.scopes[scope].push(id, value);
            }
            Kind::Seq {
                class: "Tuple" | "List",
                elts,
                ..
            } => {
                for &item in elts {
                    self.bind(scope, item, value.clone(), delete);
                }
            }
            Kind::Starred => self.bind(scope, self.tree.nodes[target].children[0], value, delete),
            _ => {}
        }
    }

    fn bind_iteration(&mut self, target: Id, iterable: Id) {
        let scope = self.current;
        if let (Kind::Name { .. }, Kind::Seq { elts, .. }) =
            (self.kind(target), self.kind(iterable))
        {
            for element in elts.clone() {
                self.bind(scope, target, Bind::Node(element), false);
            }
        } else {
            let value = if matches!(self.kind(target), Kind::Name { .. }) {
                Bind::Node(iterable)
            } else {
                Bind::Null
            };
            self.bind(scope, target, value, false);
        }
    }

    fn generic_visit(&mut self, id: Id) {
        for child in self.tree.nodes[id].children.clone() {
            self.visit(child);
        }
    }

    fn assign(&mut self, target: Id, value: Option<Id>) {
        self.visit(target);
        self.bind(
            self.current,
            target,
            value.map_or(Bind::Null, Bind::Node),
            false,
        );
        if let Kind::Name { id: name, .. } = self.kind(target) {
            match value.map(|v| self.kind(v)) {
                Some(Kind::Name { id, .. }) => {
                    self.alias_targets
                        .entry(id.clone())
                        .or_default()
                        .insert(name.clone());
                }
                Some(Kind::Attribute { attr, .. }) if is_kind(attr) => {
                    self.aliases
                        .entry(name.clone())
                        .or_default()
                        .insert(attr.clone());
                }
                _ => {}
            }
        }
    }

    fn visit(&mut self, id: Id) {
        match self.kind(id) {
            Kind::Import { names } => {
                for alias in names {
                    if let Kind::Alias { name, asname } = self.kind(*alias) {
                        let first = name.split('.').next().unwrap_or_default();
                        let bound = asname.as_deref().unwrap_or(first);
                        self.bind_here(
                            bound,
                            Bind::Symbol(if asname.is_some() {
                                name.clone()
                            } else {
                                first.to_owned()
                            }),
                        );
                    }
                }
            }
            Kind::ImportFrom {
                module,
                names,
                level,
            } => self.visit_import_from(module.as_deref(), names, *level),
            Kind::Assign { targets, value } => {
                for target in targets {
                    self.assign(*target, Some(*value));
                }
                self.visit(*value);
            }
            Kind::AnnAssign {
                target,
                annotation,
                value,
            } => {
                self.assign(*target, *value);
                self.visit(*annotation);
                if let Some(value) = value {
                    self.visit(*value);
                }
            }
            Kind::AugAssign { target, value } => {
                self.bind(self.current, *target, Bind::Null, false);
                self.visit(*target);
                self.visit(*value);
            }
            Kind::NamedExpr { target, value } => {
                let mut scope = self.current;
                while self.scopes[scope].comprehension {
                    scope = self.scopes[scope]
                        .parent
                        .expect("a comprehension scope has a parent");
                }
                let bound = if scope == self.current {
                    Bind::Node(*value)
                } else {
                    Bind::Null
                };
                self.bind(scope, *target, bound, false);
                self.visit(*value);
            }
            Kind::For { target, iter, .. } => {
                self.bind_iteration(*target, *iter);
                self.generic_visit(id);
            }
            Kind::With { items, .. } => {
                for item in items {
                    if let Kind::WithItem {
                        optional_vars: Some(vars),
                    } = self.kind(*item)
                    {
                        self.bind(self.current, *vars, Bind::Null, false);
                    }
                }
                self.generic_visit(id);
            }
            Kind::ExceptHandler { name } => {
                if let Some(name) = name {
                    self.bind_here(name, Bind::Null);
                }
                self.generic_visit(id);
            }
            Kind::Global { names, nonlocal } => {
                for name in names {
                    self.bind_here(name, Bind::Null);
                    let mut parent = self.scopes[self.current].parent;
                    while let Some(p) = parent {
                        let scope = &self.scopes[p];
                        let may_bind = if *nonlocal {
                            scope.parent.is_some() && !scope.class_body
                        } else {
                            scope.bindings.contains_key(name) || scope.parent.is_none()
                        };
                        if may_bind {
                            self.scopes[p].push(name, Bind::Null);
                        }
                        parent = self.scopes[p].parent;
                    }
                }
            }
            Kind::Delete { targets } => {
                for target in targets {
                    self.bind(self.current, *target, Bind::Null, true);
                    self.visit(*target);
                }
            }
            Kind::MatchCase { pattern } => {
                for node in self.walk(*pattern) {
                    match self.kind(node) {
                        Kind::MatchAs { name: Some(name) }
                        | Kind::MatchStar { name: Some(name) }
                        | Kind::MatchMapping { rest: Some(name) } => {
                            self.bind_here(name, Bind::Null);
                        }
                        _ => {}
                    }
                }
                self.generic_visit(id);
            }
            Kind::FunctionDef { .. } | Kind::Lambda { .. } => self.nested(id, false),
            Kind::ClassDef { .. } => self.nested(id, true),
            Kind::Call { .. } => {
                self.calls.push((id, self.current));
                self.generic_visit(id);
            }
            Kind::Comp { generators, .. } => {
                let prior = self.current;
                self.current = self.new_scope(Some(prior), false, true);
                for generator in generators {
                    if let Kind::Comprehension { target } = self.kind(*generator) {
                        self.bind(self.current, *target, Bind::Null, false);
                    }
                }
                self.generic_visit(id);
                self.current = prior;
            }
            _ => self.generic_visit(id),
        }
    }

    fn visit_import_from(&mut self, module: Option<&str>, names: &[Id], level: u32) {
        let mut prefix = module.map(str::to_owned);
        if level > 0
            && let Some(own) = &self.module
        {
            let package = if self.path_is_package {
                own.as_str()
            } else {
                own.rsplit_once('.').map_or("", |p| p.0)
            };
            let mut parts: Vec<&str> = if package.is_empty() {
                Vec::new()
            } else {
                package.split('.').collect()
            };
            let climb = level as i64 - 1;
            if climb != 0 {
                // Python's parts[:len(parts) - climb], a negative end included.
                let count = parts.len() as i64;
                let end = count - climb;
                let end = if end < 0 {
                    (count + end).max(0)
                } else {
                    end.min(count)
                };
                parts.truncate(end as usize);
            }
            parts.extend(module);
            prefix = Some(parts.join("."));
        }
        for alias in names {
            let Kind::Alias { name, asname } = self.kind(*alias) else {
                continue;
            };
            let bound = asname.as_deref().unwrap_or(name);
            if is_kind(name) {
                self.aliases
                    .entry(bound.to_owned())
                    .or_default()
                    .insert(name.clone());
            }
            let value = match &prefix {
                Some(prefix) if !prefix.is_empty() && (level == 0 || self.module.is_some()) => {
                    let symbol = format!("{prefix}.{name}");
                    if level > 0 {
                        Bind::Qualified(symbol)
                    } else {
                        Bind::Symbol(symbol)
                    }
                }
                _ => Bind::Null,
            };
            self.bind_here(bound, value);
        }
    }

    /// `_Scanner._nested`.
    fn nested(&mut self, id: Id, class_body: bool) {
        let prior = self.current;
        let node = self.kind(id);
        let empty: &[Id] = &[];
        let (name, decorators, arguments, returns, type_params, bases, keywords, body) = match node
        {
            Kind::FunctionDef {
                name,
                args,
                body,
                decorators,
                returns,
                type_params,
                ..
            } => (
                Some(name),
                decorators.as_slice(),
                Some(*args),
                *returns,
                type_params.as_slice(),
                empty,
                empty,
                body.clone(),
            ),
            Kind::Lambda { args, body } => (
                None,
                empty,
                Some(*args),
                None,
                empty,
                empty,
                empty,
                vec![*body],
            ),
            Kind::ClassDef {
                name,
                bases,
                keywords,
                body,
                decorators,
            } => (
                Some(name),
                decorators.as_slice(),
                None,
                None,
                empty,
                bases.as_slice(),
                keywords.as_slice(),
                body.clone(),
            ),
            _ => unreachable!("nested is called for definitions only"),
        };
        for expression in decorators {
            self.visit(*expression);
        }
        let mut parameters: Vec<Id> = Vec::new();
        let mut defaults: Vec<Id> = Vec::new();
        if let Some(arguments) = arguments
            && let Kind::Arguments {
                posonly,
                args,
                vararg,
                kwonly,
                kw_defaults,
                kwarg,
                defaults: positional,
            } = self.kind(arguments)
        {
            defaults = positional
                .iter()
                .copied()
                .chain(kw_defaults.iter().flatten().copied())
                .collect();
            for expression in &defaults {
                self.visit(*expression);
            }
            let annotation_scope = self.new_scope(Some(prior), false, false);
            for parameter in type_params {
                if let Kind::TypeParam { name, .. } = self.kind(*parameter) {
                    self.scopes[annotation_scope].push(name, Bind::Null);
                }
            }
            self.current = annotation_scope;
            parameters = posonly
                .iter()
                .chain(args)
                .chain(kwonly)
                .copied()
                .chain(*vararg)
                .chain(*kwarg)
                .collect();
            for parameter in &parameters {
                if let Kind::Arg {
                    annotation: Some(annotation),
                    ..
                } = self.kind(*parameter)
                {
                    self.visit(*annotation);
                }
            }
            if let Some(returns) = returns {
                self.visit(returns);
            }
            self.current = prior;
        }
        for expression in bases {
            self.visit(*expression);
        }
        for keyword in keywords {
            if let Kind::Keyword { value, .. } = self.kind(*keyword) {
                self.visit(*value);
            }
        }
        let module_level = self.module.is_some() && self.scopes[prior].parent.is_none();
        if let (true, Kind::FunctionDef { name, .. }) = (module_level, node) {
            self.functions.entry(name.clone()).or_default().push(id);
        }
        if let Some(name) = name {
            let value = match (&self.module, module_level) {
                (Some(module), true) => Bind::Qualified(format!("{module}.{name}")),
                _ => Bind::Null,
            };
            self.scopes[prior].push(name, value);
        }
        let parent = if self.scopes[prior].class_body && !class_body {
            self.scopes[prior].parent
        } else {
            Some(prior)
        };
        self.current = self.new_scope(parent, class_body, false);
        if arguments.is_some() {
            for parameter in &parameters {
                if let Kind::Arg { name, .. } = self.kind(*parameter) {
                    self.bind_here(name, Bind::Null);
                }
            }
            let annotations = parameters.iter().filter_map(|p| match self.kind(*p) {
                Kind::Arg { annotation, .. } => *annotation,
                _ => None,
            });
            let expressions: Vec<Id> = defaults.iter().copied().chain(annotations).collect();
            for expression in expressions {
                if !matches!(self.kind(expression), Kind::Constant(_) | Kind::Name { .. }) {
                    for node in self.walk(expression) {
                        if let Kind::Arg { name, .. } = self.kind(node) {
                            self.bind_here(name, Bind::Null);
                        }
                    }
                }
            }
        }
        for statement in body {
            self.visit(statement);
        }
        self.current = prior;
    }

    /// `_Scope.binding_scope`.
    pub fn binding_scope(&self, scope: usize, name: &str, exact: bool) -> Option<usize> {
        let mut here = Some(scope);
        while let Some(s) = here {
            if exact && self.scopes[s].bindings.contains_key("*") {
                return None;
            }
            if self.scopes[s].bindings.contains_key(name) {
                return Some(s);
            }
            here = self.scopes[s].parent;
        }
        None
    }
}

/// A value `_values` can establish. `Int` equality ignores the bool flag,
/// as `True == 1` does in a Python set.
#[derive(Clone, Debug)]
pub enum Val {
    Str(String),
    Int(i64, bool),
    Path(PyPath),
    Symbol(String),
    Reader(PyPath),
}

impl PartialEq for Val {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Val::Str(a), Val::Str(b)) | (Val::Symbol(a), Val::Symbol(b)) => a == b,
            (Val::Int(a, _), Val::Int(b, _)) => a == b,
            (Val::Path(a), Val::Path(b)) | (Val::Reader(a), Val::Reader(b)) => a == b,
            _ => false,
        }
    }
}

/// A Python set: insertion order, first equal element kept.
#[derive(Clone, Debug, Default)]
pub struct Set(pub Vec<Val>);

impl Set {
    fn one(value: Val) -> Self {
        Set(vec![value])
    }
    fn add(&mut self, value: Val) {
        if !self.0.contains(&value) {
            self.0.push(value);
        }
    }
    fn extend(&mut self, values: impl IntoIterator<Item = Val>) {
        for value in values {
            self.add(value);
        }
    }
    fn paths(&self) -> Option<Vec<PyPath>> {
        self.0
            .iter()
            .map(|v| {
                if let Val::Path(p) = v {
                    Some(p.clone())
                } else {
                    None
                }
            })
            .collect()
    }
    fn strs(&self) -> Option<Vec<String>> {
        self.0
            .iter()
            .map(|v| {
                if let Val::Str(s) = v {
                    Some(s.clone())
                } else {
                    None
                }
            })
            .collect()
    }
    fn count_paths(&self) -> usize {
        self.0.iter().filter(|v| matches!(v, Val::Path(_))).count()
    }
}

/// What `_values` is asked about: an AST node, a binding, or Python's `None`.
#[derive(Clone, Copy)]
enum Ex<'a> {
    Node(Id),
    Bind(&'a Bind),
    Null,
}

/// The persistent `visiting` frozenset of (scope, name) keys.
#[derive(Clone, Default)]
struct Visiting(Option<Rc<(usize, String, Visiting)>>);

impl Visiting {
    fn contains(&self, scope: usize, name: &str) -> bool {
        let mut here = &self.0;
        while let Some(link) = here {
            if link.0 == scope && link.1 == name {
                return true;
            }
            here = &link.2.0;
        }
        false
    }
    fn with(&self, scope: usize, name: &str) -> Self {
        Visiting(Some(Rc::new((scope, name.to_owned(), self.clone()))))
    }
}

type Refused<'a> = Option<&'a mut usize>;
type Links<'a> = Option<&'a mut BTreeSet<PyPath>>;

fn count(refused: &mut Refused, n: usize) {
    if let Some(r) = refused.as_deref_mut() {
        *r += n;
    }
}

/// A path the filesystem may be asked about. A NUL makes CPython raise a
/// `ValueError` whose effect depends on set order, so it is declined.
fn os_path(path: &PyPath) -> R<String> {
    let text = path.to_string();
    if text.contains('\0') {
        return decline("a filesystem path holds a NUL");
    }
    Ok(text)
}

fn utf8(name: std::ffi::OsString) -> R<String> {
    name.into_string()
        .or_else(|_| decline("a filesystem name is not UTF-8"))
}

/// `Path.is_dir()`: the ignored errors give false; any other raises.
fn is_dir(path: &PyPath) -> R<bool> {
    match std::fs::metadata(os_path(path)?) {
        Ok(meta) => Ok(meta.is_dir()),
        Err(e) if matches!(e.raw_os_error(), Some(2 | 20 | 9 | 40)) => Ok(false),
        Err(_) => Err(Stop::Raise),
    }
}

/// `fnmatch.translate(pattern)` matched in full, for patterns without `[`.
fn fnmatch(pattern: &[char], name: &[char]) -> bool {
    match pattern.split_first() {
        None => name.is_empty(),
        Some(('*', rest)) => (0..=name.len()).any(|skip| fnmatch(rest, &name[skip..])),
        Some(('?', rest)) => !name.is_empty() && fnmatch(rest, &name[1..]),
        Some((c, rest)) => name.first() == Some(c) && fnmatch(rest, &name[1..]),
    }
}

/// Python's `repr` of an ASCII `str`.
fn repr(text: &str) -> R<String> {
    if !text.is_ascii() {
        return decline("repr of a non-ASCII string");
    }
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => out.extend(['\\', c]),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    Ok(out)
}

/// `str(value)`.
fn py_str(value: &Val) -> R<String> {
    Ok(match value {
        Val::Str(s) => s.clone(),
        Val::Int(1, true) => "True".into(),
        Val::Int(0, true) => "False".into(),
        Val::Int(i, _) => i.to_string(),
        Val::Path(p) => p.to_string(),
        Val::Symbol(s) => format!("('symbol', {})", repr(s)?),
        Val::Reader(p) => format!("('file_reader', PosixPath({}))", repr(&p.to_string())?),
    })
}

/// What `source_execution_modules` and `file_imports` give one file.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct FileResult {
    pub found: BTreeSet<String>,
    pub unknown: bool,
    pub unplaced: bool,
    pub unnamed: Vec<u32>,
}

/// The tree root `file_imports` places paths in, with the scanner of one file.
pub struct Resolver<'s, 't> {
    pub scanner: &'s Scanner<'t>,
    base: PyPath,
    depth: usize,
}

impl<'s, 't> Resolver<'s, 't> {
    pub fn new(scanner: &'s Scanner<'t>, root: &str) -> Self {
        Resolver {
            scanner,
            base: PyPath::parse(&normpath(root)),
            depth: 0,
        }
    }

    fn kind(&self, id: Id) -> &'t Kind {
        &self.scanner.tree.nodes[id].kind
    }

    /// `_resolve_within_root`.
    fn resolve_within_root(
        &self,
        path: &PyPath,
        budget: &mut u32,
        links: &mut Links,
    ) -> R<Option<PyPath>> {
        let absolute = if path.is_absolute() {
            path.clone()
        } else {
            self.base.join(path)
        };
        let (parts, prefix) = (absolute.parts(), self.base.parts());
        if parts.len() < prefix.len() || parts[..prefix.len()] != prefix[..] {
            return Ok(None);
        }
        let rest: Vec<String> = parts[prefix.len()..]
            .iter()
            .map(|p| (*p).to_owned())
            .collect();
        self.walk_within_root(self.base.clone(), &rest, budget, links)
    }

    /// `_walk_within_root`.
    fn walk_within_root(
        &self,
        mut current: PyPath,
        parts: &[String],
        budget: &mut u32,
        links: &mut Links,
    ) -> R<Option<PyPath>> {
        for part in parts {
            if part.is_empty() || part == "." {
                continue;
            }
            if part == ".." {
                if current == self.base {
                    return Ok(None);
                }
                current = current.parent();
                continue;
            }
            let candidate = current.join(&PyPath::parse(part));
            // A NUL makes Python's readlink raise ValueError, which the walk
            // treats like "not a link": the name stands.
            let text = candidate.to_string();
            let link = (!text.contains('\0'))
                .then(|| std::fs::read_link(&text).ok())
                .flatten();
            let Some(link) = link else {
                current = candidate;
                continue;
            };
            if let Some(links) = links.as_deref_mut() {
                links.insert(candidate);
            }
            if *budget == 0 {
                return Ok(None);
            }
            *budget -= 1;
            let target = PyPath::parse(&utf8(link.into_os_string())?);
            let next = if target.is_absolute() {
                self.resolve_within_root(&target, budget, links)?
            } else {
                let tail: Vec<String> = target.tail().to_vec();
                self.walk_within_root(current, &tail, budget, links)?
            };
            match next {
                Some(next) => current = next,
                None => return Ok(None),
            }
        }
        Ok(Some(current))
    }

    /// `_place`.
    fn place(
        &self,
        paths: &[PyPath],
        refused: &mut Refused,
        links: &mut Links,
    ) -> R<Option<Vec<PyPath>>> {
        let mut resolved: Vec<PyPath> = Vec::new();
        for path in paths {
            match self.resolve_within_root(path, &mut MAX_LINK_DEPTH.clone(), links)? {
                None => {
                    count(refused, 1);
                    return Ok(None);
                }
                Some(within) => {
                    if !resolved.contains(&within) {
                        resolved.push(within);
                    }
                }
            }
        }
        Ok(Some(resolved))
    }

    /// `_values`.
    fn values(
        &mut self,
        node: Ex,
        scope: usize,
        visiting: &Visiting,
        refused: &mut Refused,
        links: &mut Links,
    ) -> R<Option<Set>> {
        self.depth += 1;
        if self.depth > MAX_VALUES_DEPTH {
            return decline(
                "value resolution deeper than the Python reference's recursion headroom",
            );
        }
        let result = self.values_inner(node, scope, visiting, refused, links);
        self.depth -= 1;
        result
    }

    fn values_inner(
        &mut self,
        node: Ex,
        scope: usize,
        visiting: &Visiting,
        refused: &mut Refused,
        links: &mut Links,
    ) -> R<Option<Set>> {
        let id = match node {
            Ex::Null => return Ok(None),
            Ex::Bind(Bind::Symbol(s)) => return Ok(Some(Set::one(Val::Symbol(s.clone())))),
            Ex::Bind(Bind::Qualified(_) | Bind::Null) => return Ok(None),
            Ex::Bind(Bind::File(path)) => return Ok(Some(Set::one(Val::Str(path.clone())))),
            Ex::Bind(&Bind::Node(id)) | Ex::Node(id) => id,
        };
        match self.kind(id) {
            Kind::Constant(Const::Str(s)) => Ok(Some(Set::one(Val::Str(s.clone())))),
            Kind::Constant(Const::Int(i, flag)) => Ok(Some(Set::one(Val::Int(*i, *flag)))),
            Kind::Constant(Const::Big) => decline("an int literal beyond i64"),
            Kind::Name { id: name, .. } => {
                let Some(here) = self.scanner.binding_scope(scope, name, false) else {
                    return Ok(BUILTIN_VALUES
                        .contains(&name.as_str())
                        .then(|| Set::one(Val::Symbol(format!("builtins.{name}")))));
                };
                if visiting.contains(here, name) {
                    return Ok(None);
                }
                let inner = visiting.with(here, name);
                let mut result = Set::default();
                let scanner = self.scanner;
                for expression in &scanner.scopes[here].bindings[name.as_str()] {
                    match self.values(Ex::Bind(expression), here, &inner, refused, links)? {
                        None => return Ok(None),
                        Some(values) => result.extend(values.0),
                    }
                }
                Ok(Some(result))
            }
            Kind::Attribute { value, attr } => {
                let Some(values) =
                    self.values(Ex::Node(*value), scope, visiting, refused, links)?
                else {
                    return Ok(None);
                };
                let mut result = Set::default();
                for value in values.0 {
                    match value {
                        Val::Symbol(s) => result.add(Val::Symbol(format!("{s}.{attr}"))),
                        Val::Path(p) if attr == "parent" => result.add(Val::Path(p.parent())),
                        Val::Path(p) if READ_METHODS.contains(&attr.as_str()) => {
                            result.add(Val::Reader(p))
                        }
                        _ => return Ok(None),
                    }
                }
                Ok(Some(result))
            }
            Kind::Subscript { value, slice } => {
                let Kind::Attribute { value: owner, attr } = self.kind(*value) else {
                    return Ok(None);
                };
                if attr != "parents" {
                    return Ok(None);
                }
                let paths = self.values(Ex::Node(*owner), scope, visiting, refused, links)?;
                let indices = self.values(Ex::Node(*slice), scope, visiting, refused, links)?;
                let (Some(paths), Some(indices)) = (paths, indices) else {
                    return Ok(None);
                };
                let Some(paths) = paths.paths() else {
                    return Ok(None);
                };
                let indices: Option<Vec<i64>> = indices
                    .0
                    .iter()
                    .map(|v| {
                        if let Val::Int(i, _) = v {
                            Some(*i)
                        } else {
                            None
                        }
                    })
                    .collect();
                let Some(indices) = indices else {
                    return Ok(None);
                };
                let mut result = Set::default();
                for path in &paths {
                    for index in &indices {
                        match path.ancestor(*index) {
                            Some(parent) => result.add(Val::Path(parent)),
                            None => return Ok(None),
                        }
                    }
                }
                Ok(Some(result))
            }
            Kind::BinOp { left, op, right } => {
                let left = self.values(Ex::Node(*left), scope, visiting, refused, links)?;
                let right = self.values(Ex::Node(*right), scope, visiting, refused, links)?;
                let (Some(left), Some(right)) = (left, right) else {
                    return Ok(None);
                };
                let mut result = Set::default();
                for a in &left.0 {
                    for b in &right.0 {
                        match (op, a, b) {
                            (Op::Div, Val::Path(a), Val::Str(b)) => {
                                result.add(Val::Path(a.join_str(b)))
                            }
                            (Op::Div, Val::Path(a), Val::Path(b)) => {
                                result.add(Val::Path(a.join(b)))
                            }
                            (Op::Add, Val::Str(a), Val::Str(b)) => {
                                result.add(Val::Str(format!("{a}{b}")))
                            }
                            _ => return Ok(None),
                        }
                    }
                }
                Ok(Some(result))
            }
            Kind::Call {
                func,
                args,
                keywords,
            } => self.call_values(*func, args, keywords, scope, visiting, refused, links),
            _ => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn call_values(
        &mut self,
        func: Id,
        args: &[Id],
        keywords: &[Id],
        scope: usize,
        visiting: &Visiting,
        refused: &mut Refused,
        links: &mut Links,
    ) -> R<Option<Set>> {
        if let Kind::Attribute { value, attr } = self.kind(func)
            && ["resolve", "glob", "rglob", "joinpath"].contains(&attr.as_str())
        {
            let paths = self.values(Ex::Node(*value), scope, visiting, refused, links)?;
            let Some(paths) = paths.and_then(|p| p.paths()) else {
                return Ok(None);
            };
            if attr == "resolve" && args.is_empty() && keywords.is_empty() {
                return Ok(self
                    .place(&paths, refused, links)?
                    .map(|p| Set(p.into_iter().map(Val::Path).collect())));
            }
            if args.len() == 1 && keywords.is_empty() {
                let arguments = self.values(Ex::Node(args[0]), scope, visiting, refused, links)?;
                let Some(arguments) = arguments.and_then(|a| a.strs()) else {
                    return Ok(None);
                };
                if attr == "joinpath" {
                    let mut result = Set::default();
                    for path in &paths {
                        for argument in &arguments {
                            result.add(Val::Path(path.join_str(argument)));
                        }
                    }
                    return Ok(Some(result));
                }
                let Some(bases) = self.place(&paths, refused, links)? else {
                    return Ok(None);
                };
                if arguments.iter().any(|a| a.ends_with('/')) {
                    count(refused, bases.len());
                    return Ok(None);
                }
                let single = |a: &String| {
                    PyPath::parse(a).parts().len() == 1
                        && a != "."
                        && a != ".."
                        && !a.contains("**")
                };
                if attr == "glob" && arguments.iter().all(single) {
                    let mut result = Set::default();
                    for base in &bases {
                        for argument in &arguments {
                            for item in self.glob(base, argument)? {
                                result.add(Val::Path(item));
                            }
                        }
                    }
                    return Ok(Some(result));
                }
            }
            return Ok(None);
        }
        let functions = self.values(Ex::Node(func), scope, visiting, refused, links)?;
        let Some(functions) = functions else {
            return Ok(None);
        };
        if args.len() != 1 || !keywords.is_empty() {
            return Ok(None);
        }
        let Some(arguments) = self.values(Ex::Node(args[0]), scope, visiting, refused, links)?
        else {
            return Ok(None);
        };
        let mut result = Set::default();
        for function in &functions.0 {
            let Val::Symbol(symbol) = function else {
                return Ok(None);
            };
            match symbol.as_str() {
                "pathlib.Path"
                    if arguments
                        .0
                        .iter()
                        .all(|a| matches!(a, Val::Str(_) | Val::Path(_))) =>
                {
                    for argument in &arguments.0 {
                        result.add(Val::Path(match argument {
                            Val::Str(s) => PyPath::parse(s),
                            Val::Path(p) => p.clone(),
                            _ => unreachable!(),
                        }));
                    }
                }
                "builtins.str" => {
                    for argument in &arguments.0 {
                        result.add(Val::Str(py_str(argument)?));
                    }
                }
                "builtins.sorted" | "builtins.list" | "builtins.tuple" | "builtins.set" => {
                    result.extend(arguments.0.iter().cloned())
                }
                _ => return Ok(None),
            }
        }
        Ok(Some(result))
    }

    /// `Path.glob` for one relative component with no `**`, as CPython 3.12 runs it.
    fn glob(&self, base: &PyPath, argument: &str) -> R<Vec<PyPath>> {
        let parsed = PyPath::parse(argument);
        let pattern = &parsed.tail()[0];
        if pattern.contains('[') {
            return decline("a glob bracket expression");
        }
        if !is_dir(base)? {
            return Ok(Vec::new());
        }
        let Ok(entries) = std::fs::read_dir(os_path(base)?) else {
            return Ok(Vec::new());
        };
        let pattern: Vec<char> = pattern.chars().collect();
        let mut found = Vec::new();
        for entry in entries {
            let Ok(entry) = entry else {
                return Ok(Vec::new());
            };
            let name = utf8(entry.file_name())?;
            if fnmatch(&pattern, &name.chars().collect::<Vec<_>>()) {
                found.push(base.join_str(&name));
            }
        }
        Ok(found)
    }

    /// `_scan_children`.
    #[allow(clippy::too_many_arguments)]
    fn scan_children(
        &self,
        directories: &[PyPath],
        recursive: bool,
        links: &mut Links,
        found: &mut BTreeSet<PyPath>,
        budget: &mut i64,
        refused: &mut Refused,
    ) -> R<Option<Vec<PyPath>>> {
        let mut seen: HashSet<PyPath> = directories.iter().cloned().collect();
        let mut reached: Vec<PyPath> = if recursive {
            directories.to_vec()
        } else {
            Vec::new()
        };
        let mut pending: Vec<PyPath> = directories.to_vec();
        while let Some(directory) = pending.pop() {
            let Ok(listing) = std::fs::read_dir(os_path(&directory)?) else {
                continue;
            };
            let Ok(entries) = listing.collect::<Result<Vec<_>, _>>() else {
                continue;
            };
            *budget -= entries.len() as i64;
            if *budget < 0 {
                return Ok(None);
            }
            for entry in entries {
                let path = directory.join_str(&utf8(entry.file_name())?);
                let Ok(kind) = entry.file_type() else {
                    continue;
                };
                let target = if kind.is_symlink() {
                    let placed = self.place(std::slice::from_ref(&path), refused, links)?;
                    let Some(target) = placed.and_then(|p| p.into_iter().next()) else {
                        continue;
                    };
                    found.insert(target.clone());
                    if !is_dir(&target)? {
                        continue;
                    }
                    target
                } else if kind.is_dir() {
                    path
                } else {
                    continue;
                };
                if !seen.insert(target.clone()) {
                    continue;
                }
                reached.push(target.clone());
                if recursive {
                    pending.push(target);
                }
            }
        }
        Ok(Some(reached))
    }

    /// `_wildcard_link_dirs`.
    fn wildcard_link_dirs(
        &self,
        start: PyPath,
        components: &[String],
        links: &mut Links,
        refused: &mut Refused,
    ) -> R<Option<BTreeSet<PyPath>>> {
        let mut found = BTreeSet::new();
        let mut frontier = vec![start];
        let mut budget = LINK_SCAN_BUDGET;
        for component in components {
            if component.is_empty() || component == "." {
                continue;
            }
            if has_wildcard(component) {
                match self.scan_children(
                    &frontier,
                    component == "**",
                    links,
                    &mut found,
                    &mut budget,
                    refused,
                )? {
                    Some(next) => frontier = next,
                    None => return Ok(None),
                }
            } else {
                let mut reached: Vec<PyPath> = Vec::new();
                for directory in &frontier {
                    let spelled = directory.join_str(component);
                    for target in self
                        .place(std::slice::from_ref(&spelled), refused, links)?
                        .unwrap_or_default()
                    {
                        if !reached.contains(&target) {
                            reached.push(target.clone());
                        }
                        if target != spelled {
                            found.insert(target);
                        }
                    }
                }
                frontier = reached;
            }
        }
        Ok(Some(found))
    }

    /// `_with_link_targets`.
    fn with_link_targets(
        &self,
        placed: Vec<PyPath>,
        specs: &[(PyPath, Vec<String>)],
        refused: &mut Refused,
        links: &mut Links,
    ) -> R<Option<Vec<PyPath>>> {
        let mut found = BTreeSet::new();
        for (start, components) in specs {
            let resolved = self.place(std::slice::from_ref(start), &mut Some(&mut 0), links)?;
            let Some(first) = resolved.and_then(|r| r.into_iter().next()) else {
                continue;
            };
            let mut declined = 0usize;
            let targets =
                self.wildcard_link_dirs(first, components, links, &mut Some(&mut declined))?;
            match targets {
                Some(targets) if declined == 0 => found.extend(targets),
                _ => {
                    count(refused, declined.max(1));
                    return Ok(None);
                }
            }
        }
        let mut all = placed;
        for path in found {
            if !all.contains(&path) {
                all.push(path);
            }
        }
        Ok(Some(all))
    }

    /// `_module_glob_bases`.
    fn module_glob_bases(
        &mut self,
        call: Id,
        scope: usize,
        refused: &mut Refused,
        links: &mut Links,
        from_string: &mut bool,
    ) -> R<Option<Vec<PyPath>>> {
        let Kind::Call { args, keywords, .. } = self.kind(call) else {
            unreachable!()
        };
        let keyword_ok = keywords.iter().all(|k| matches!(self.kind(*k), Kind::Keyword { arg: Some(a), .. } if a == "recursive" || a == "include_hidden"));
        if args.len() != 1 || matches!(self.kind(args[0]), Kind::Starred) || !keyword_ok {
            return Ok(None);
        }
        let patterns = self.values(
            Ex::Node(args[0]),
            scope,
            &Visiting::default(),
            refused,
            links,
        )?;
        let Some(patterns) = patterns.and_then(|p| p.strs()) else {
            return Ok(None);
        };
        let (mut bases, mut specs, mut names_tree, mut climbs) =
            (Vec::<PyPath>::new(), Vec::new(), false, false);
        let root_parts: Vec<String> = self.base.parts().iter().map(|p| (*p).to_owned()).collect();
        for pattern in &patterns {
            let prefix = literal_prefix(pattern);
            let base = PyPath::from_parts(&prefix);
            let parsed = PyPath::parse(pattern);
            if !parsed.is_absolute() {
                count(refused, 1);
                return Ok(None);
            }
            let parts = parsed.parts();
            let in_tree =
                parts.len() >= root_parts.len() && parts[..root_parts.len()] == root_parts[..];
            names_tree |= in_tree;
            if parts[prefix.len()..].contains(&"..") {
                if in_tree {
                    count(refused, 1);
                    climbs = true;
                }
                continue;
            }
            if !bases.contains(&base) {
                bases.push(base.clone());
            }
            let components = wildcard_directory_components(pattern, prefix.len(), false);
            if !components.is_empty() {
                specs.push((base, components));
            }
        }
        if climbs || bases.is_empty() {
            return Ok(None);
        }
        let mut declined = 0usize;
        let placed = self.place(&bases, &mut Some(&mut declined), links)?;
        if placed.is_none() && names_tree {
            count(refused, declined);
            return Ok(None);
        }
        let placed = match placed {
            Some(placed) if !specs.is_empty() => {
                self.with_link_targets(placed, &specs, refused, links)?
            }
            other => other,
        };
        if placed.is_some() {
            *from_string = true;
        }
        Ok(placed)
    }

    /// `_glob_receiver`: the bases and the pattern arguments.
    fn glob_receiver(
        &mut self,
        loader: &str,
        call: Id,
        scope: usize,
        refused: &mut Refused,
        links: &mut Links,
    ) -> R<Option<(Option<Set>, Vec<Id>)>> {
        let Kind::Call { func, args, .. } = self.kind(call) else {
            unreachable!()
        };
        let none = Visiting::default();
        let owner = match self.kind(*func) {
            Kind::Attribute { value, .. } => {
                self.values(Ex::Node(*value), scope, &none, refused, links)?
            }
            Kind::Name { id, .. } => {
                let Some(here) = self.scanner.binding_scope(scope, id, false) else {
                    return Ok(None);
                };
                let bound = &self.scanner.scopes[here].bindings[id.as_str()];
                let [Bind::Node(expression)] = bound.as_slice() else {
                    return Ok(None);
                };
                let Kind::Attribute { value, attr } = self.kind(*expression) else {
                    return Ok(None);
                };
                if attr != loader {
                    return Ok(None);
                }
                self.values(Ex::Node(*value), here, &none, refused, links)?
            }
            _ => return decline("an enumeration called through neither a name nor an attribute"),
        };
        if let Some(owner) = &owner
            && owner.0.len() == 1
            && owner.0[0] == Val::Symbol("pathlib.Path".into())
        {
            if args.is_empty() {
                return Ok(None);
            }
            let first = self.values(Ex::Node(args[0]), scope, &none, refused, links)?;
            return Ok(Some((first, args[1..].to_vec())));
        }
        Ok(Some((owner, args.clone())))
    }

    /// `_enumeration_bases`.
    fn enumeration_bases(
        &mut self,
        loader: &str,
        call: Id,
        scope: usize,
        refused: &mut Refused,
        links: &mut Links,
        from_string: &mut bool,
    ) -> R<Option<Vec<PyPath>>> {
        let Kind::Call {
            func,
            args,
            keywords,
        } = self.kind(call)
        else {
            unreachable!()
        };
        let none = Visiting::default();
        if loader == "glob" || loader == "iglob" {
            let functions = self.values(Ex::Node(*func), scope, &none, &mut None, &mut None)?;
            let module_globs = [
                Val::Symbol("glob.glob".into()),
                Val::Symbol("glob.iglob".into()),
            ];
            if let Some(functions) = functions
                && !functions.0.is_empty()
                && functions.0.iter().all(|f| module_globs.contains(f))
            {
                return self.module_glob_bases(call, scope, refused, links, from_string);
            }
        }
        let mut specs: Vec<(PyPath, Vec<String>)> = Vec::new();
        let bases: Option<Set> = if loader == "iterdir" {
            // A bare `iterdir(...)` has no receiver: it names no base.
            let receiver = match self.kind(*func) {
                Kind::Attribute { value, .. } => Ex::Node(*value),
                _ => Ex::Null,
            };
            let bases = self.values(receiver, scope, &none, refused, links)?;
            if let Some(bases) = &bases
                && (!args.is_empty() || !keywords.is_empty())
            {
                count(refused, bases.count_paths());
                return Ok(None);
            }
            bases
        } else if ["listdir", "scandir", "walk"].contains(&loader) {
            if args.is_empty() {
                return Ok(None);
            }
            match self.values(Ex::Node(args[0]), scope, &none, refused, links)? {
                None => None,
                Some(bases) => {
                    let strings: Vec<&String> = bases
                        .0
                        .iter()
                        .filter_map(|b| if let Val::Str(s) = b { Some(s) } else { None })
                        .collect();
                    if strings.iter().any(|s| !PyPath::parse(s).is_absolute()) {
                        count(refused, strings.len());
                        return Ok(None);
                    }
                    if !strings.is_empty() {
                        *from_string = true;
                    }
                    let mut mapped = Set::default();
                    for base in bases.0 {
                        mapped.add(match base {
                            Val::Str(s) => Val::Path(PyPath::parse(&s)),
                            other => other,
                        });
                    }
                    Some(mapped)
                }
            }
        } else {
            let Some((bases, arguments)) =
                self.glob_receiver(loader, call, scope, refused, links)?
            else {
                return Ok(None);
            };
            let Some(mut bases) = bases else {
                return Ok(None);
            };
            if arguments.len() != 1 || !keywords.is_empty() {
                count(refused, bases.count_paths());
                return Ok(None);
            }
            let patterns = self.values(Ex::Node(arguments[0]), scope, &none, refused, links)?;
            let Some(patterns) = patterns.and_then(|p| p.strs()) else {
                count(refused, bases.count_paths());
                return Ok(None);
            };
            if patterns.iter().any(|p| {
                let parsed = PyPath::parse(p);
                parsed.is_absolute() || parsed.parts().contains(&"..")
            }) {
                count(refused, bases.count_paths());
                return Ok(None);
            }
            if let Some(paths) = bases.paths() {
                let recursive = loader == "rglob";
                for base in &paths {
                    for pattern in &patterns {
                        let prefix = literal_prefix(pattern);
                        let start = if recursive || prefix.is_empty() {
                            base.clone()
                        } else {
                            base.join(&PyPath::from_parts(&prefix))
                        };
                        let components = wildcard_directory_components(
                            pattern,
                            if recursive { 0 } else { prefix.len() },
                            recursive,
                        );
                        if !components.is_empty() {
                            specs.push((start, components));
                        }
                    }
                }
                for base in &paths {
                    for pattern in &patterns {
                        let prefix = literal_prefix(pattern);
                        if !prefix.is_empty() {
                            bases.add(Val::Path(base.join(&PyPath::from_parts(&prefix))));
                        }
                    }
                }
            }
            Some(bases)
        };
        let Some(paths) = bases.and_then(|b| b.paths()) else {
            return Ok(None);
        };
        let placed = self.place(&paths, refused, links)?;
        match placed {
            Some(placed) if !specs.is_empty() => {
                self.with_link_targets(placed, &specs, refused, links)
            }
            other => Ok(other),
        }
    }

    /// `file_imports`.
    pub fn file_imports(
        &mut self,
        executes: bool,
        own_definitions: &dyn Fn() -> HashSet<String>,
    ) -> R<FileResult> {
        let scanner = self.scanner;
        let aliases = consumer_kinds(scanner);
        let wildcard = |reading: bool| executes || !reading;
        let mut out = FileResult::default();
        let mut own: Option<HashSet<String>> = None;
        let none = Visiting::default();
        for &(call, scope) in &scanner.calls {
            let Kind::Call {
                func,
                args,
                keywords,
            } = self.kind(call)
            else {
                unreachable!()
            };
            let loaders: BTreeSet<String> = match self.kind(*func) {
                Kind::Attribute { attr, .. } if is_kind(attr) => BTreeSet::from([attr.clone()]),
                Kind::Name { id, .. } => match aliases.get(id) {
                    Some(kinds) => kinds.clone(),
                    None => continue,
                },
                _ => continue,
            };
            if loaders.is_empty() {
                continue;
            }
            let reading = loaders
                .iter()
                .all(|l| READ_METHODS.contains(&l.as_str()) || ENUMERATIONS.contains(&l.as_str()));
            if loaders.len() != 1 {
                out.unknown |= wildcard(reading);
                continue;
            }
            let loader = loaders.into_iter().next().unwrap_or_default();
            let mut refused_count = 0usize;
            let mut links = BTreeSet::new();
            if ENUMERATIONS.contains(&loader.as_str()) {
                let owners = possible_symbols(scanner, Ex::Node(*func), scope, false);
                if !owners.is_empty()
                    && !owners
                        .iter()
                        .any(|o| FILESYSTEM_OWNERS.iter().any(|f| o.starts_with(f)))
                {
                    continue;
                }
                let mut from_string = false;
                let targets = match self.enumeration_bases(
                    &loader,
                    call,
                    scope,
                    &mut Some(&mut refused_count),
                    &mut Some(&mut links),
                    &mut from_string,
                ) {
                    Ok(targets) => targets,
                    Err(Stop::Raise) => None,
                    Err(decline) => return Err(decline),
                };
                match targets {
                    None if refused_count > 0 => self.refuse(&mut out, wildcard(true)),
                    None => {
                        let own_def = match self.kind(*func) {
                            Kind::Name { id, .. } => {
                                own.get_or_insert_with(own_definitions).contains(id)
                            }
                            _ => false,
                        };
                        if !wildcard(true) && !own_def {
                            out.unnamed.push(self.scanner.tree.nodes[call].line);
                        }
                        out.unknown |= wildcard(true);
                    }
                    Some(targets) => {
                        out.found.extend(targets.iter().map(ToString::to_string));
                        out.found.extend(links.iter().map(ToString::to_string));
                        if from_string {
                            out.unknown |= wildcard(true);
                        }
                    }
                }
                continue;
            }
            let attempt = (|| -> R<Option<Set>> {
                let functions = self.values(
                    Ex::Node(*func),
                    scope,
                    &none,
                    &mut Some(&mut refused_count),
                    &mut Some(&mut links),
                )?;
                if READ_METHODS.contains(&loader.as_str()) {
                    let readers: Option<Vec<PyPath>> = functions.as_ref().and_then(|f| {
                        f.0.iter()
                            .map(|v| {
                                if let Val::Reader(p) = v {
                                    Some(p.clone())
                                } else {
                                    None
                                }
                            })
                            .collect()
                    });
                    if let Some(readers) = readers {
                        return Ok(Some(Set(readers.into_iter().map(Val::Path).collect())));
                    }
                    let opens = [
                        Val::Symbol("builtins.open".into()),
                        Val::Symbol("io.open".into()),
                    ];
                    if loader == "open"
                        && functions
                            .as_ref()
                            .is_some_and(|f| f.0.iter().all(|v| opens.contains(v)))
                    {
                        let expression = args
                            .first()
                            .copied()
                            .or_else(|| self.keyword(keywords, "file"));
                        let expression = expression.map_or(Ex::Null, Ex::Node);
                        return self.values(
                            expression,
                            scope,
                            &none,
                            &mut Some(&mut refused_count),
                            &mut Some(&mut links),
                        );
                    }
                    return Ok(None);
                }
                let &(_, position, keyword, symbol) = LOADERS
                    .iter()
                    .find(|l| l.0 == loader)
                    .expect("a loader kind");
                let expression = args
                    .get(position)
                    .copied()
                    .or_else(|| self.keyword(keywords, keyword));
                if !functions
                    .is_some_and(|f| f.0.len() == 1 && f.0[0] == Val::Symbol(symbol.into()))
                {
                    out.unknown = true;
                }
                self.values(
                    expression.map_or(Ex::Null, Ex::Node),
                    scope,
                    &none,
                    &mut Some(&mut refused_count),
                    &mut Some(&mut links),
                )
            })();
            let values = match attempt {
                Ok(values) => values,
                Err(Stop::Raise) => None,
                Err(decline) => return Err(decline),
            };
            let values = values.and_then(|v| {
                v.0.iter()
                    .all(|x| matches!(x, Val::Str(_) | Val::Path(_)))
                    .then_some(v)
            });
            let Some(values) = values else {
                if refused_count > 0 {
                    self.refuse(&mut out, wildcard(reading));
                } else {
                    out.unknown |= wildcard(reading);
                }
                continue;
            };
            out.found.extend(links.iter().map(ToString::to_string));
            for value in values.0 {
                let target = match value {
                    Val::Str(s) => PyPath::parse(&s),
                    Val::Path(p) => p,
                    _ => unreachable!(),
                };
                match self.place(&[target], &mut None, &mut Some(&mut links))? {
                    None => self.refuse(&mut out, wildcard(reading)),
                    Some(placed) => {
                        out.found.extend(placed.iter().map(ToString::to_string));
                        out.found.extend(links.iter().map(ToString::to_string));
                    }
                }
            }
        }
        Ok(out)
    }

    fn keyword(&self, keywords: &[Id], name: &str) -> Option<Id> {
        keywords.iter().find_map(|k| match self.kind(*k) {
            Kind::Keyword {
                arg: Some(a),
                value,
            } if a == name => Some(*value),
            _ => None,
        })
    }

    /// `refuse` inside `file_imports`: `wildcard(reading)` decides which flag.
    fn refuse(&self, out: &mut FileResult, wild: bool) {
        if wild {
            out.unknown = true;
        } else {
            out.unplaced = true;
        }
    }
}

/// `_literal_prefix`.
fn literal_prefix(pattern: &str) -> Vec<String> {
    let parsed = PyPath::parse(pattern);
    let parts = parsed.parts();
    let mut prefix = Vec::new();
    for part in parts.iter().take(parts.len().saturating_sub(1)) {
        if has_wildcard(part) {
            break;
        }
        prefix.push((*part).to_owned());
    }
    prefix
}

/// `_wildcard_directory_components`, with the prefix given by its length.
fn wildcard_directory_components(pattern: &str, prefix: usize, recursive: bool) -> Vec<String> {
    let parsed = PyPath::parse(pattern);
    let rest = parsed.parts().into_iter().skip(prefix).map(str::to_owned);
    (if recursive {
        vec!["**".to_owned()]
    } else {
        Vec::new()
    })
    .into_iter()
    .chain(rest)
    .collect()
}

/// `_consumer_kinds`.
fn consumer_kinds(scanner: &Scanner) -> HashMap<String, BTreeSet<String>> {
    let mut aliases: HashMap<String, BTreeSet<String>> = HashMap::new();
    for name in LOADERS
        .iter()
        .map(|l| l.0)
        .chain(READ_METHODS)
        .chain(ENUMERATIONS)
    {
        aliases.insert(name.to_owned(), BTreeSet::from([name.to_owned()]));
    }
    for (name, kinds) in &scanner.aliases {
        aliases
            .entry(name.clone())
            .or_default()
            .extend(kinds.iter().cloned());
    }
    let mut pending: Vec<String> = aliases.keys().cloned().collect();
    while let Some(name) = pending.pop() {
        for target in scanner.alias_targets.get(&name).into_iter().flatten() {
            let source = aliases[&name].clone();
            let kinds = aliases.entry(target.clone()).or_default();
            if !source.is_subset(kinds) {
                kinds.extend(source);
                pending.push(target.clone());
            }
        }
    }
    aliases
}

/// `_possible_symbols`.
fn possible_symbols(
    scanner: &Scanner,
    expression: Ex,
    scope: usize,
    qualified: bool,
) -> BTreeSet<String> {
    possible_symbols_of_name_or(scanner, expression, None, scope, qualified)
}

/// `_possible_symbols(ast.Name(id=name), ...)` when `name` is given, else of `expression`.
fn possible_symbols_of_name_or(
    scanner: &Scanner,
    expression: Ex,
    name: Option<&str>,
    scope: usize,
    qualified: bool,
) -> BTreeSet<String> {
    enum Item<'a> {
        Ex(Ex<'a>),
        Name(&'a str),
    }
    let mut result = BTreeSet::new();
    let first = name.map_or(Item::Ex(expression), Item::Name);
    let mut pending = vec![(first, scope, String::new(), Visiting::default())];
    while let Some((value, here, suffix, visiting)) = pending.pop() {
        let name = match value {
            Item::Name(name) => name,
            Item::Ex(Ex::Bind(Bind::Symbol(s))) => {
                result.insert(format!("{s}{suffix}"));
                continue;
            }
            Item::Ex(Ex::Bind(Bind::Qualified(s))) if qualified => {
                result.insert(format!("{s}{suffix}"));
                continue;
            }
            Item::Ex(Ex::Bind(&Bind::Node(id)) | Ex::Node(id)) => {
                match &scanner.tree.nodes[id].kind {
                    Kind::Attribute { value, attr } => {
                        pending.push((
                            Item::Ex(Ex::Node(*value)),
                            here,
                            format!(".{attr}{suffix}"),
                            visiting,
                        ));
                        continue;
                    }
                    Kind::Name { id, .. } => id.as_str(),
                    _ => continue,
                }
            }
            _ => continue,
        };
        let mut scope = Some(here);
        while let Some(s) = scope {
            if !visiting.contains(s, name)
                && let Some(bound) = scanner.scopes[s].bindings.get(name)
            {
                let inner = visiting.with(s, name);
                for b in bound {
                    pending.push((Item::Ex(Ex::Bind(b)), s, suffix.clone(), inner.clone()));
                }
            }
            scope = scanner.scopes[s].parent;
        }
    }
    result
}

/// `_source_call`.
fn source_call(scanner: &Scanner, call: Id, symbols: &BTreeSet<String>) -> bool {
    let Kind::Call { func, .. } = &scanner.tree.nodes[call].kind else {
        return false;
    };
    match &scanner.tree.nodes[*func].kind {
        Kind::Name { id, .. } if SOURCE_BUILTINS.contains(&id.as_str()) => return true,
        Kind::Attribute { attr, .. } if SOURCE_ATTRIBUTES.contains(&attr.as_str()) => return true,
        _ => {}
    }
    symbols.iter().any(|symbol| {
        let (module, name) = rpartition(symbol);
        SOURCE_ATTRIBUTES.contains(&name)
            || SOURCE_QUALIFIED.contains(&(module, name))
            || (module == "builtins" && SOURCE_BUILTINS.contains(&name))
    })
}

/// `_nodes`: every node under `root`, in any order.
fn nodes(tree: &Tree, root: Id) -> Vec<Id> {
    let mut pending = vec![root];
    let mut out = Vec::new();
    while let Some(id) = pending.pop() {
        out.push(id);
        pending.extend(tree.nodes[id].children.iter().copied());
    }
    out
}

/// `_sole_plain_definitions`.
pub fn sole_plain_definitions(tree: &Tree) -> HashSet<String> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let mut plain = HashSet::new();
    for id in nodes(tree, tree.root) {
        let names: Vec<&str> = match &tree.nodes[id].kind {
            Kind::ImportFrom { names, .. }
                if names.iter().any(
                    |a| matches!(&tree.nodes[*a].kind, Kind::Alias { name, .. } if name == "*"),
                ) =>
            {
                return HashSet::new();
            }
            Kind::FunctionDef {
                name, decorators, ..
            } => {
                if decorators.is_empty() {
                    plain.insert(name.clone());
                }
                vec![name]
            }
            Kind::ClassDef { name, .. } => vec![name],
            Kind::Name { id, ctx } if *ctx != Ctx::Load => vec![id],
            Kind::Arg { name, .. } => vec![name],
            Kind::Alias { name, asname } => vec![
                asname
                    .as_deref()
                    .unwrap_or_else(|| name.split('.').next().unwrap_or_default()),
            ],
            Kind::Global { names, .. } => names.iter().map(String::as_str).collect(),
            Kind::ExceptHandler { name } | Kind::MatchAs { name } | Kind::MatchStar { name } => {
                name.as_deref().into_iter().collect()
            }
            Kind::MatchMapping { rest } => rest.as_deref().into_iter().collect(),
            Kind::TypeParam { name, .. } => vec![name],
            _ => continue,
        };
        for name in names {
            *counts.entry(name).or_default() += 1;
        }
    }
    plain
        .into_iter()
        .filter(|n| counts.get(n.as_str()) == Some(&1))
        .collect()
}

/// `source_execution_modules`: which files run source, by index.
pub fn source_execution_modules(
    scanners: &[Scanner],
    spellings: &BTreeMap<String, Vec<usize>>,
) -> Vec<bool> {
    let calls: Vec<Vec<(Id, BTreeSet<String>)>> = scanners
        .iter()
        .map(|s| {
            s.calls
                .iter()
                .map(|&(call, scope)| {
                    (
                        call,
                        possible_symbols(s, Ex::Node(func_of(s, call)), scope, true),
                    )
                })
                .collect()
        })
        .collect();
    let mut cache: HashMap<String, BTreeSet<(usize, String)>> = HashMap::new();
    let mut helpers = |symbol: &str| -> BTreeSet<(usize, String)> {
        if let Some(found) = cache.get(symbol) {
            return found.clone();
        }
        let (mut pending, mut seen, mut found) =
            (vec![symbol.to_owned()], HashSet::new(), BTreeSet::new());
        while let Some(symbol) = pending.pop() {
            if !seen.insert(symbol.clone()) {
                continue;
            }
            let (module, name) = rpartition(&symbol);
            for &path in spellings.get(module).into_iter().flatten() {
                if scanners[path].functions.contains_key(name) {
                    found.insert((path, name.to_owned()));
                }
                let more =
                    possible_symbols_of_name_or(&scanners[path], Ex::Null, Some(name), 0, true);
                pending.extend(more.into_iter().filter(|s| !seen.contains(s)));
            }
        }
        cache.insert(symbol.to_owned(), found.clone());
        found
    };
    let mut capable: BTreeSet<(usize, String)> = BTreeSet::new();
    let mut edges: BTreeMap<(usize, String), BTreeSet<(usize, String)>> = BTreeMap::new();
    for (path, scanner) in scanners.iter().enumerate() {
        let by_call: HashMap<Id, &BTreeSet<String>> =
            calls[path].iter().map(|(c, s)| (*c, s)).collect();
        let empty = BTreeSet::new();
        for (name, alternatives) in &scanner.functions {
            let key = (path, name.clone());
            for function in alternatives {
                for node in nodes(scanner.tree, *function) {
                    if !matches!(scanner.tree.nodes[node].kind, Kind::Call { .. }) {
                        continue;
                    }
                    let symbols = by_call.get(&node).copied().unwrap_or(&empty);
                    if source_call(scanner, node, symbols) {
                        capable.insert(key.clone());
                    }
                    for symbol in symbols {
                        let found = helpers(symbol);
                        edges.entry(key.clone()).or_default().extend(found);
                    }
                }
            }
        }
    }
    loop {
        let expanded: BTreeSet<(usize, String)> = capable
            .iter()
            .cloned()
            .chain(
                edges
                    .iter()
                    .filter(|(_, deps)| deps.iter().any(|d| capable.contains(d)))
                    .map(|(k, _)| k.clone()),
            )
            .collect();
        if expanded == capable {
            break;
        }
        capable = expanded;
    }
    scanners
        .iter()
        .enumerate()
        .map(|(path, scanner)| {
            calls[path]
                .iter()
                .any(|(call, symbols)| source_call(scanner, *call, symbols))
                || calls[path].iter().any(|(_, symbols)| {
                    symbols
                        .iter()
                        .any(|s| helpers(s).iter().any(|h| capable.contains(h)))
                })
        })
        .collect()
}

fn func_of(scanner: &Scanner, call: Id) -> Id {
    match &scanner.tree.nodes[call].kind {
        Kind::Call { func, .. } => *func,
        _ => unreachable!("calls hold Call nodes"),
    }
}

/// One binding as the scan-facts dump spells it.
pub fn describe(tree: &Tree, bind: &Bind) -> String {
    match bind {
        Bind::Node(id) => format!(
            "{}@{}:{}",
            tree.nodes[*id].class(),
            tree.nodes[*id].line,
            tree.nodes[*id].col
        ),
        Bind::Symbol(s) => format!("symbol:{s}"),
        Bind::Qualified(s) => format!("qualified:{s}"),
        Bind::Null => "None".into(),
        Bind::File(_) => "file".into(),
    }
}

#[test]
fn reads_inside_targets() {
    let root = std::env::current_dir().unwrap();
    let file = root.join("consumer.py");
    for stmt in ["d[K] = 1", "d[K]: int = 1", "d[K] += 1", "del d[K]"] {
        let source = format!("from pathlib import Path\n{stmt}")
            .replace('K', "(Path(__file__).parent / 'Cargo.toml').read_text()");
        let tree = crate::tree::parse_source(&source).unwrap();
        let scanner = Scanner::scan(&tree, file.to_str().unwrap(), None);
        let reads = Resolver::new(&scanner, root.to_str().unwrap())
            .file_imports(false, &HashSet::new)
            .ok()
            .unwrap();
        let target = root.join("Cargo.toml");
        assert!(reads.found.contains(target.to_str().unwrap()), "{stmt}: {reads:?}");
    }
}
