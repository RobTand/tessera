//! `tessera._dev.source_dependencies` as `tools/bazel/evidence.py` uses it:
//! the lexical `_Scanner`, the `_values` resolver, the root-bounded `_place`,
//! and the `found` set of `file_imports`.

use crate::ppath::{Matcher, PPath, normpath};
use crate::pyast::{Const, Ctx, Id, K, Tree};
use rustc_hash::{FxHashMap, FxHashSet};

pub const READ_METHODS: [&str; 3] = ["read_text", "read_bytes", "open"];
pub const ENUMERATIONS: [&str; 7] = [
    "glob", "iglob", "rglob", "iterdir", "listdir", "scandir", "walk",
];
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
const MAX_LINK_DEPTH: u32 = 40;
const LINK_SCAN_BUDGET: i64 = 20000;

fn is_kind(name: &str) -> bool {
    READ_METHODS.contains(&name)
        || ENUMERATIONS.contains(&name)
        || LOADERS.iter().any(|l| l.0 == name)
}

fn has_wildcard(text: &str) -> bool {
    text.contains(['*', '?', '['])
}

/// One entry of a scope's bindings: an expression, an import symbol, or unknown.
/// Without a module name the scan never binds a `qualified` symbol.
#[derive(Clone, Debug, PartialEq)]
pub enum Binding {
    Node(Id),
    Symbol(String),
    Const(String),
    Unknown,
}

pub struct Scope {
    pub parent: Option<usize>,
    pub class_body: bool,
    pub comprehension: bool,
    pub bindings: FxHashMap<String, Vec<Binding>>,
}

/// A value `_values` establishes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Value {
    Str(String),
    Int(i64),
    Bool(bool),
    Big(String),
    Path(PPath),
    Symbol(String),
    Reader(PPath),
}

impl Value {
    fn index(&self) -> Option<Option<i64>> {
        match self {
            Value::Int(i) => Some(Some(*i)),
            Value::Bool(b) => Some(Some(*b as i64)),
            Value::Big(_) => Some(None),
            _ => None,
        }
    }

    /// `str(value)`.
    fn python_str(&self) -> String {
        match self {
            Value::Str(s) | Value::Big(s) => s.clone(),
            Value::Int(i) => i.to_string(),
            Value::Bool(b) => if *b { "True" } else { "False" }.into(),
            Value::Path(p) => p.to_string(),
            Value::Symbol(s) => format!("('symbol', {})", repr(s)),
            Value::Reader(p) => format!("('file_reader', PosixPath({}))", repr(&p.to_string())),
        }
    }

    pub fn as_path(&self) -> Option<&PPath> {
        match self {
            Value::Path(p) => Some(p),
            _ => None,
        }
    }
}

/// `repr(str)`.
pub fn repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

pub type VSet = FxHashSet<Value>;
/// The (scope, name) bindings one resolution path has entered.
type Visiting = Vec<(usize, String)>;

/// The filesystem facts one resolution recorded: refused paths and traversed links.
#[derive(Default)]
pub struct Io {
    pub refused: Vec<PPath>,
    pub links: FxHashSet<PPath>,
}

/// The parts of a `def`, `class` or `lambda` that `_nested` reads.
struct Def<'t> {
    name: Option<&'t String>,
    args: Option<Id>,
    decorators: &'t [Id],
    returns: Option<Id>,
    type_params: &'t [Id],
    bases: &'t [Id],
    keywords: &'t [Id],
    body: Vec<Id>,
}

pub struct Scanner<'t> {
    pub tree: &'t Tree,
    pub scopes: Vec<Scope>,
    pub scope: usize,
    pub calls: Vec<(Id, usize)>,
    pub references: Vec<(Id, usize)>,
    pub aliases: FxHashMap<String, FxHashSet<String>>,
    pub alias_targets: FxHashMap<String, FxHashSet<String>>,
    pub root: PPath,
}

impl<'t> Scanner<'t> {
    /// `_Scanner(path)` (module None) visited over `tree`; `root` bounds resolution.
    pub fn scan(tree: &'t Tree, file: &str, root: PPath) -> Self {
        let mut bindings = FxHashMap::default();
        bindings.insert(
            "__file__".to_string(),
            vec![Binding::Const(file.to_string())],
        );
        let mut scanner = Self {
            tree,
            scopes: vec![Scope {
                parent: None,
                class_body: false,
                comprehension: false,
                bindings,
            }],
            scope: 0,
            calls: Vec::new(),
            references: Vec::new(),
            aliases: FxHashMap::default(),
            alias_targets: FxHashMap::default(),
            root,
        };
        scanner.visit(tree.root);
        scanner
    }

    fn new_scope(&mut self, parent: Option<usize>, class_body: bool, comprehension: bool) -> usize {
        self.scopes.push(Scope {
            parent,
            class_body,
            comprehension,
            bindings: FxHashMap::default(),
        });
        self.scopes.len() - 1
    }

    fn add(&mut self, scope: usize, name: &str, value: Binding) {
        self.scopes[scope]
            .bindings
            .entry(name.to_string())
            .or_default()
            .push(value);
    }

    pub fn binding_scope(&self, mut scope: usize, name: &str, exact: bool) -> Option<usize> {
        loop {
            let here = &self.scopes[scope];
            if exact && here.bindings.contains_key("*") {
                return None;
            }
            if here.bindings.contains_key(name) {
                return Some(scope);
            }
            scope = here.parent?;
        }
    }

    pub fn bindings(&self, scope: usize, name: &str) -> &[Binding] {
        self.scopes[scope]
            .bindings
            .get(name)
            .map_or(&[], Vec::as_slice)
    }

    fn bind(&mut self, scope: usize, target: Id, value: Binding, references: bool, delete: bool) {
        let tree = self.tree;
        match tree.k(target) {
            K::Name { id, ctx } if delete || *ctx == Ctx::Store => {
                if references {
                    self.references.push((target, scope));
                }
                self.add(scope, id, value);
            }
            K::Tuple { elts, .. } | K::List { elts, .. } => {
                for &item in elts {
                    self.bind(scope, item, value.clone(), references, delete);
                }
            }
            K::Starred { value: item, .. } => self.bind(scope, *item, value, references, delete),
            _ => {}
        }
    }

    fn bind_iteration(&mut self, target: Id, iterable: Id) {
        let scope = self.scope;
        let is_name = matches!(self.tree.k(target), K::Name { .. });
        match self.tree.k(iterable) {
            K::Tuple { elts, .. } | K::List { elts, .. } | K::Set { elts } if is_name => {
                for element in elts.clone() {
                    self.bind(scope, target, Binding::Node(element), false, false);
                }
            }
            _ => self.bind(
                scope,
                target,
                if is_name {
                    Binding::Node(iterable)
                } else {
                    Binding::Unknown
                },
                false,
                false,
            ),
        }
    }

    fn generic(&mut self, id: Id) {
        for child in self.tree.child_list(id) {
            self.visit(child);
        }
    }

    fn assign(&mut self, target: Id, value: Option<Id>) {
        self.visit(target);
        let scope = self.scope;
        self.bind(
            scope,
            target,
            value.map_or(Binding::Unknown, Binding::Node),
            true,
            false,
        );
        if let (K::Name { id: target, .. }, Some(value)) = (self.tree.k(target), value) {
            match self.tree.k(value) {
                K::Name { id, .. } => {
                    self.alias_targets
                        .entry(id.clone())
                        .or_default()
                        .insert(target.clone());
                }
                K::Attribute { attr, .. } if is_kind(attr) => {
                    self.aliases
                        .entry(target.clone())
                        .or_default()
                        .insert(attr.clone());
                }
                _ => {}
            }
        }
    }

    fn visit(&mut self, id: Id) {
        let tree = self.tree;
        match tree.k(id) {
            K::Name { ctx, .. } => {
                if *ctx == Ctx::Load {
                    self.references.push((id, self.scope));
                }
            }
            K::Import { names } => {
                for &alias in names {
                    if let K::Alias { name, asname } = tree.k(alias) {
                        let first = name.split('.').next().unwrap_or("").to_string();
                        let bound = asname.clone().unwrap_or_else(|| first.clone());
                        let symbol = if asname.is_some() {
                            name.clone()
                        } else {
                            first
                        };
                        self.add(self.scope, &bound, Binding::Symbol(symbol));
                    }
                }
            }
            K::ImportFrom {
                module,
                names,
                level,
            } => {
                for &alias in names {
                    if let K::Alias { name, asname } = tree.k(alias) {
                        let bound = asname.clone().unwrap_or_else(|| name.clone());
                        if is_kind(name) {
                            self.aliases
                                .entry(bound.clone())
                                .or_default()
                                .insert(name.clone());
                        }
                        let value = match module {
                            Some(prefix) if !prefix.is_empty() && *level == 0 => {
                                Binding::Symbol(format!("{prefix}.{name}"))
                            }
                            _ => Binding::Unknown,
                        };
                        self.add(self.scope, &bound, value);
                    }
                }
            }
            K::Assign { targets, value } => {
                for &target in targets {
                    self.assign(target, Some(*value));
                }
                self.visit(*value);
            }
            K::AnnAssign {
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
            K::AugAssign { target, value } => {
                self.bind(self.scope, *target, Binding::Unknown, true, false);
                self.visit(*target);
                self.visit(*value);
            }
            K::NamedExpr { target, value } => {
                let mut scope = self.scope;
                while self.scopes[scope].comprehension {
                    scope = self.scopes[scope].parent.unwrap_or(scope);
                }
                let bound = if scope == self.scope {
                    Binding::Node(*value)
                } else {
                    Binding::Unknown
                };
                self.bind(scope, *target, bound, false, false);
                self.visit(*value);
            }
            K::For { target, iter, .. } => {
                self.bind_iteration(*target, *iter);
                self.generic(id);
            }
            K::With { items, .. } => {
                for &item in items {
                    if let K::WithItem {
                        optional_vars: Some(vars),
                        ..
                    } = tree.k(item)
                    {
                        self.bind(self.scope, *vars, Binding::Unknown, false, false);
                    }
                }
                self.generic(id);
            }
            K::ExceptHandler { name, .. } => {
                if let Some(name) = name {
                    self.add(self.scope, name, Binding::Unknown);
                }
                self.generic(id);
            }
            K::Global { names } => self.global(names.clone(), false),
            K::Nonlocal { names } => self.global(names.clone(), true),
            K::Delete { targets } => {
                for &target in targets {
                    self.bind(self.scope, target, Binding::Unknown, true, true);
                    self.visit(target);
                }
            }
            K::MatchCase { pattern, .. } => {
                for node in tree.walk(*pattern) {
                    match tree.k(node) {
                        K::MatchAs {
                            name: Some(name), ..
                        }
                        | K::MatchStar { name: Some(name) }
                        | K::MatchMapping {
                            rest: Some(name), ..
                        } => {
                            self.add(self.scope, name, Binding::Unknown);
                        }
                        _ => {}
                    }
                }
                self.generic(id);
            }
            K::FunctionDef { .. } | K::Lambda { .. } => self.nested(id, false),
            K::ClassDef { .. } => self.nested(id, true),
            K::Call { .. } => {
                self.calls.push((id, self.scope));
                self.generic(id);
            }
            K::Comp { generators, .. } => {
                let prior = self.scope;
                self.scope = self.new_scope(Some(prior), false, true);
                for &generator in generators {
                    if let K::Comprehension { target, .. } = tree.k(generator) {
                        self.bind(self.scope, *target, Binding::Unknown, false, false);
                    }
                }
                self.generic(id);
                self.scope = prior;
            }
            _ => self.generic(id),
        }
    }

    fn global(&mut self, names: Vec<String>, nonlocal: bool) {
        for name in names {
            self.add(self.scope, &name, Binding::Unknown);
            let mut parent = self.scopes[self.scope].parent;
            while let Some(scope) = parent {
                let here = &self.scopes[scope];
                let may_bind = if nonlocal {
                    here.parent.is_some() && !here.class_body
                } else {
                    here.bindings.contains_key(&name) || here.parent.is_none()
                };
                parent = here.parent;
                if may_bind {
                    self.add(scope, &name, Binding::Unknown);
                }
            }
        }
    }

    fn nested(&mut self, id: Id, class_body: bool) {
        let tree = self.tree;
        let prior = self.scope;
        let empty: &[Id] = &[];
        let def = match tree.k(id) {
            K::FunctionDef {
                name,
                args,
                body,
                decorators,
                returns,
                type_params,
            } => Def {
                name: Some(name),
                args: Some(*args),
                decorators,
                returns: *returns,
                type_params,
                bases: empty,
                keywords: empty,
                body: body.clone(),
            },
            K::ClassDef {
                name,
                bases,
                keywords,
                body,
                decorators,
                ..
            } => Def {
                name: Some(name),
                args: None,
                decorators,
                returns: None,
                type_params: empty,
                bases,
                keywords,
                body: body.clone(),
            },
            K::Lambda { args, body } => Def {
                name: None,
                args: Some(*args),
                decorators: empty,
                returns: None,
                type_params: empty,
                bases: empty,
                keywords: empty,
                body: vec![*body],
            },
            _ => return,
        };
        let Def {
            name,
            args,
            decorators,
            returns,
            type_params,
            bases,
            keywords,
            body,
        } = def;
        for &decorator in decorators {
            self.visit(decorator);
        }
        let mut parameters: Vec<Id> = Vec::new();
        let mut defaults: Vec<Id> = Vec::new();
        if let Some(args) = args {
            if let K::Arguments {
                posonly,
                args,
                vararg,
                kwonly,
                kw_defaults,
                kwarg,
                defaults: positional,
            } = tree.k(args)
            {
                defaults = positional
                    .iter()
                    .copied()
                    .chain(kw_defaults.iter().flatten().copied())
                    .collect();
                parameters = posonly
                    .iter()
                    .chain(args)
                    .chain(kwonly)
                    .copied()
                    .chain(*vararg)
                    .chain(*kwarg)
                    .collect();
            }
            for &expression in &defaults {
                self.visit(expression);
            }
            let annotation_scope = self.new_scope(Some(prior), false, false);
            for &param in type_params {
                if let K::TypeVar { name, .. }
                | K::ParamSpec { name, .. }
                | K::TypeVarTuple { name, .. } = tree.k(param)
                {
                    self.add(annotation_scope, name, Binding::Unknown);
                }
            }
            self.scope = annotation_scope;
            for &parameter in &parameters {
                if let K::Arg {
                    annotation: Some(annotation),
                    ..
                } = tree.k(parameter)
                {
                    self.visit(*annotation);
                }
            }
            if let Some(returns) = returns {
                self.visit(returns);
            }
            self.scope = prior;
        }
        for &base in bases {
            self.visit(base);
        }
        for &keyword in keywords {
            if let K::Keyword { value, .. } = tree.k(keyword) {
                self.visit(*value);
            }
        }
        if let Some(name) = name {
            self.add(prior, name, Binding::Unknown);
        }
        let parent = if self.scopes[prior].class_body && !class_body {
            self.scopes[prior].parent
        } else {
            Some(prior)
        };
        self.scope = self.new_scope(parent, class_body, false);
        if args.is_some() {
            for &parameter in &parameters {
                if let K::Arg { arg, .. } = tree.k(parameter) {
                    self.add(self.scope, arg, Binding::Unknown);
                }
            }
            let annotations = parameters.iter().filter_map(|&p| match tree.k(p) {
                K::Arg { annotation, .. } => *annotation,
                _ => None,
            });
            let expressions: Vec<Id> = defaults.iter().copied().chain(annotations).collect();
            for expression in expressions {
                if matches!(tree.k(expression), K::Constant(_) | K::Name { .. }) {
                    continue;
                }
                for node in tree.walk(expression) {
                    if let K::Arg { arg, .. } = tree.k(node) {
                        self.add(self.scope, arg, Binding::Unknown);
                    }
                }
            }
        }
        for statement in body {
            self.visit(statement);
        }
        self.scope = prior;
    }

    // ---- `_values` ----

    pub fn values(&self, node: Id, scope: usize, io: &mut Io) -> Option<VSet> {
        self.binding_values(&Binding::Node(node), scope, &[], io)
    }

    fn binding_values(
        &self,
        binding: &Binding,
        scope: usize,
        visiting: &[(usize, String)],
        io: &mut Io,
    ) -> Option<VSet> {
        match binding {
            Binding::Symbol(s) => Some([Value::Symbol(s.clone())].into_iter().collect()),
            Binding::Const(s) => Some([Value::Str(s.clone())].into_iter().collect()),
            Binding::Unknown => None,
            Binding::Node(node) => self.node_values(*node, scope, visiting, io),
        }
    }

    fn node_values(
        &self,
        node: Id,
        scope: usize,
        visiting: &[(usize, String)],
        io: &mut Io,
    ) -> Option<VSet> {
        let tree = self.tree;
        let one = |v: Value| Some([v].into_iter().collect::<VSet>());
        match tree.k(node) {
            K::Constant(Const::Str(s)) => one(Value::Str(s.clone())),
            K::Constant(Const::Int(Some(i), _)) => one(Value::Int(*i)),
            K::Constant(Const::Int(None, digits)) => one(Value::Big(digits.clone())),
            K::Constant(Const::Bool(b)) => one(Value::Bool(*b)),
            K::Name { id, .. } => {
                let Some(here) = self.binding_scope(scope, id, false) else {
                    return ["str", "sorted", "list", "tuple", "set", "open"]
                        .contains(&id.as_str())
                        .then(|| {
                            [Value::Symbol(format!("builtins.{id}"))]
                                .into_iter()
                                .collect()
                        });
                };
                if visiting.iter().any(|(s, n)| *s == here && n == id) {
                    return None;
                }
                let mut deeper = visiting.to_vec();
                deeper.push((here, id.clone()));
                let mut result = VSet::default();
                for expression in self.bindings(here, id) {
                    result.extend(self.binding_values(expression, here, &deeper, io)?);
                }
                Some(result)
            }
            K::Attribute { value, attr, .. } => {
                let values = self.node_values(*value, scope, visiting, io)?;
                let mut result = VSet::default();
                for value in values {
                    result.insert(match value {
                        Value::Symbol(s) => Value::Symbol(format!("{s}.{attr}")),
                        Value::Path(p) if attr == "parent" => Value::Path(p.parent()),
                        Value::Path(p) if READ_METHODS.contains(&attr.as_str()) => Value::Reader(p),
                        _ => return None,
                    });
                }
                Some(result)
            }
            K::Subscript { value, slice, .. } => {
                let K::Attribute {
                    value: inner, attr, ..
                } = tree.k(*value)
                else {
                    return None;
                };
                if attr != "parents" {
                    return None;
                }
                let paths = self.node_values(*inner, scope, visiting, io);
                let indices = self.node_values(*slice, scope, visiting, io);
                let (paths, indices) = (paths?, indices?);
                if !paths.iter().all(|p| p.as_path().is_some())
                    || !indices.iter().all(|i| i.index().is_some())
                {
                    return None;
                }
                let mut result = VSet::default();
                for path in &paths {
                    for index in &indices {
                        let parent = path
                            .as_path()
                            .and_then(|p| index.index().flatten().and_then(|i| p.parents(i)))?;
                        result.insert(Value::Path(parent));
                    }
                }
                Some(result)
            }
            K::BinOp { left, op, right } => {
                let left = self.node_values(*left, scope, visiting, io);
                let right = self.node_values(*right, scope, visiting, io);
                let (left, right) = (left?, right?);
                let mut result = VSet::default();
                for a in &left {
                    for b in &right {
                        result.insert(match (op, a, b) {
                            (crate::pyast::Op::Div, Value::Path(a), Value::Str(b)) => {
                                Value::Path(a.join(b))
                            }
                            (crate::pyast::Op::Div, Value::Path(a), Value::Path(b)) => {
                                Value::Path(a.join_path(b))
                            }
                            (crate::pyast::Op::Add, Value::Str(a), Value::Str(b)) => {
                                Value::Str(format!("{a}{b}"))
                            }
                            _ => return None,
                        });
                    }
                }
                Some(result)
            }
            K::Call {
                func,
                args,
                keywords,
            } => self.call_values(*func, args, keywords, scope, visiting, io),
            _ => None,
        }
    }

    fn call_values(
        &self,
        func: Id,
        args: &[Id],
        keywords: &[Id],
        scope: usize,
        visiting: &[(usize, String)],
        io: &mut Io,
    ) -> Option<VSet> {
        let tree = self.tree;
        if let K::Attribute { value, attr, .. } = tree.k(func)
            && ["resolve", "glob", "rglob", "joinpath"].contains(&attr.as_str())
        {
            let paths = self.node_values(*value, scope, visiting, io)?;
            let paths: Vec<PPath> = paths
                .iter()
                .map(|p| p.as_path().cloned())
                .collect::<Option<_>>()?;
            if attr == "resolve" && args.is_empty() && keywords.is_empty() {
                return Some(
                    self.place(&paths, io)?
                        .into_iter()
                        .map(Value::Path)
                        .collect(),
                );
            }
            if args.len() == 1 && keywords.is_empty() {
                let arguments = self.node_values(args[0], scope, visiting, io)?;
                let arguments: Vec<String> = arguments
                    .iter()
                    .map(|a| match a {
                        Value::Str(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect::<Option<_>>()?;
                if attr == "joinpath" {
                    return Some(
                        paths
                            .iter()
                            .flat_map(|p| arguments.iter().map(|a| Value::Path(p.join(a))))
                            .collect(),
                    );
                }
                let bases = self.place(&paths, io)?;
                if arguments.iter().any(|a| a.ends_with('/')) {
                    io.refused.extend(bases);
                    return None;
                }
                if attr == "glob"
                    && arguments.iter().all(|a| {
                        PPath::new(a).all_parts().len() == 1
                            && a != "."
                            && a != ".."
                            && !a.contains("**")
                    })
                {
                    let mut result = VSet::default();
                    for base in &bases {
                        for argument in &arguments {
                            result.extend(glob_one(base, argument).into_iter().map(Value::Path));
                        }
                    }
                    return Some(result);
                }
            }
            return None;
        }
        let functions = self.node_values(func, scope, visiting, io)?;
        if args.len() != 1 || !keywords.is_empty() {
            return None;
        }
        let arguments = self.node_values(args[0], scope, visiting, io)?;
        let mut result = VSet::default();
        for function in &functions {
            match function {
                Value::Symbol(s)
                    if s == "pathlib.Path"
                        && arguments
                            .iter()
                            .all(|a| matches!(a, Value::Str(_) | Value::Path(_))) =>
                {
                    for argument in &arguments {
                        result.insert(Value::Path(match argument {
                            Value::Str(s) => PPath::new(s),
                            Value::Path(p) => p.clone(),
                            _ => return None,
                        }));
                    }
                }
                Value::Symbol(s) if s == "builtins.str" => {
                    result.extend(arguments.iter().map(|a| Value::Str(a.python_str())))
                }
                Value::Symbol(s)
                    if [
                        "builtins.sorted",
                        "builtins.list",
                        "builtins.tuple",
                        "builtins.set",
                    ]
                    .contains(&s.as_str()) =>
                {
                    result.extend(arguments.iter().cloned())
                }
                _ => return None,
            }
        }
        Some(result)
    }

    // ---- `_place` ----

    pub fn place(&self, paths: &[PPath], io: &mut Io) -> Option<Vec<PPath>> {
        let mut resolved = Vec::new();
        for path in paths {
            match self.within_root(path, &mut MAX_LINK_DEPTH.clone(), io) {
                Some(within) => resolved.push(within),
                None => {
                    io.refused.push(path.clone());
                    return None;
                }
            }
        }
        Some(resolved)
    }

    fn within_root(&self, path: &PPath, budget: &mut u32, io: &mut Io) -> Option<PPath> {
        let base = PPath::new(&normpath(&self.root.to_string()));
        let absolute = if path.is_absolute() {
            path.clone()
        } else {
            base.join_path(path)
        };
        let parts = absolute.all_parts();
        let prefix = base.all_parts();
        if parts.len() < prefix.len() || parts[..prefix.len()] != prefix[..] {
            return None;
        }
        let rest: Vec<String> = parts[prefix.len()..]
            .iter()
            .map(|s| s.to_string())
            .collect();
        self.walk_within(base.clone(), &rest, &base, budget, io)
    }

    fn walk_within(
        &self,
        mut current: PPath,
        parts: &[String],
        base: &PPath,
        budget: &mut u32,
        io: &mut Io,
    ) -> Option<PPath> {
        for part in parts {
            if part.is_empty() || part == "." {
                continue;
            }
            if part == ".." {
                if current == *base {
                    return None;
                }
                current = current.parent();
                continue;
            }
            let candidate = current.join(part);
            let Ok(link) = std::fs::read_link(candidate.os()) else {
                current = candidate;
                continue;
            };
            io.links.insert(candidate);
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            let target = PPath::new(&link.to_string_lossy());
            current = if target.is_absolute() {
                self.within_root(&target, budget, io)?
            } else {
                let parts: Vec<String> = target.all_parts().iter().map(|s| s.to_string()).collect();
                self.walk_within(current, &parts, base, budget, io)?
            };
        }
        Some(current)
    }

    // ---- recognition ----

    /// `_possible_symbols(expression, scope)`.
    pub fn possible_symbols(&self, expression: Id, scope: usize) -> FxHashSet<String> {
        let tree = self.tree;
        let mut result = FxHashSet::default();
        let mut pending: Vec<(Binding, usize, String, Visiting)> =
            vec![(Binding::Node(expression), scope, String::new(), Vec::new())];
        while let Some((value, here, suffix, visiting)) = pending.pop() {
            match value {
                Binding::Symbol(s) => {
                    result.insert(s + &suffix);
                }
                Binding::Node(node) => match tree.k(node) {
                    K::Attribute { value, attr, .. } => pending.push((
                        Binding::Node(*value),
                        here,
                        format!(".{attr}{suffix}"),
                        visiting,
                    )),
                    K::Name { id, .. } => {
                        let mut at = Some(here);
                        while let Some(scope) = at {
                            if !visiting.iter().any(|(s, n)| *s == scope && n == id) {
                                let mut deeper = visiting.clone();
                                deeper.push((scope, id.clone()));
                                for bound in self.bindings(scope, id) {
                                    pending.push((
                                        bound.clone(),
                                        scope,
                                        suffix.clone(),
                                        deeper.clone(),
                                    ));
                                }
                            }
                            at = self.scopes[scope].parent;
                        }
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        result
    }

    fn consumer_kinds(&self) -> FxHashMap<String, FxHashSet<String>> {
        let mut aliases: FxHashMap<String, FxHashSet<String>> = FxHashMap::default();
        for kind in READ_METHODS
            .iter()
            .chain(&ENUMERATIONS)
            .copied()
            .chain(LOADERS.iter().map(|l| l.0))
        {
            aliases.insert(kind.to_string(), [kind.to_string()].into_iter().collect());
        }
        for (name, kinds) in &self.aliases {
            aliases
                .entry(name.clone())
                .or_default()
                .extend(kinds.iter().cloned());
        }
        let mut pending: Vec<String> = aliases.keys().cloned().collect();
        while let Some(name) = pending.pop() {
            let Some(targets) = self.alias_targets.get(&name) else {
                continue;
            };
            let source = aliases.get(&name).cloned().unwrap_or_default();
            for target in targets {
                let kinds = aliases.entry(target.clone()).or_default();
                if !source.is_subset(kinds) {
                    kinds.extend(source.iter().cloned());
                    pending.push(target.clone());
                }
            }
        }
        aliases
    }

    // ---- `file_imports`, its `found` set ----

    pub fn file_imports(&self) -> FxHashSet<PPath> {
        let tree = self.tree;
        let aliases = self.consumer_kinds();
        let mut found = FxHashSet::default();
        for &(call, scope) in &self.calls {
            let K::Call {
                func,
                args,
                keywords,
            } = tree.k(call)
            else {
                continue;
            };
            let loaders: FxHashSet<String> = match tree.k(*func) {
                K::Attribute { attr, .. } if is_kind(attr) => [attr.clone()].into_iter().collect(),
                K::Attribute { .. } => continue,
                K::Name { id, .. } => aliases.get(id).cloned().unwrap_or_default(),
                _ => continue,
            };
            if loaders.len() != 1 {
                continue;
            }
            let loader = loaders.into_iter().next().unwrap_or_default();
            if ENUMERATIONS.contains(&loader.as_str()) {
                let owners = self.possible_symbols(*func, scope);
                if !owners.is_empty()
                    && !owners.iter().any(|o| {
                        o.starts_with("os.") || o.starts_with("glob.") || o.starts_with("pathlib.")
                    })
                {
                    continue;
                }
                let mut io = Io::default();
                if let Some(targets) = self.enumeration_bases(&loader, call, scope, &mut io) {
                    found.extend(targets);
                    found.extend(io.links);
                }
                continue;
            }
            let mut io = Io::default();
            let functions = self.values(*func, scope, &mut io);
            let values = if READ_METHODS.contains(&loader.as_str()) {
                match &functions {
                    Some(functions) if functions.iter().all(|f| matches!(f, Value::Reader(_))) => {
                        Some(functions.iter().filter_map(|f| if let Value::Reader(p) = f { Some(Value::Path(p.clone())) } else { None }).collect())
                    }
                    Some(functions) if loader == "open" && functions.iter().all(|f| matches!(f, Value::Symbol(s) if s == "builtins.open" || s == "io.open")) => {
                        let expression = args.first().copied().or_else(|| self.keyword(keywords, "file"));
                        expression.and_then(|e| self.values(e, scope, &mut io))
                    }
                    _ => None,
                }
            } else {
                let Some((_, position, keyword, _)) = LOADERS.iter().find(|l| l.0 == loader) else {
                    continue;
                };
                let expression = args
                    .get(*position)
                    .copied()
                    .or_else(|| self.keyword(keywords, keyword));
                expression.and_then(|e| self.values(e, scope, &mut io))
            };
            let Some(values) = values else { continue };
            let mut targets = Vec::new();
            for value in &values {
                match value {
                    Value::Str(s) => targets.push(PPath::new(s)),
                    Value::Path(p) => targets.push(p.clone()),
                    _ => {
                        targets.clear();
                        break;
                    }
                }
            }
            if targets.len() != values.len() {
                continue;
            }
            found.extend(io.links.iter().cloned());
            for target in targets {
                if let Some(placed) = self.place(std::slice::from_ref(&target), &mut io) {
                    found.extend(placed);
                    found.extend(io.links.iter().cloned());
                }
            }
        }
        found
    }

    fn keyword(&self, keywords: &[Id], name: &str) -> Option<Id> {
        keywords.iter().find_map(|&k| match self.tree.k(k) {
            K::Keyword {
                arg: Some(arg),
                value,
            } if arg == name => Some(*value),
            _ => None,
        })
    }

    /// `_enumeration_bases`: the base directories a call reads, or None when it
    /// names nothing.
    fn enumeration_bases(
        &self,
        loader: &str,
        call: Id,
        scope: usize,
        io: &mut Io,
    ) -> Option<Vec<PPath>> {
        let tree = self.tree;
        let K::Call {
            func,
            args,
            keywords,
        } = tree.k(call)
        else {
            return None;
        };
        if loader == "glob" || loader == "iglob" {
            let functions = self.values(*func, scope, &mut Io::default());
            if let Some(functions) = functions
                && !functions.is_empty()
                && functions
                    .iter()
                    .all(|f| matches!(f, Value::Symbol(s) if s == "glob.glob" || s == "glob.iglob"))
            {
                return self.module_glob_bases(args, keywords, scope, io);
            }
        }
        let mut specs: Vec<(PPath, Vec<String>)> = Vec::new();
        let bases: Option<VSet> = if loader == "iterdir" {
            // A bare `iterdir(...)` has no receiver: it names no base.
            let bases = match tree.k(*func) {
                K::Attribute { value, .. } => self.values(*value, scope, io),
                _ => None,
            };
            if let Some(bases) = &bases
                && (!args.is_empty() || !keywords.is_empty())
            {
                io.refused
                    .extend(bases.iter().filter_map(|b| b.as_path().cloned()));
                return None;
            }
            bases
        } else if ["listdir", "scandir", "walk"].contains(&loader) {
            let &first = args.first()?;
            let bases = self.values(first, scope, io);
            match bases {
                Some(bases) => {
                    if bases
                        .iter()
                        .any(|b| matches!(b, Value::Str(s) if !PPath::new(s).is_absolute()))
                    {
                        io.refused.extend(bases.iter().filter_map(|b| {
                            if let Value::Str(s) = b {
                                Some(PPath::new(s))
                            } else {
                                None
                            }
                        }));
                        return None;
                    }
                    Some(
                        bases
                            .into_iter()
                            .map(|b| {
                                if let Value::Str(s) = b {
                                    Value::Path(PPath::new(&s))
                                } else {
                                    b
                                }
                            })
                            .collect(),
                    )
                }
                None => None,
            }
        } else {
            let (bases, arguments) = self.glob_receiver(loader, *func, args, scope, io)?;
            let bases = bases?;
            let refuse = |io: &mut Io| {
                io.refused
                    .extend(bases.iter().filter_map(|b| b.as_path().cloned()))
            };
            if arguments.len() != 1 || !keywords.is_empty() {
                refuse(io);
                return None;
            }
            let patterns = self.values(arguments[0], scope, io);
            let patterns: Option<Vec<String>> = patterns.and_then(|p| {
                p.into_iter()
                    .map(|v| match v {
                        Value::Str(s) => Some(s),
                        _ => None,
                    })
                    .collect()
            });
            let Some(patterns) = patterns else {
                refuse(io);
                return None;
            };
            if patterns.iter().any(|p| {
                PPath::new(p).is_absolute() || PPath::new(p).parts.iter().any(|x| x == "..")
            }) {
                refuse(io);
                return None;
            }
            let mut bases = bases.clone();
            if bases.iter().all(|b| b.as_path().is_some()) {
                let recursive = loader == "rglob";
                let paths: Vec<PPath> = bases.iter().filter_map(|b| b.as_path().cloned()).collect();
                for base in &paths {
                    for pattern in &patterns {
                        let prefix = literal_prefix(pattern);
                        let start = if recursive || prefix.is_empty() {
                            base.clone()
                        } else {
                            prefix.iter().fold(base.clone(), |p, x| p.join(x))
                        };
                        let components = wildcard_components(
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
                            bases.insert(Value::Path(
                                prefix.iter().fold(base.clone(), |p, x| p.join(x)),
                            ));
                        }
                    }
                }
            }
            Some(bases)
        };
        let bases = bases?
            .iter()
            .map(|b| b.as_path().cloned())
            .collect::<Option<Vec<PPath>>>()?;
        let placed = self.place(&bases, io)?;
        if specs.is_empty() {
            return Some(placed);
        }
        self.with_link_targets(placed, &specs, io)
    }

    fn glob_receiver(
        &self,
        loader: &str,
        func: Id,
        args: &[Id],
        scope: usize,
        io: &mut Io,
    ) -> Option<(Option<VSet>, Vec<Id>)> {
        let tree = self.tree;
        let owner = match tree.k(func) {
            K::Attribute { value, .. } => self.values(*value, scope, io),
            K::Name { id, .. } => {
                let here = self.binding_scope(scope, id, false)?;
                let bindings = self.bindings(here, id);
                if bindings.len() != 1 {
                    return None;
                }
                let Binding::Node(expression) = &bindings[0] else {
                    return None;
                };
                let K::Attribute { value, attr, .. } = tree.k(*expression) else {
                    return None;
                };
                if attr != loader {
                    return None;
                }
                self.values(*value, here, io)
            }
            _ => return None,
        };
        if owner
            .as_ref()
            .is_some_and(|o| o.len() == 1 && o.contains(&Value::Symbol("pathlib.Path".into())))
        {
            let first = *args.first()?;
            return Some((self.values(first, scope, io), args[1..].to_vec()));
        }
        Some((owner, args.to_vec()))
    }

    fn module_glob_bases(
        &self,
        args: &[Id],
        keywords: &[Id],
        scope: usize,
        io: &mut Io,
    ) -> Option<Vec<PPath>> {
        let tree = self.tree;
        if args.len() != 1 || matches!(tree.k(args[0]), K::Starred { .. }) {
            return None;
        }
        if keywords.iter().any(|&k| !matches!(tree.k(k), K::Keyword { arg: Some(a), .. } if a == "recursive" || a == "include_hidden")) {
            return None;
        }
        let patterns = self.values(args[0], scope, io)?;
        let patterns: Vec<String> = patterns
            .into_iter()
            .map(|v| match v {
                Value::Str(s) => Some(s),
                _ => None,
            })
            .collect::<Option<_>>()?;
        let mut bases: Vec<PPath> = Vec::new();
        let mut specs = Vec::new();
        let (mut names_tree, mut climbs) = (false, false);
        let root = PPath::new(&normpath(&self.root.to_string()));
        let root_parts = root.all_parts();
        for pattern in &patterns {
            let prefix = literal_prefix(pattern);
            let base = if prefix.is_empty() {
                PPath::new(".")
            } else {
                PPath::new(&path_of_parts(&prefix))
            };
            let parsed = PPath::new(pattern);
            if !parsed.is_absolute() {
                io.refused.push(base);
                return None;
            }
            let parts = parsed.all_parts();
            let in_tree =
                parts.len() >= root_parts.len() && parts[..root_parts.len()] == root_parts[..];
            names_tree |= in_tree;
            if parts[prefix.len().min(parts.len())..].contains(&"..") {
                if in_tree {
                    io.refused.push(base);
                    climbs = true;
                }
                continue;
            }
            if !bases.contains(&base) {
                bases.push(base.clone());
            }
            let components = wildcard_components(pattern, prefix.len(), false);
            if !components.is_empty() {
                specs.push((base, components));
            }
        }
        if climbs || bases.is_empty() {
            return None;
        }
        let mut declined = Io::default();
        let placed = self.place(&bases, &mut declined);
        io.links.extend(declined.links);
        let placed = match placed {
            None if names_tree => {
                io.refused.extend(declined.refused);
                return None;
            }
            other => other,
        }?;
        if specs.is_empty() {
            Some(placed)
        } else {
            self.with_link_targets(placed, &specs, io)
        }
    }

    fn with_link_targets(
        &self,
        placed: Vec<PPath>,
        specs: &[(PPath, Vec<String>)],
        io: &mut Io,
    ) -> Option<Vec<PPath>> {
        let mut found: Vec<PPath> = Vec::new();
        for (start, components) in specs {
            let mut quiet = Io::default();
            let resolved = self.place(std::slice::from_ref(start), &mut quiet);
            io.links.extend(quiet.links);
            let Some(resolved) = resolved else { continue };
            let Some(first) = resolved.into_iter().next() else {
                continue;
            };
            let mut declined = Vec::new();
            let targets = self.wildcard_link_dirs(first, components, io, &mut declined);
            match targets {
                Some(targets) if declined.is_empty() => found.extend(targets),
                _ => {
                    io.refused.extend(if declined.is_empty() {
                        vec![start.clone()]
                    } else {
                        declined
                    });
                    return None;
                }
            }
        }
        let mut all = placed;
        all.extend(found);
        Some(all)
    }

    fn wildcard_link_dirs(
        &self,
        start: PPath,
        components: &[String],
        io: &mut Io,
        refused: &mut Vec<PPath>,
    ) -> Option<FxHashSet<PPath>> {
        let mut found = FxHashSet::default();
        let mut frontier: FxHashSet<PPath> = [start].into_iter().collect();
        let mut budget = LINK_SCAN_BUDGET;
        for component in components {
            if component.is_empty() || component == "." {
                continue;
            }
            if has_wildcard(component) {
                frontier = self.scan_children(
                    &frontier,
                    component == "**",
                    io,
                    &mut found,
                    &mut budget,
                    refused,
                )?;
            } else {
                let mut reached = FxHashSet::default();
                for directory in &frontier {
                    let joined = directory.join(component);
                    let mut local = Io::default();
                    let placed = self.place(std::slice::from_ref(&joined), &mut local);
                    io.links.extend(local.links);
                    refused.extend(local.refused);
                    for target in placed.unwrap_or_default() {
                        if target != joined {
                            found.insert(target.clone());
                        }
                        reached.insert(target);
                    }
                }
                frontier = reached;
            }
        }
        Some(found)
    }

    fn scan_children(
        &self,
        directories: &FxHashSet<PPath>,
        recursive: bool,
        io: &mut Io,
        found: &mut FxHashSet<PPath>,
        budget: &mut i64,
        refused: &mut Vec<PPath>,
    ) -> Option<FxHashSet<PPath>> {
        let mut seen: FxHashSet<PPath> = directories.clone();
        let mut reached: FxHashSet<PPath> = if recursive {
            directories.clone()
        } else {
            FxHashSet::default()
        };
        let mut pending: Vec<PPath> = directories.iter().cloned().collect();
        while let Some(directory) = pending.pop() {
            let Ok(entries) = std::fs::read_dir(directory.os()) else {
                continue;
            };
            let entries: Vec<_> = entries.filter_map(Result::ok).collect();
            *budget -= entries.len() as i64;
            if *budget < 0 {
                return None;
            }
            for entry in entries {
                let path = directory.join(&entry.file_name().to_string_lossy());
                let Ok(kind) = entry.file_type() else {
                    continue;
                };
                let target = if kind.is_symlink() {
                    let mut local = Io::default();
                    let placed = self.place(std::slice::from_ref(&path), &mut local);
                    io.links.extend(local.links);
                    refused.extend(local.refused);
                    let Some(target) = placed.and_then(|p| p.into_iter().next()) else {
                        continue;
                    };
                    found.insert(target.clone());
                    if !target.os().is_dir() {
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
                reached.insert(target.clone());
                if recursive {
                    pending.push(target);
                }
            }
        }
        Some(reached)
    }
}

fn path_of_parts(parts: &[String]) -> String {
    let mut out = String::new();
    for part in parts {
        if part == "/" {
            out.push('/');
        } else {
            if !out.is_empty() && !out.ends_with('/') {
                out.push('/');
            }
            out.push_str(part);
        }
    }
    out
}

/// `_literal_prefix`: the parts before the first wildcard part, the last excluded.
pub fn literal_prefix(pattern: &str) -> Vec<String> {
    let parsed = PPath::new(pattern);
    let parts = parsed.all_parts();
    let mut prefix = Vec::new();
    for part in parts.iter().take(parts.len().saturating_sub(1)) {
        if has_wildcard(part) {
            break;
        }
        prefix.push(part.to_string());
    }
    prefix
}

fn wildcard_components(pattern: &str, skip: usize, recursive: bool) -> Vec<String> {
    let parsed = PPath::new(pattern);
    let mut out: Vec<String> = if recursive { vec!["**".into()] } else { vec![] };
    out.extend(parsed.all_parts().iter().skip(skip).map(|s| s.to_string()));
    out
}

/// `base.glob(pattern)` for one-part patterns.
fn glob_one(base: &PPath, pattern: &str) -> Vec<PPath> {
    let parts: Vec<&str> = pattern
        .split('/')
        .filter(|x| !x.is_empty() && *x != ".")
        .collect();
    let [part] = parts[..] else { return Vec::new() };
    if !has_wildcard(part) {
        let path = base.join(part);
        return if std::fs::symlink_metadata(path.os()).is_ok() {
            vec![path]
        } else {
            Vec::new()
        };
    }
    let matcher = (part != "*").then(|| Matcher::component(part));
    let Ok(entries) = std::fs::read_dir(base.os()) else {
        return Vec::new();
    };
    entries
        .filter_map(Result::ok)
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            matcher
                .as_ref()
                .is_none_or(|m| m.is_match(&name))
                .then(|| base.join(&name))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyast::parse;

    fn resolve(root: &std::path::Path, source: &str) -> (Vec<String>, Vec<String>) {
        let root = PPath::new(&std::fs::canonicalize(root).unwrap().to_string_lossy());
        let tree = parse(source).unwrap();
        let file = root.join("src/m.py").to_string();
        let scanner = Scanner::scan(&tree, &file, root.clone());
        let mut found: Vec<String> = scanner
            .file_imports()
            .iter()
            .map(|p| p.relative_to(&root).unwrap().to_string())
            .collect();
        found.sort();
        let mut io = Io::default();
        let call = scanner.calls.first().unwrap();
        let K::Call { args, .. } = tree.k(call.0) else {
            panic!()
        };
        let mut values: Vec<String> = scanner
            .values(args[0], call.1, &mut io)
            .unwrap_or_default()
            .iter()
            .map(|v| format!("{v:?}"))
            .collect();
        values.sort();
        (found, values)
    }

    #[test]
    fn reads_inside_targets() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("data.json"), "{}").unwrap();
        let root = PPath::new(&root.path().canonicalize().unwrap().to_string_lossy());
        for stmt in ["d[K] = 1", "d[K]: int = 1", "d[K] += 1", "del d[K]"] {
            let source = format!("from pathlib import Path\n{stmt}")
                .replace('K', "(Path(__file__).parent / 'data.json').read_text()");
            let tree = parse(&source).unwrap();
            let scanner = Scanner::scan(&tree, &root.join("m.py").to_string(), root.clone());
            assert!(scanner.file_imports().contains(&root.join("data.json")), "{stmt}");
        }
    }

    #[test]
    fn links_inside_the_root_resolve_and_count_and_links_out_are_refused() {
        let outside = tempfile::tempdir().unwrap();
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("src")).unwrap();
        std::fs::create_dir_all(root.path().join("data/real")).unwrap();
        std::fs::write(root.path().join("data/real/x.json"), "{}").unwrap();
        std::os::unix::fs::symlink("real", root.path().join("data/inside")).unwrap();
        std::os::unix::fs::symlink(outside.path(), root.path().join("data/outside")).unwrap();
        let (found, _) = resolve(
            root.path(),
            "from pathlib import Path\nROOT = Path(__file__).parent.parent\nopen(ROOT / 'data' / 'inside' / 'x.json')\n",
        );
        assert_eq!(found, ["data/inside", "data/real/x.json"]);
        let (found, _) = resolve(
            root.path(),
            "from pathlib import Path\nROOT = Path(__file__).parent.parent\nopen(ROOT / 'data' / 'outside' / 'x.json')\n",
        );
        assert!(found.is_empty());
    }

    #[test]
    fn a_bare_iterdir_names_no_base() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("src")).unwrap();
        let (found, _) = resolve(
            root.path(),
            "from pathlib import Path\nlisting = Path('.').iterdir\nprint(listing())\n",
        );
        assert!(found.is_empty());
    }

    #[test]
    fn values_follow_bindings_branches_and_refuse_unknowns() {
        let root = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(root.path().join("src")).unwrap();
        let (_, values) = resolve(
            root.path(),
            "import os\nif c:\n    p = 'a'\nelse:\n    p = 'b'\nprint(str(p + '.py'))\n",
        );
        assert_eq!(values, ["Str(\"a.py\")", "Str(\"b.py\")"]);
        let (_, values) = resolve(root.path(), "def f(p):\n    print(p)\n");
        assert!(values.is_empty());
        let (_, values) = resolve(
            root.path(),
            "from pathlib import Path\nprint(Path(__file__).parents[1] / 'x')\n",
        );
        assert_eq!(values.len(), 1);
        assert!(values[0].ends_with("\"x\"] })"), "{values:?}");
    }
}
