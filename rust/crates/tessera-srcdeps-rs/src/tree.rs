//! The CPython 3.12 `ast` tree, lowered from ruff's syntax tree.
//!
//! The scanner's results depend on visit order, so each node keeps its
//! children in CPython's `_fields` order (expression contexts and constant
//! payloads excluded, as `source_dependencies._child_fields` excludes them).
//! An `elif` becomes a nested `If`, implicit string concatenation one
//! `Constant`, and an f-string a `JoinedStr` of its interpolations.

use ruff_python_ast::token::TokenKind;
use ruff_python_ast::{self as ast, Expr, Pattern, Stmt};
use ruff_python_parser::{Mode, ParseOptions};
use ruff_text_size::Ranged;

pub type Id = usize;

/// Deepest tree the scan accepts. The Python reference recurses about two
/// frames per level under a 1000-frame limit, so a deeper tree is declined
/// and left to it rather than answered differently.
pub const MAX_DEPTH: usize = 200;
/// CPython's tokenizer refuses an opening bracket token at this depth
/// (`MAXLEVEL`); a replacement-field `{` in an f-string counts as one.
const MAX_BRACKETS: usize = 200;
/// Raw bracket bytes, strings and comments included, that ruff's recursive
/// parser is never asked to nest: a stack guard for the worker thread, not
/// CPython's rule. 20000 nested `not` parse within the stack in the tests.
const STACK_GUARD_BRACKETS: usize = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ctx {
    Load,
    Store,
    Del,
}

#[derive(Clone, Debug)]
pub enum Const {
    Str(String),
    /// An int that fits in i64; the flag marks `True`/`False`.
    Int(i64, bool),
    Big,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Add,
    Div,
    Other,
}

#[derive(Debug)]
pub enum Kind {
    Module,
    FunctionDef {
        name: String,
        is_async: bool,
        args: Id,
        body: Vec<Id>,
        decorators: Vec<Id>,
        returns: Option<Id>,
        type_params: Vec<Id>,
    },
    Lambda {
        args: Id,
        body: Id,
    },
    ClassDef {
        name: String,
        bases: Vec<Id>,
        keywords: Vec<Id>,
        body: Vec<Id>,
        decorators: Vec<Id>,
    },
    Arguments {
        posonly: Vec<Id>,
        args: Vec<Id>,
        vararg: Option<Id>,
        kwonly: Vec<Id>,
        kw_defaults: Vec<Option<Id>>,
        kwarg: Option<Id>,
        defaults: Vec<Id>,
    },
    Arg {
        name: String,
        annotation: Option<Id>,
    },
    Keyword {
        arg: Option<String>,
        value: Id,
    },
    Alias {
        name: String,
        asname: Option<String>,
    },
    Import {
        names: Vec<Id>,
    },
    ImportFrom {
        module: Option<String>,
        names: Vec<Id>,
        level: u32,
    },
    Assign {
        targets: Vec<Id>,
        value: Id,
    },
    AnnAssign {
        target: Id,
        annotation: Id,
        value: Option<Id>,
    },
    AugAssign {
        target: Id,
        value: Id,
    },
    For {
        is_async: bool,
        target: Id,
        iter: Id,
    },
    With {
        is_async: bool,
        items: Vec<Id>,
    },
    WithItem {
        optional_vars: Option<Id>,
    },
    ExceptHandler {
        name: Option<String>,
    },
    Global {
        names: Vec<String>,
        nonlocal: bool,
    },
    Delete {
        targets: Vec<Id>,
    },
    MatchCase {
        pattern: Id,
    },
    MatchAs {
        name: Option<String>,
    },
    MatchStar {
        name: Option<String>,
    },
    MatchMapping {
        rest: Option<String>,
    },
    TypeParam {
        name: String,
        class: &'static str,
    },
    NamedExpr {
        target: Id,
        value: Id,
    },
    BinOp {
        left: Id,
        op: Op,
        right: Id,
    },
    Comp {
        class: &'static str,
        generators: Vec<Id>,
    },
    Comprehension {
        target: Id,
    },
    Call {
        func: Id,
        args: Vec<Id>,
        keywords: Vec<Id>,
    },
    Constant(Const),
    Attribute {
        value: Id,
        attr: String,
    },
    Subscript {
        value: Id,
        slice: Id,
    },
    Starred,
    Name {
        id: String,
        ctx: Ctx,
    },
    Seq {
        class: &'static str,
        elts: Vec<Id>,
    },
    /// Any other node: only its children matter.
    Other(&'static str),
}

#[derive(Debug)]
pub struct Node {
    pub kind: Kind,
    pub children: Vec<Id>,
    pub line: u32,
    pub col: u32,
}

impl Node {
    /// CPython's class name, for the scan-facts dump.
    pub fn class(&self) -> &'static str {
        match &self.kind {
            Kind::Module => "Module",
            Kind::FunctionDef { is_async: true, .. } => "AsyncFunctionDef",
            Kind::FunctionDef { .. } => "FunctionDef",
            Kind::Lambda { .. } => "Lambda",
            Kind::ClassDef { .. } => "ClassDef",
            Kind::Arguments { .. } => "arguments",
            Kind::Arg { .. } => "arg",
            Kind::Keyword { .. } => "keyword",
            Kind::Alias { .. } => "alias",
            Kind::Import { .. } => "Import",
            Kind::ImportFrom { .. } => "ImportFrom",
            Kind::Assign { .. } => "Assign",
            Kind::AnnAssign { .. } => "AnnAssign",
            Kind::AugAssign { .. } => "AugAssign",
            Kind::For { is_async: true, .. } => "AsyncFor",
            Kind::For { .. } => "For",
            Kind::With { is_async: true, .. } => "AsyncWith",
            Kind::With { .. } => "With",
            Kind::WithItem { .. } => "withitem",
            Kind::ExceptHandler { .. } => "ExceptHandler",
            Kind::Global { nonlocal: true, .. } => "Nonlocal",
            Kind::Global { .. } => "Global",
            Kind::Delete { .. } => "Delete",
            Kind::MatchCase { .. } => "match_case",
            Kind::MatchAs { .. } => "MatchAs",
            Kind::MatchStar { .. } => "MatchStar",
            Kind::MatchMapping { .. } => "MatchMapping",
            Kind::TypeParam { class, .. }
            | Kind::Comp { class, .. }
            | Kind::Seq { class, .. }
            | Kind::Other(class) => class,
            Kind::NamedExpr { .. } => "NamedExpr",
            Kind::BinOp { .. } => "BinOp",
            Kind::Comprehension { .. } => "comprehension",
            Kind::Call { .. } => "Call",
            Kind::Constant(_) => "Constant",
            Kind::Attribute { .. } => "Attribute",
            Kind::Subscript { .. } => "Subscript",
            Kind::Starred => "Starred",
            Kind::Name { .. } => "Name",
        }
    }
}

pub struct Tree {
    pub nodes: Vec<Node>,
    pub root: Id,
}

/// Why the Rust scan leaves a file to the Python reference.
pub type Decline = String;

/// Read, normalize and parse one file the way `ast.parse(path.read_text())` sees it.
pub fn parse_file(path: &str) -> Result<Tree, Decline> {
    if path.contains('\0') {
        return Err("path holds a NUL".into());
    }
    // `read_text` follows a link; anything but a regular file there is left to it.
    let meta = std::fs::metadata(path).map_err(|e| format!("unreadable: {e}"))?;
    if !meta.is_file() {
        return Err("not a regular file".into());
    }
    let bytes = std::fs::read(path).map_err(|e| format!("unreadable: {e}"))?;
    let text = String::from_utf8(bytes).map_err(|_| "source is not UTF-8".to_owned())?;
    parse_source(&text)
}

pub fn parse_source(text: &str) -> Result<Tree, Decline> {
    if text.starts_with('\u{feff}') {
        return Err("source starts with a byte-order mark".into());
    }
    if text.contains('\0') {
        return Err("source holds a NUL".into());
    }
    // `read_text` uses universal newlines: CRLF and lone CR both become LF.
    let source = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut depth = 0usize;
    for byte in source.bytes() {
        match byte {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if depth > STACK_GUARD_BRACKETS {
            return Err("bracket bytes beyond the parser's stack guard".into());
        }
    }
    let options = ParseOptions::from(Mode::Module).with_target_version(ast::PythonVersion::PY312);
    let parsed = ruff_python_parser::parse_unchecked(&source, options);
    if let Some(error) = parsed.errors().first() {
        return Err(format!("parse error: {}", error.error));
    }
    if let Some(error) = parsed.unsupported_syntax_errors().first() {
        return Err(format!("not Python 3.12 syntax: {error}"));
    }
    let mut level = 0usize;
    for token in parsed.tokens().iter() {
        match token.kind() {
            TokenKind::Lpar | TokenKind::Lsqb | TokenKind::Lbrace if level >= MAX_BRACKETS => {
                return Err("more nested brackets than CPython's tokenizer allows".into());
            }
            TokenKind::Lpar | TokenKind::Lsqb | TokenKind::Lbrace => level += 1,
            TokenKind::Rpar | TokenKind::Rsqb | TokenKind::Rbrace => {
                level = level.saturating_sub(1)
            }
            _ => {}
        }
    }
    let ast::Mod::Module(module) = parsed.into_syntax() else {
        return Err("not a module".into());
    };
    let starts = std::iter::once(0)
        .chain(source.match_indices('\n').map(|(i, _)| i + 1))
        .collect();
    let mut lower = Lower {
        nodes: Vec::new(),
        starts,
        depth: 0,
    };
    let body = lower.stmts(&module.body)?;
    let root = lower.push(Kind::Module, body, 0);
    Ok(Tree {
        nodes: lower.nodes,
        root,
    })
}

struct Lower {
    nodes: Vec<Node>,
    starts: Vec<usize>,
    depth: usize,
}

fn cat(lists: &[&[Id]]) -> Vec<Id> {
    lists.concat()
}

impl Lower {
    fn push(&mut self, kind: Kind, children: Vec<Id>, offset: usize) -> Id {
        let line = self.starts.partition_point(|&start| start <= offset);
        let col = offset - self.starts[line - 1];
        self.nodes.push(Node {
            kind,
            children,
            line: line as u32,
            col: col as u32,
        });
        self.nodes.len() - 1
    }

    fn enter(&mut self) -> Result<(), Decline> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(format!("tree deeper than {MAX_DEPTH}"));
        }
        Ok(())
    }

    fn stmts(&mut self, body: &[Stmt]) -> Result<Vec<Id>, Decline> {
        body.iter().map(|s| self.stmt(s)).collect()
    }

    fn exprs(&mut self, exprs: &[Expr]) -> Result<Vec<Id>, Decline> {
        exprs.iter().map(|e| self.expr(e)).collect()
    }

    fn opt(&mut self, expr: Option<&Expr>) -> Result<Option<Id>, Decline> {
        expr.map(|e| self.expr(e)).transpose()
    }

    fn other(&mut self, class: &'static str, children: Vec<Id>, offset: usize) -> Id {
        self.push(Kind::Other(class), children, offset)
    }

    fn stmt(&mut self, stmt: &Stmt) -> Result<Id, Decline> {
        self.enter()?;
        let at = stmt.start().to_usize();
        let id = match stmt {
            Stmt::FunctionDef(f) => {
                let decorators = self.decorators(&f.decorator_list)?;
                let args = self.arguments(Some(&f.parameters), at)?;
                let returns = self.opt(f.returns.as_deref())?;
                let type_params = self.type_params(f.type_params.as_deref())?;
                let body = self.stmts(&f.body)?;
                let children = cat(&[
                    &[args],
                    &body,
                    &decorators,
                    returns.as_slice(),
                    &type_params,
                ]);
                let kind = Kind::FunctionDef {
                    name: f.name.to_string(),
                    is_async: f.is_async,
                    args,
                    body,
                    decorators,
                    returns,
                    type_params,
                };
                self.push(kind, children, at)
            }
            Stmt::ClassDef(c) => {
                let decorators = self.decorators(&c.decorator_list)?;
                let (bases, keywords) = match c.arguments.as_deref() {
                    Some(arguments) => (
                        self.exprs(&arguments.args)?,
                        self.keywords(&arguments.keywords)?,
                    ),
                    None => (Vec::new(), Vec::new()),
                };
                let type_params = self.type_params(c.type_params.as_deref())?;
                let body = self.stmts(&c.body)?;
                let children = cat(&[&bases, &keywords, &body, &decorators, &type_params]);
                self.push(
                    Kind::ClassDef {
                        name: c.name.to_string(),
                        bases,
                        keywords,
                        body,
                        decorators,
                    },
                    children,
                    at,
                )
            }
            Stmt::Return(s) => {
                let value = self.opt(s.value.as_deref())?;
                self.other("Return", value.into_iter().collect(), at)
            }
            Stmt::Delete(s) => {
                let targets = self.exprs(&s.targets)?;
                self.push(
                    Kind::Delete {
                        targets: targets.clone(),
                    },
                    targets,
                    at,
                )
            }
            Stmt::TypeAlias(s) => {
                let name = self.expr(&s.name)?;
                let type_params = self.type_params(s.type_params.as_deref())?;
                let value = self.expr(&s.value)?;
                self.other("TypeAlias", cat(&[&[name], &type_params, &[value]]), at)
            }
            Stmt::Assign(s) => {
                let targets = self.exprs(&s.targets)?;
                let value = self.expr(&s.value)?;
                let children = cat(&[&targets, &[value]]);
                self.push(Kind::Assign { targets, value }, children, at)
            }
            Stmt::AugAssign(s) => {
                let target = self.expr(&s.target)?;
                let value = self.expr(&s.value)?;
                self.push(Kind::AugAssign { target, value }, vec![target, value], at)
            }
            Stmt::AnnAssign(s) => {
                let target = self.expr(&s.target)?;
                let annotation = self.expr(&s.annotation)?;
                let value = self.opt(s.value.as_deref())?;
                let children = cat(&[&[target, annotation], value.as_slice()]);
                self.push(
                    Kind::AnnAssign {
                        target,
                        annotation,
                        value,
                    },
                    children,
                    at,
                )
            }
            Stmt::For(s) => {
                let target = self.expr(&s.target)?;
                let iter = self.expr(&s.iter)?;
                let body = self.stmts(&s.body)?;
                let orelse = self.stmts(&s.orelse)?;
                let children = cat(&[&[target, iter], &body, &orelse]);
                self.push(
                    Kind::For {
                        is_async: s.is_async,
                        target,
                        iter,
                    },
                    children,
                    at,
                )
            }
            Stmt::While(s) => {
                let test = self.expr(&s.test)?;
                let body = self.stmts(&s.body)?;
                let orelse = self.stmts(&s.orelse)?;
                self.other("While", cat(&[&[test], &body, &orelse]), at)
            }
            Stmt::If(s) => {
                let test = self.expr(&s.test)?;
                let body = self.stmts(&s.body)?;
                let orelse = self.elif(&s.elif_else_clauses)?;
                self.other("If", cat(&[&[test], &body, &orelse]), at)
            }
            Stmt::With(s) => {
                let mut items = Vec::new();
                for item in &s.items {
                    let context = self.expr(&item.context_expr)?;
                    let optional_vars = self.opt(item.optional_vars.as_deref())?;
                    let children = cat(&[&[context], optional_vars.as_slice()]);
                    items.push(self.push(
                        Kind::WithItem { optional_vars },
                        children,
                        item.start().to_usize(),
                    ));
                }
                let body = self.stmts(&s.body)?;
                let children = cat(&[&items, &body]);
                self.push(
                    Kind::With {
                        is_async: s.is_async,
                        items,
                    },
                    children,
                    at,
                )
            }
            Stmt::Match(s) => {
                let subject = self.expr(&s.subject)?;
                let mut cases = Vec::new();
                for case in &s.cases {
                    let pattern = self.pattern(&case.pattern)?;
                    let guard = self.opt(case.guard.as_deref())?;
                    let body = self.stmts(&case.body)?;
                    let children = cat(&[&[pattern], guard.as_slice(), &body]);
                    cases.push(self.push(
                        Kind::MatchCase { pattern },
                        children,
                        case.start().to_usize(),
                    ));
                }
                self.other("Match", cat(&[&[subject], &cases]), at)
            }
            Stmt::Raise(s) => {
                let exc = self.opt(s.exc.as_deref())?;
                let cause = self.opt(s.cause.as_deref())?;
                self.other("Raise", cat(&[exc.as_slice(), cause.as_slice()]), at)
            }
            Stmt::Try(s) => {
                let body = self.stmts(&s.body)?;
                let mut handlers = Vec::new();
                for handler in &s.handlers {
                    let ast::ExceptHandler::ExceptHandler(h) = handler;
                    let kind = self.opt(h.type_.as_deref())?;
                    let body = self.stmts(&h.body)?;
                    let children = cat(&[kind.as_slice(), &body]);
                    let name = h.name.as_ref().map(ToString::to_string);
                    handlers.push(self.push(
                        Kind::ExceptHandler { name },
                        children,
                        h.start().to_usize(),
                    ));
                }
                let orelse = self.stmts(&s.orelse)?;
                let finalbody = self.stmts(&s.finalbody)?;
                self.other(
                    if s.is_star { "TryStar" } else { "Try" },
                    cat(&[&body, &handlers, &orelse, &finalbody]),
                    at,
                )
            }
            Stmt::Assert(s) => {
                let test = self.expr(&s.test)?;
                let msg = self.opt(s.msg.as_deref())?;
                self.other("Assert", cat(&[&[test], msg.as_slice()]), at)
            }
            Stmt::Import(s) => {
                let names = self.aliases(&s.names);
                self.push(
                    Kind::Import {
                        names: names.clone(),
                    },
                    names,
                    at,
                )
            }
            Stmt::ImportFrom(s) => {
                let names = self.aliases(&s.names);
                let module = s.module.as_ref().map(ToString::to_string);
                self.push(
                    Kind::ImportFrom {
                        module,
                        names: names.clone(),
                        level: s.level,
                    },
                    names,
                    at,
                )
            }
            Stmt::Global(s) => {
                let names = s.names.iter().map(ToString::to_string).collect();
                self.push(
                    Kind::Global {
                        names,
                        nonlocal: false,
                    },
                    Vec::new(),
                    at,
                )
            }
            Stmt::Nonlocal(s) => {
                let names = s.names.iter().map(ToString::to_string).collect();
                self.push(
                    Kind::Global {
                        names,
                        nonlocal: true,
                    },
                    Vec::new(),
                    at,
                )
            }
            Stmt::Expr(s) => {
                let value = self.expr(&s.value)?;
                self.other("Expr", vec![value], at)
            }
            Stmt::Pass(_) => self.other("Pass", Vec::new(), at),
            Stmt::Break(_) => self.other("Break", Vec::new(), at),
            Stmt::Continue(_) => self.other("Continue", Vec::new(), at),
            Stmt::IpyEscapeCommand(_) => return Err("IPython escape command".into()),
        };
        self.depth -= 1;
        Ok(id)
    }

    /// CPython nests each `elif` as an `If` in the `orelse` of the one before it.
    fn elif(&mut self, clauses: &[ast::ElifElseClause]) -> Result<Vec<Id>, Decline> {
        let Some((clause, rest)) = clauses.split_first() else {
            return Ok(Vec::new());
        };
        let Some(test) = &clause.test else {
            return self.stmts(&clause.body);
        };
        self.enter()?;
        let test = self.expr(test)?;
        let body = self.stmts(&clause.body)?;
        let orelse = self.elif(rest)?;
        self.depth -= 1;
        Ok(vec![self.other(
            "If",
            cat(&[&[test], &body, &orelse]),
            clause.start().to_usize(),
        )])
    }

    fn decorators(&mut self, decorators: &[ast::Decorator]) -> Result<Vec<Id>, Decline> {
        decorators
            .iter()
            .map(|d| self.expr(&d.expression))
            .collect()
    }

    fn keywords(&mut self, keywords: &[ast::Keyword]) -> Result<Vec<Id>, Decline> {
        let mut ids = Vec::new();
        for keyword in keywords {
            let value = self.expr(&keyword.value)?;
            let arg = keyword.arg.as_ref().map(ToString::to_string);
            ids.push(self.push(
                Kind::Keyword { arg, value },
                vec![value],
                keyword.start().to_usize(),
            ));
        }
        Ok(ids)
    }

    fn aliases(&mut self, aliases: &[ast::Alias]) -> Vec<Id> {
        aliases
            .iter()
            .map(|a| {
                let kind = Kind::Alias {
                    name: a.name.to_string(),
                    asname: a.asname.as_ref().map(ToString::to_string),
                };
                self.push(kind, Vec::new(), a.start().to_usize())
            })
            .collect()
    }

    fn type_params(&mut self, params: Option<&ast::TypeParams>) -> Result<Vec<Id>, Decline> {
        let Some(params) = params else {
            return Ok(Vec::new());
        };
        let mut ids = Vec::new();
        for param in &params.type_params {
            let at = param.start().to_usize();
            let (name, class, bound) = match param {
                ast::TypeParam::TypeVar(t) => (&t.name, "TypeVar", self.opt(t.bound.as_deref())?),
                ast::TypeParam::ParamSpec(t) => (&t.name, "ParamSpec", None),
                ast::TypeParam::TypeVarTuple(t) => (&t.name, "TypeVarTuple", None),
            };
            ids.push(self.push(
                Kind::TypeParam {
                    name: name.to_string(),
                    class,
                },
                bound.into_iter().collect(),
                at,
            ));
        }
        Ok(ids)
    }

    fn parameter(&mut self, parameter: &ast::Parameter) -> Result<Id, Decline> {
        let annotation = self.opt(parameter.annotation.as_deref())?;
        let kind = Kind::Arg {
            name: parameter.name.to_string(),
            annotation,
        };
        Ok(self.push(
            kind,
            annotation.into_iter().collect(),
            parameter.start().to_usize(),
        ))
    }

    /// CPython's `arguments`: `defaults` holds the positional defaults only, and
    /// `kw_defaults` one entry, possibly empty, per keyword-only parameter.
    fn arguments(
        &mut self,
        parameters: Option<&ast::Parameters>,
        at: usize,
    ) -> Result<Id, Decline> {
        let (mut posonly, mut args, mut kwonly, mut defaults, mut kw_defaults) =
            (vec![], vec![], vec![], vec![], vec![]);
        let (mut vararg, mut kwarg) = (None, None);
        if let Some(p) = parameters {
            for (list, out) in [(&p.posonlyargs, &mut posonly), (&p.args, &mut args)] {
                for parameter in list {
                    out.push(self.parameter(&parameter.parameter)?);
                }
            }
            vararg = p.vararg.as_deref().map(|v| self.parameter(v)).transpose()?;
            for parameter in &p.kwonlyargs {
                kwonly.push(self.parameter(&parameter.parameter)?);
            }
            kwarg = p.kwarg.as_deref().map(|v| self.parameter(v)).transpose()?;
            for parameter in p.posonlyargs.iter().chain(&p.args) {
                if let Some(default) = parameter.default.as_deref() {
                    defaults.push(self.expr(default)?);
                }
            }
            for parameter in &p.kwonlyargs {
                kw_defaults.push(self.opt(parameter.default.as_deref())?);
            }
        }
        let present: Vec<Id> = kw_defaults.iter().flatten().copied().collect();
        let children = cat(&[
            &posonly,
            &args,
            vararg.as_slice(),
            &kwonly,
            &present,
            kwarg.as_slice(),
            &defaults,
        ]);
        let kind = Kind::Arguments {
            posonly,
            args,
            vararg,
            kwonly,
            kw_defaults,
            kwarg,
            defaults,
        };
        Ok(self.push(kind, children, at))
    }

    fn comprehensions(&mut self, generators: &[ast::Comprehension]) -> Result<Vec<Id>, Decline> {
        let mut ids = Vec::new();
        for generator in generators {
            let target = self.expr(&generator.target)?;
            let iter = self.expr(&generator.iter)?;
            let ifs = self.exprs(&generator.ifs)?;
            let children = cat(&[&[target, iter], &ifs]);
            ids.push(self.push(
                Kind::Comprehension { target },
                children,
                generator.start().to_usize(),
            ));
        }
        Ok(ids)
    }

    fn interpolations(
        &mut self,
        elements: &ast::InterpolatedStringElements,
    ) -> Result<Vec<Id>, Decline> {
        let mut ids = Vec::new();
        for element in elements.iter() {
            if let ast::InterpolatedStringElement::Interpolation(i) = element {
                let value = self.expr(&i.expression)?;
                let mut children = vec![value];
                if let Some(spec) = &i.format_spec {
                    let inner = self.interpolations(&spec.elements)?;
                    children.push(self.other("JoinedStr", inner, spec.start().to_usize()));
                }
                ids.push(self.other("FormattedValue", children, i.start().to_usize()));
            }
        }
        Ok(ids)
    }

    fn pattern(&mut self, pattern: &Pattern) -> Result<Id, Decline> {
        self.enter()?;
        let at = pattern.start().to_usize();
        let id = match pattern {
            Pattern::MatchValue(p) => {
                let value = self.expr(&p.value)?;
                self.other("MatchValue", vec![value], at)
            }
            Pattern::MatchSingleton(_) => self.other("MatchSingleton", Vec::new(), at),
            Pattern::MatchSequence(p) => {
                let patterns = self.patterns(&p.patterns)?;
                self.other("MatchSequence", patterns, at)
            }
            Pattern::MatchMapping(p) => {
                let keys = self.exprs(&p.keys)?;
                let patterns = self.patterns(&p.patterns)?;
                let rest = p.rest.as_ref().map(ToString::to_string);
                self.push(Kind::MatchMapping { rest }, cat(&[&keys, &patterns]), at)
            }
            Pattern::MatchClass(p) => {
                let cls = self.expr(&p.cls)?;
                let patterns = self.patterns(&p.arguments.patterns)?;
                let mut keywords = Vec::new();
                for keyword in &p.arguments.keywords {
                    keywords.push(self.pattern(&keyword.pattern)?);
                }
                self.other("MatchClass", cat(&[&[cls], &patterns, &keywords]), at)
            }
            Pattern::MatchStar(p) => self.push(
                Kind::MatchStar {
                    name: p.name.as_ref().map(ToString::to_string),
                },
                Vec::new(),
                at,
            ),
            Pattern::MatchAs(p) => {
                let inner = p.pattern.as_deref().map(|q| self.pattern(q)).transpose()?;
                let name = p.name.as_ref().map(ToString::to_string);
                self.push(Kind::MatchAs { name }, inner.into_iter().collect(), at)
            }
            Pattern::MatchOr(p) => {
                let patterns = self.patterns(&p.patterns)?;
                self.other("MatchOr", patterns, at)
            }
        };
        self.depth -= 1;
        Ok(id)
    }

    fn patterns(&mut self, patterns: &[Pattern]) -> Result<Vec<Id>, Decline> {
        patterns.iter().map(|p| self.pattern(p)).collect()
    }

    fn expr(&mut self, expr: &Expr) -> Result<Id, Decline> {
        self.enter()?;
        let at = expr.start().to_usize();
        let ctx = |c: &ast::ExprContext| match c {
            ast::ExprContext::Store => Ctx::Store,
            ast::ExprContext::Del => Ctx::Del,
            _ => Ctx::Load,
        };
        let id = match expr {
            Expr::BoolOp(e) => {
                let values = self.exprs(&e.values)?;
                self.other("BoolOp", values, at)
            }
            Expr::Named(e) => {
                let target = self.expr(&e.target)?;
                let value = self.expr(&e.value)?;
                self.push(Kind::NamedExpr { target, value }, vec![target, value], at)
            }
            Expr::BinOp(e) => {
                let left = self.expr(&e.left)?;
                let right = self.expr(&e.right)?;
                let op = match e.op {
                    ast::Operator::Add => Op::Add,
                    ast::Operator::Div => Op::Div,
                    _ => Op::Other,
                };
                self.push(Kind::BinOp { left, op, right }, vec![left, right], at)
            }
            Expr::UnaryOp(e) => {
                let operand = self.expr(&e.operand)?;
                self.other("UnaryOp", vec![operand], at)
            }
            Expr::Lambda(e) => {
                let args = self.arguments(e.parameters.as_deref(), at)?;
                let body = self.expr(&e.body)?;
                self.push(Kind::Lambda { args, body }, vec![args, body], at)
            }
            Expr::If(e) => {
                let test = self.expr(&e.test)?;
                let body = self.expr(&e.body)?;
                let orelse = self.expr(&e.orelse)?;
                self.other("IfExp", vec![test, body, orelse], at)
            }
            Expr::Dict(e) => {
                let mut keys = Vec::new();
                for item in &e.items {
                    keys.extend(self.opt(item.key.as_ref())?);
                }
                let mut values = Vec::new();
                for item in &e.items {
                    values.push(self.expr(&item.value)?);
                }
                self.other("Dict", cat(&[&keys, &values]), at)
            }
            Expr::Set(e) => {
                let elts = self.exprs(&e.elts)?;
                self.push(
                    Kind::Seq {
                        class: "Set",
                        elts: elts.clone(),
                    },
                    elts,
                    at,
                )
            }
            Expr::ListComp(e) => self.comp("ListComp", &[&e.elt], &e.generators, at)?,
            Expr::SetComp(e) => self.comp("SetComp", &[&e.elt], &e.generators, at)?,
            Expr::DictComp(e) => self.comp("DictComp", &[&e.key, &e.value], &e.generators, at)?,
            Expr::Generator(e) => self.comp("GeneratorExp", &[&e.elt], &e.generators, at)?,
            Expr::Await(e) => {
                let value = self.expr(&e.value)?;
                self.other("Await", vec![value], at)
            }
            Expr::Yield(e) => {
                let value = self.opt(e.value.as_deref())?;
                self.other("Yield", value.into_iter().collect(), at)
            }
            Expr::YieldFrom(e) => {
                let value = self.expr(&e.value)?;
                self.other("YieldFrom", vec![value], at)
            }
            Expr::Compare(e) => {
                let left = self.expr(&e.left)?;
                let comparators = self.exprs(&e.comparators)?;
                self.other("Compare", cat(&[&[left], &comparators]), at)
            }
            Expr::Call(e) => {
                let func = self.expr(&e.func)?;
                let args = self.exprs(&e.arguments.args)?;
                let keywords = self.keywords(&e.arguments.keywords)?;
                let children = cat(&[&[func], &args, &keywords]);
                self.push(
                    Kind::Call {
                        func,
                        args,
                        keywords,
                    },
                    children,
                    at,
                )
            }
            Expr::FString(e) => {
                let mut values = Vec::new();
                for part in e.value.iter() {
                    if let ast::FStringPart::FString(f) = part {
                        values.extend(self.interpolations(&f.elements)?);
                    }
                }
                self.other("JoinedStr", values, at)
            }
            Expr::TString(_) => return Err("template string".into()),
            Expr::StringLiteral(e) => {
                let value = e.value.to_str();
                // ruff turns an escaped lone surrogate into U+FFFD; CPython keeps it.
                if value.contains('\u{fffd}') {
                    return Err("string literal holds U+FFFD".into());
                }
                self.push(Kind::Constant(Const::Str(value.to_owned())), Vec::new(), at)
            }
            Expr::NumberLiteral(e) => {
                let value = match &e.value {
                    ast::Number::Int(i) => i.as_i64().map_or(Const::Big, |v| Const::Int(v, false)),
                    _ => Const::Other,
                };
                self.push(Kind::Constant(value), Vec::new(), at)
            }
            Expr::BooleanLiteral(e) => self.push(
                Kind::Constant(Const::Int(i64::from(e.value), true)),
                Vec::new(),
                at,
            ),
            Expr::BytesLiteral(_) | Expr::NoneLiteral(_) | Expr::EllipsisLiteral(_) => {
                self.push(Kind::Constant(Const::Other), Vec::new(), at)
            }
            Expr::Attribute(e) => {
                let value = self.expr(&e.value)?;
                self.push(
                    Kind::Attribute {
                        value,
                        attr: e.attr.to_string(),
                    },
                    vec![value],
                    at,
                )
            }
            Expr::Subscript(e) => {
                let value = self.expr(&e.value)?;
                let slice = self.expr(&e.slice)?;
                self.push(Kind::Subscript { value, slice }, vec![value, slice], at)
            }
            Expr::Starred(e) => {
                let value = self.expr(&e.value)?;
                self.push(Kind::Starred, vec![value], at)
            }
            Expr::Name(e) => self.push(
                Kind::Name {
                    id: e.id.to_string(),
                    ctx: ctx(&e.ctx),
                },
                Vec::new(),
                at,
            ),
            Expr::List(e) => {
                let elts = self.exprs(&e.elts)?;
                self.push(
                    Kind::Seq {
                        class: "List",
                        elts: elts.clone(),
                    },
                    elts,
                    at,
                )
            }
            Expr::Tuple(e) => {
                let elts = self.exprs(&e.elts)?;
                self.push(
                    Kind::Seq {
                        class: "Tuple",
                        elts: elts.clone(),
                    },
                    elts,
                    at,
                )
            }
            Expr::Slice(e) => {
                let lower = self.opt(e.lower.as_deref())?;
                let upper = self.opt(e.upper.as_deref())?;
                let step = self.opt(e.step.as_deref())?;
                self.other(
                    "Slice",
                    cat(&[lower.as_slice(), upper.as_slice(), step.as_slice()]),
                    at,
                )
            }
            Expr::IpyEscapeCommand(_) => return Err("IPython escape command".into()),
        };
        self.depth -= 1;
        Ok(id)
    }

    fn comp(
        &mut self,
        class: &'static str,
        elts: &[&Expr],
        generators: &[ast::Comprehension],
        at: usize,
    ) -> Result<Id, Decline> {
        let elts = elts
            .iter()
            .map(|e| self.expr(e))
            .collect::<Result<Vec<_>, _>>()?;
        let generators = self.comprehensions(generators)?;
        let children = cat(&[&elts, &generators]);
        Ok(self.push(Kind::Comp { class, generators }, children, at))
    }
}
