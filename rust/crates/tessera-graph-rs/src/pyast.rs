//! CPython's `ast` module, as far as the evidence reads it.
//!
//! Ruff parses; this module rebuilds the tree CPython 3.14 builds: the same node
//! kinds, the same field order for `ast.iter_child_nodes`, adjacent string parts
//! joined, f-string and t-string literal parts as `Constant` nodes, `elif` as a
//! nested `If`. The scan ports Python code that walks this tree, so walk order is
//! part of the contract.

use anyhow::{Result, bail};
use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange};

pub type Id = u32;

#[derive(Clone, Debug, PartialEq)]
pub enum Const {
    Str(String),
    Bytes(Vec<u8>),
    /// An int that fits i64, else `None` (Python's ints are unbounded).
    Int(Option<i64>, String),
    Bool(bool),
    Float(f64),
    /// A literal imaginary number: its real part is always 0.
    Complex(f64),
    NoneValue,
    Ellipsis,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ctx {
    Load,
    Store,
    Del,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Div,
    Add,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompKind {
    List,
    Set,
    Dict,
    Generator,
}

#[derive(Clone, Debug)]
pub enum K {
    Module {
        body: Vec<Id>,
    },
    FunctionDef {
        name: String,
        args: Id,
        body: Vec<Id>,
        decorators: Vec<Id>,
        returns: Option<Id>,
        type_params: Vec<Id>,
    },
    ClassDef {
        name: String,
        bases: Vec<Id>,
        keywords: Vec<Id>,
        body: Vec<Id>,
        decorators: Vec<Id>,
        type_params: Vec<Id>,
    },
    Return {
        value: Option<Id>,
    },
    Delete {
        targets: Vec<Id>,
    },
    Assign {
        targets: Vec<Id>,
        value: Id,
    },
    TypeAlias {
        name: Id,
        type_params: Vec<Id>,
        value: Id,
    },
    AugAssign {
        target: Id,
        value: Id,
    },
    AnnAssign {
        target: Id,
        annotation: Id,
        value: Option<Id>,
    },
    For {
        target: Id,
        iter: Id,
        body: Vec<Id>,
        orelse: Vec<Id>,
    },
    While {
        test: Id,
        body: Vec<Id>,
        orelse: Vec<Id>,
    },
    If {
        test: Id,
        body: Vec<Id>,
        orelse: Vec<Id>,
    },
    With {
        items: Vec<Id>,
        body: Vec<Id>,
    },
    Match {
        subject: Id,
        cases: Vec<Id>,
    },
    Raise {
        exc: Option<Id>,
        cause: Option<Id>,
    },
    Try {
        body: Vec<Id>,
        handlers: Vec<Id>,
        orelse: Vec<Id>,
        finalbody: Vec<Id>,
    },
    Assert {
        test: Id,
        msg: Option<Id>,
    },
    Import {
        names: Vec<Id>,
    },
    ImportFrom {
        module: Option<String>,
        names: Vec<Id>,
        level: u32,
    },
    Global {
        names: Vec<String>,
    },
    Nonlocal {
        names: Vec<String>,
    },
    ExprStmt {
        value: Id,
    },
    /// `break` or `continue`.
    Simple,
    Pass,
    BoolOp {
        values: Vec<Id>,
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
    UnaryOp {
        /// `-`, `+`, `~` or `n` (not).
        op: char,
        operand: Id,
    },
    Lambda {
        args: Id,
        body: Id,
    },
    IfExp {
        test: Id,
        body: Id,
        orelse: Id,
    },
    Dict {
        keys: Vec<Option<Id>>,
        values: Vec<Id>,
    },
    Set {
        elts: Vec<Id>,
    },
    Comp {
        kind: CompKind,
        elt: Id,
        value: Option<Id>,
        generators: Vec<Id>,
    },
    Await {
        value: Id,
    },
    Yield {
        value: Option<Id>,
    },
    YieldFrom {
        value: Id,
    },
    Compare {
        left: Id,
        comparators: Vec<Id>,
    },
    Call {
        func: Id,
        args: Vec<Id>,
        keywords: Vec<Id>,
    },
    FormattedValue {
        value: Id,
        format_spec: Option<Id>,
    },
    Interpolation {
        value: Id,
        format_spec: Option<Id>,
    },
    JoinedStr {
        values: Vec<Id>,
    },
    TemplateStr {
        values: Vec<Id>,
    },
    Constant(Const),
    Attribute {
        value: Id,
        attr: String,
        ctx: Ctx,
    },
    Subscript {
        value: Id,
        slice: Id,
        ctx: Ctx,
    },
    Starred {
        value: Id,
        ctx: Ctx,
    },
    Name {
        id: String,
        ctx: Ctx,
    },
    List {
        elts: Vec<Id>,
        ctx: Ctx,
    },
    Tuple {
        elts: Vec<Id>,
        ctx: Ctx,
    },
    Slice {
        lower: Option<Id>,
        upper: Option<Id>,
        step: Option<Id>,
    },
    Comprehension {
        target: Id,
        iter: Id,
        ifs: Vec<Id>,
        is_async: bool,
    },
    ExceptHandler {
        type_: Option<Id>,
        name: Option<String>,
        body: Vec<Id>,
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
        arg: String,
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
    WithItem {
        context_expr: Id,
        optional_vars: Option<Id>,
    },
    MatchCase {
        pattern: Id,
        guard: Option<Id>,
        body: Vec<Id>,
    },
    MatchValue {
        value: Id,
    },
    MatchSingleton,
    MatchSequence {
        patterns: Vec<Id>,
    },
    MatchMapping {
        keys: Vec<Id>,
        patterns: Vec<Id>,
        rest: Option<String>,
    },
    MatchClass {
        cls: Id,
        patterns: Vec<Id>,
        kwd_patterns: Vec<Id>,
    },
    MatchStar {
        name: Option<String>,
    },
    MatchAs {
        pattern: Option<Id>,
        name: Option<String>,
    },
    MatchOr {
        patterns: Vec<Id>,
    },
    TypeVar {
        name: String,
        bound: Option<Id>,
        default: Option<Id>,
    },
    ParamSpec {
        name: String,
        default: Option<Id>,
    },
    TypeVarTuple {
        name: String,
        default: Option<Id>,
    },
}

pub struct Node {
    pub k: K,
    pub line: u32,
    /// For `For` and `FunctionDef`: whether it is the async variant.
    pub is_async: bool,
}

pub struct Tree {
    pub nodes: Vec<Node>,
    pub root: Id,
}

impl Tree {
    pub fn k(&self, id: Id) -> &K {
        &self.nodes[id as usize].k
    }

    pub fn line(&self, id: Id) -> u32 {
        self.nodes[id as usize].line
    }

    /// `ast.iter_child_nodes`, without the `ctx` and operator singletons.
    pub fn children(&self, id: Id, out: &mut Vec<Id>) {
        fn o(out: &mut Vec<Id>, v: &Option<Id>) {
            out.extend(v.iter().copied());
        }
        match self.k(id) {
            K::Module { body } => out.extend(body),
            K::FunctionDef {
                args,
                body,
                decorators,
                returns,
                type_params,
                ..
            } => {
                out.push(*args);
                out.extend(body);
                out.extend(decorators);
                o(out, returns);
                out.extend(type_params);
            }
            K::ClassDef {
                bases,
                keywords,
                body,
                decorators,
                type_params,
                ..
            } => {
                out.extend(bases);
                out.extend(keywords);
                out.extend(body);
                out.extend(decorators);
                out.extend(type_params);
            }
            K::Return { value } | K::Yield { value } => o(out, value),
            K::Delete { targets } => out.extend(targets),
            K::Assign { targets, value } => {
                out.extend(targets);
                out.push(*value);
            }
            K::TypeAlias {
                name,
                type_params,
                value,
            } => {
                out.push(*name);
                out.extend(type_params);
                out.push(*value);
            }
            K::AugAssign { target, value } | K::NamedExpr { target, value } => {
                out.extend([*target, *value])
            }
            K::AnnAssign {
                target,
                annotation,
                value,
            } => {
                out.extend([*target, *annotation]);
                o(out, value);
            }
            K::For {
                target,
                iter,
                body,
                orelse,
            } => {
                out.extend([*target, *iter]);
                out.extend(body);
                out.extend(orelse);
            }
            K::While { test, body, orelse } | K::If { test, body, orelse } => {
                out.push(*test);
                out.extend(body);
                out.extend(orelse);
            }
            K::With { items, body } => {
                out.extend(items);
                out.extend(body);
            }
            K::Match { subject, cases } => {
                out.push(*subject);
                out.extend(cases);
            }
            K::Raise { exc, cause } => {
                o(out, exc);
                o(out, cause);
            }
            K::Try {
                body,
                handlers,
                orelse,
                finalbody,
            } => {
                out.extend(body);
                out.extend(handlers);
                out.extend(orelse);
                out.extend(finalbody);
            }
            K::Assert { test, msg } => {
                out.push(*test);
                o(out, msg);
            }
            K::Import { names } | K::ImportFrom { names, .. } => out.extend(names),
            K::ExprStmt { value }
            | K::Await { value }
            | K::YieldFrom { value }
            | K::MatchValue { value } => out.push(*value),
            K::BoolOp { values } | K::JoinedStr { values } | K::TemplateStr { values } => {
                out.extend(values)
            }
            K::BinOp { left, right, .. } => out.extend([*left, *right]),
            K::UnaryOp { operand, .. } => out.push(*operand),
            K::Lambda { args, body } => out.extend([*args, *body]),
            K::IfExp { test, body, orelse } => out.extend([*test, *body, *orelse]),
            K::Dict { keys, values } => {
                out.extend(keys.iter().flatten());
                out.extend(values);
            }
            K::Set { elts } | K::List { elts, .. } | K::Tuple { elts, .. } => out.extend(elts),
            K::Comp {
                elt,
                value,
                generators,
                ..
            } => {
                out.push(*elt);
                o(out, value);
                out.extend(generators);
            }
            K::Compare { left, comparators } => {
                out.push(*left);
                out.extend(comparators);
            }
            K::Call {
                func,
                args,
                keywords,
            } => {
                out.push(*func);
                out.extend(args);
                out.extend(keywords);
            }
            K::FormattedValue { value, format_spec } | K::Interpolation { value, format_spec } => {
                out.push(*value);
                o(out, format_spec);
            }
            K::Attribute { value, .. } | K::Starred { value, .. } | K::Keyword { value, .. } => {
                out.push(*value)
            }
            K::Subscript { value, slice, .. } => out.extend([*value, *slice]),
            K::Slice { lower, upper, step } => {
                o(out, lower);
                o(out, upper);
                o(out, step);
            }
            K::Comprehension {
                target, iter, ifs, ..
            } => {
                out.extend([*target, *iter]);
                out.extend(ifs);
            }
            K::ExceptHandler { type_, body, .. } => {
                o(out, type_);
                out.extend(body);
            }
            K::Arguments {
                posonly,
                args,
                vararg,
                kwonly,
                kw_defaults,
                kwarg,
                defaults,
            } => {
                out.extend(posonly);
                out.extend(args);
                o(out, vararg);
                out.extend(kwonly);
                out.extend(kw_defaults.iter().flatten());
                o(out, kwarg);
                out.extend(defaults);
            }
            K::Arg { annotation, .. } => o(out, annotation),
            K::WithItem {
                context_expr,
                optional_vars,
            } => {
                out.push(*context_expr);
                o(out, optional_vars);
            }
            K::MatchCase {
                pattern,
                guard,
                body,
            } => {
                out.push(*pattern);
                o(out, guard);
                out.extend(body);
            }
            K::MatchSequence { patterns } | K::MatchOr { patterns } => out.extend(patterns),
            K::MatchMapping { keys, patterns, .. } => {
                out.extend(keys);
                out.extend(patterns);
            }
            K::MatchClass {
                cls,
                patterns,
                kwd_patterns,
            } => {
                out.push(*cls);
                out.extend(patterns);
                out.extend(kwd_patterns);
            }
            K::MatchAs { pattern, .. } => o(out, pattern),
            K::TypeVar { bound, default, .. } => {
                o(out, bound);
                o(out, default);
            }
            K::ParamSpec { default, .. } | K::TypeVarTuple { default, .. } => o(out, default),
            K::Global { .. }
            | K::Nonlocal { .. }
            | K::Simple
            | K::Pass
            | K::Constant(_)
            | K::Name { .. }
            | K::Alias { .. }
            | K::MatchSingleton
            | K::MatchStar { .. } => {}
        }
    }

    pub fn child_list(&self, id: Id) -> Vec<Id> {
        let mut out = Vec::new();
        self.children(id, &mut out);
        out
    }

    /// `ast.walk`: breadth first, the node itself first.
    pub fn walk(&self, id: Id) -> Vec<Id> {
        let mut out = vec![id];
        let mut index = 0;
        while index < out.len() {
            let node = out[index];
            self.children(node, &mut out);
            index += 1;
        }
        out
    }

    pub fn str_const(&self, id: Id) -> Option<&str> {
        match self.k(id) {
            K::Constant(Const::Str(value)) => Some(value),
            _ => None,
        }
    }

    pub fn name_id(&self, id: Id) -> Option<&str> {
        match self.k(id) {
            K::Name { id, .. } => Some(id),
            _ => None,
        }
    }

    pub fn is_function(&self, id: Id) -> bool {
        matches!(self.k(id), K::FunctionDef { .. })
    }
}

/// Parse like `ast.parse(source)`. A syntax error is an error, as it is there.
pub fn parse(source: &str) -> Result<Tree> {
    if source.contains('\0') {
        bail!("source code string cannot contain null bytes");
    }
    if source.starts_with('\u{feff}') {
        bail!("invalid non-printable character U+FEFF");
    }
    let parsed = match ruff_python_parser::parse_module(source) {
        Ok(parsed) => parsed,
        Err(error) => bail!("{error}"),
    };
    let mut builder = Builder {
        nodes: Vec::new(),
        source,
        lines: line_starts(source),
    };
    let body = builder.stmts(&parsed.syntax().body)?;
    let root = builder.push(K::Module { body }, TextRange::default(), false);
    Ok(Tree {
        nodes: builder.nodes,
        root,
    })
}

fn line_starts(source: &str) -> Vec<u32> {
    let mut starts = vec![0];
    let bytes = source.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'\n' => starts.push(index as u32 + 1),
            b'\r' if bytes.get(index + 1) != Some(&b'\n') => starts.push(index as u32 + 1),
            _ => {}
        }
        index += 1;
    }
    starts
}

struct Builder<'a> {
    nodes: Vec<Node>,
    source: &'a str,
    lines: Vec<u32>,
}

impl Builder<'_> {
    fn push(&mut self, k: K, range: TextRange, is_async: bool) -> Id {
        let offset = u32::from(range.start());
        let line = self.lines.partition_point(|&start| start <= offset) as u32;
        self.nodes.push(Node { k, line, is_async });
        (self.nodes.len() - 1) as Id
    }

    fn stmts(&mut self, body: &[Stmt]) -> Result<Vec<Id>> {
        body.iter().map(|stmt| self.stmt(stmt)).collect()
    }

    fn exprs<'e>(&mut self, items: impl IntoIterator<Item = &'e Expr>) -> Result<Vec<Id>> {
        items.into_iter().map(|expr| self.expr(expr)).collect()
    }

    fn opt(&mut self, expr: Option<&Expr>) -> Result<Option<Id>> {
        expr.map(|expr| self.expr(expr)).transpose()
    }

    fn decorators(&mut self, list: &[ast::Decorator]) -> Result<Vec<Id>> {
        self.exprs(list.iter().map(|d| &d.expression))
    }

    fn type_params(&mut self, params: Option<&ast::TypeParams>) -> Result<Vec<Id>> {
        let Some(params) = params else {
            return Ok(Vec::new());
        };
        params
            .type_params
            .iter()
            .map(|param| {
                Ok(match param {
                    ast::TypeParam::TypeVar(p) => {
                        let bound = self.opt(p.bound.as_deref())?;
                        let default = self.opt(p.default.as_deref())?;
                        self.push(
                            K::TypeVar {
                                name: p.name.to_string(),
                                bound,
                                default,
                            },
                            p.range,
                            false,
                        )
                    }
                    ast::TypeParam::ParamSpec(p) => {
                        let default = self.opt(p.default.as_deref())?;
                        self.push(
                            K::ParamSpec {
                                name: p.name.to_string(),
                                default,
                            },
                            p.range,
                            false,
                        )
                    }
                    ast::TypeParam::TypeVarTuple(p) => {
                        let default = self.opt(p.default.as_deref())?;
                        self.push(
                            K::TypeVarTuple {
                                name: p.name.to_string(),
                                default,
                            },
                            p.range,
                            false,
                        )
                    }
                })
            })
            .collect()
    }

    fn arg(&mut self, param: &ast::Parameter) -> Result<Id> {
        let annotation = self.opt(param.annotation.as_deref())?;
        Ok(self.push(
            K::Arg {
                arg: param.name.to_string(),
                annotation,
            },
            param.range,
            false,
        ))
    }

    fn arguments(&mut self, params: Option<&ast::Parameters>, range: TextRange) -> Result<Id> {
        let Some(p) = params else {
            let k = K::Arguments {
                posonly: vec![],
                args: vec![],
                vararg: None,
                kwonly: vec![],
                kw_defaults: vec![],
                kwarg: None,
                defaults: vec![],
            };
            return Ok(self.push(k, range, false));
        };
        let mut posonly = Vec::new();
        let mut args = Vec::new();
        let mut defaults = Vec::new();
        for (list, out) in [(&p.posonlyargs, &mut posonly), (&p.args, &mut args)] {
            for param in list {
                out.push(self.arg(&param.parameter)?);
                if let Some(default) = &param.default {
                    defaults.push(self.expr(default)?);
                }
            }
        }
        let vararg = p.vararg.as_deref().map(|a| self.arg(a)).transpose()?;
        let mut kwonly = Vec::new();
        let mut kw_defaults = Vec::new();
        for param in &p.kwonlyargs {
            kwonly.push(self.arg(&param.parameter)?);
            kw_defaults.push(self.opt(param.default.as_deref())?);
        }
        let kwarg = p.kwarg.as_deref().map(|a| self.arg(a)).transpose()?;
        Ok(self.push(
            K::Arguments {
                posonly,
                args,
                vararg,
                kwonly,
                kw_defaults,
                kwarg,
                defaults,
            },
            p.range,
            false,
        ))
    }

    fn call_arguments(&mut self, arguments: &ast::Arguments) -> Result<(Vec<Id>, Vec<Id>)> {
        let args = self.exprs(arguments.args.iter())?;
        let mut keywords = Vec::new();
        for keyword in &arguments.keywords {
            let value = self.expr(&keyword.value)?;
            keywords.push(self.push(
                K::Keyword {
                    arg: keyword.arg.as_ref().map(|a| a.to_string()),
                    value,
                },
                keyword.range,
                false,
            ));
        }
        Ok((args, keywords))
    }

    fn aliases(&mut self, names: &[ast::Alias]) -> Vec<Id> {
        names
            .iter()
            .map(|alias| {
                self.push(
                    K::Alias {
                        name: alias.name.to_string(),
                        asname: alias.asname.as_ref().map(|a| a.to_string()),
                    },
                    alias.range,
                    false,
                )
            })
            .collect()
    }

    fn stmt(&mut self, stmt: &Stmt) -> Result<Id> {
        let range = stmt.range();
        let mut is_async = false;
        let k = match stmt {
            Stmt::FunctionDef(s) => {
                is_async = s.is_async;
                let decorators = self.decorators(&s.decorator_list)?;
                let type_params = self.type_params(s.type_params.as_deref())?;
                let args = self.arguments(Some(&s.parameters), s.parameters.range)?;
                let returns = self.opt(s.returns.as_deref())?;
                let body = self.stmts(&s.body)?;
                K::FunctionDef {
                    name: s.name.to_string(),
                    args,
                    body,
                    decorators,
                    returns,
                    type_params,
                }
            }
            Stmt::ClassDef(s) => {
                let decorators = self.decorators(&s.decorator_list)?;
                let type_params = self.type_params(s.type_params.as_deref())?;
                let (bases, keywords) = match &s.arguments {
                    Some(arguments) => self.call_arguments(arguments)?,
                    None => (vec![], vec![]),
                };
                let body = self.stmts(&s.body)?;
                K::ClassDef {
                    name: s.name.to_string(),
                    bases,
                    keywords,
                    body,
                    decorators,
                    type_params,
                }
            }
            Stmt::Return(s) => K::Return {
                value: self.opt(s.value.as_deref())?,
            },
            Stmt::Delete(s) => K::Delete {
                targets: self.exprs(&s.targets)?,
            },
            Stmt::TypeAlias(s) => {
                let name = self.expr(&s.name)?;
                let type_params = self.type_params(s.type_params.as_deref())?;
                K::TypeAlias {
                    name,
                    type_params,
                    value: self.expr(&s.value)?,
                }
            }
            Stmt::Assign(s) => K::Assign {
                targets: self.exprs(&s.targets)?,
                value: self.expr(&s.value)?,
            },
            Stmt::AugAssign(s) => K::AugAssign {
                target: self.expr(&s.target)?,
                value: self.expr(&s.value)?,
            },
            Stmt::AnnAssign(s) => K::AnnAssign {
                target: self.expr(&s.target)?,
                annotation: self.expr(&s.annotation)?,
                value: self.opt(s.value.as_deref())?,
            },
            Stmt::For(s) => {
                is_async = s.is_async;
                K::For {
                    target: self.expr(&s.target)?,
                    iter: self.expr(&s.iter)?,
                    body: self.stmts(&s.body)?,
                    orelse: self.stmts(&s.orelse)?,
                }
            }
            Stmt::While(s) => K::While {
                test: self.expr(&s.test)?,
                body: self.stmts(&s.body)?,
                orelse: self.stmts(&s.orelse)?,
            },
            Stmt::If(s) => {
                let test = self.expr(&s.test)?;
                let body = self.stmts(&s.body)?;
                let orelse = self.elif(&s.elif_else_clauses)?;
                K::If { test, body, orelse }
            }
            Stmt::With(s) => {
                is_async = s.is_async;
                let mut items = Vec::new();
                for item in &s.items {
                    let context_expr = self.expr(&item.context_expr)?;
                    let optional_vars = self.opt(item.optional_vars.as_deref())?;
                    items.push(self.push(
                        K::WithItem {
                            context_expr,
                            optional_vars,
                        },
                        item.range,
                        false,
                    ));
                }
                K::With {
                    items,
                    body: self.stmts(&s.body)?,
                }
            }
            Stmt::Match(s) => {
                let subject = self.expr(&s.subject)?;
                let mut cases = Vec::new();
                for case in &s.cases {
                    let pattern = self.pattern(&case.pattern)?;
                    let guard = self.opt(case.guard.as_deref())?;
                    let body = self.stmts(&case.body)?;
                    cases.push(self.push(
                        K::MatchCase {
                            pattern,
                            guard,
                            body,
                        },
                        case.range,
                        false,
                    ));
                }
                K::Match { subject, cases }
            }
            Stmt::Raise(s) => K::Raise {
                exc: self.opt(s.exc.as_deref())?,
                cause: self.opt(s.cause.as_deref())?,
            },
            Stmt::Try(s) => {
                let body = self.stmts(&s.body)?;
                let mut handlers = Vec::new();
                for handler in &s.handlers {
                    let ast::ExceptHandler::ExceptHandler(h) = handler;
                    let type_ = self.opt(h.type_.as_deref())?;
                    let body = self.stmts(&h.body)?;
                    handlers.push(self.push(
                        K::ExceptHandler {
                            type_,
                            name: h.name.as_ref().map(|n| n.to_string()),
                            body,
                        },
                        h.range,
                        false,
                    ));
                }
                K::Try {
                    body,
                    handlers,
                    orelse: self.stmts(&s.orelse)?,
                    finalbody: self.stmts(&s.finalbody)?,
                }
            }
            Stmt::Assert(s) => K::Assert {
                test: self.expr(&s.test)?,
                msg: self.opt(s.msg.as_deref())?,
            },
            Stmt::Import(s) => K::Import {
                names: self.aliases(&s.names),
            },
            Stmt::ImportFrom(s) => K::ImportFrom {
                module: s.module.as_ref().map(|m| m.to_string()),
                names: self.aliases(&s.names),
                level: s.level,
            },
            Stmt::Global(s) => K::Global {
                names: s.names.iter().map(|n| n.to_string()).collect(),
            },
            Stmt::Nonlocal(s) => K::Nonlocal {
                names: s.names.iter().map(|n| n.to_string()).collect(),
            },
            Stmt::Expr(s) => K::ExprStmt {
                value: self.expr(&s.value)?,
            },
            Stmt::Pass(_) => K::Pass,
            Stmt::Break(_) | Stmt::Continue(_) => K::Simple,
            Stmt::IpyEscapeCommand(_) => bail!("IPython escape command in a Python file"),
        };
        Ok(self.push(k, range, is_async))
    }

    fn elif(&mut self, clauses: &[ast::ElifElseClause]) -> Result<Vec<Id>> {
        let Some((first, rest)) = clauses.split_first() else {
            return Ok(Vec::new());
        };
        match &first.test {
            None => self.stmts(&first.body),
            Some(test) => {
                let test = self.expr(test)?;
                let body = self.stmts(&first.body)?;
                let orelse = self.elif(rest)?;
                Ok(vec![self.push(
                    K::If { test, body, orelse },
                    first.range,
                    false,
                )])
            }
        }
    }

    fn pattern(&mut self, pattern: &ast::Pattern) -> Result<Id> {
        use ast::Pattern as P;
        let range = pattern.range();
        let k = match pattern {
            P::MatchValue(p) => K::MatchValue {
                value: self.expr(&p.value)?,
            },
            P::MatchSingleton(_) => K::MatchSingleton,
            P::MatchSequence(p) => K::MatchSequence {
                patterns: self.patterns(&p.patterns)?,
            },
            P::MatchMapping(p) => K::MatchMapping {
                keys: self.exprs(&p.keys)?,
                patterns: self.patterns(&p.patterns)?,
                rest: p.rest.as_ref().map(|r| r.to_string()),
            },
            P::MatchClass(p) => {
                let cls = self.expr(&p.cls)?;
                let patterns = self.patterns(&p.arguments.patterns)?;
                let mut kwd_patterns = Vec::new();
                for keyword in &p.arguments.keywords {
                    kwd_patterns.push(self.pattern(&keyword.pattern)?);
                }
                K::MatchClass {
                    cls,
                    patterns,
                    kwd_patterns,
                }
            }
            P::MatchStar(p) => K::MatchStar {
                name: p.name.as_ref().map(|n| n.to_string()),
            },
            P::MatchAs(p) => {
                let inner = p
                    .pattern
                    .as_deref()
                    .map(|inner| self.pattern(inner))
                    .transpose()?;
                K::MatchAs {
                    pattern: inner,
                    name: p.name.as_ref().map(|n| n.to_string()),
                }
            }
            P::MatchOr(p) => K::MatchOr {
                patterns: self.patterns(&p.patterns)?,
            },
        };
        Ok(self.push(k, range, false))
    }

    fn patterns(&mut self, list: &[ast::Pattern]) -> Result<Vec<Id>> {
        list.iter().map(|p| self.pattern(p)).collect()
    }

    /// CPython keeps a `\uD800`..`\uDFFF` escape as a lone surrogate, which a Rust
    /// string cannot hold; a file that spells one is refused rather than changed.
    fn refuse_surrogates(&self, range: TextRange, raw: bool) -> Result<()> {
        if raw {
            return Ok(());
        }
        let text = &self.source[range];
        let bytes = text.as_bytes();
        let mut index = 0;
        while index < bytes.len() {
            if bytes[index] != b'\\' {
                index += 1;
                continue;
            }
            let width = match bytes.get(index + 1) {
                Some(b'u') => 4,
                Some(b'U') => 8,
                _ => {
                    index += 2;
                    continue;
                }
            };
            let escape = text.get(index..index + 2 + width).unwrap_or("");
            let code = escape
                .get(2..)
                .and_then(|hex| u32::from_str_radix(hex, 16).ok());
            if code.is_some_and(|code| (0xD800..=0xDFFF).contains(&code)) {
                bail!(
                    "the string escape {escape} is a lone surrogate, which CPython keeps and a Rust string cannot hold"
                );
            }
            index += 2;
        }
        Ok(())
    }

    fn refuse_element_surrogates(
        &self,
        elements: &[ast::InterpolatedStringElement],
        raw: bool,
    ) -> Result<()> {
        for element in elements {
            match element {
                ast::InterpolatedStringElement::Literal(literal) => {
                    self.refuse_surrogates(literal.range, raw)?
                }
                ast::InterpolatedStringElement::Interpolation(interpolation) => {
                    if let Some(spec) = &interpolation.format_spec {
                        self.refuse_element_surrogates(&spec.elements, raw)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn constant(&mut self, value: Const, range: TextRange) -> Id {
        self.push(K::Constant(value), range, false)
    }

    fn comprehensions(&mut self, generators: &[ast::Comprehension]) -> Result<Vec<Id>> {
        let mut out = Vec::new();
        for generator in generators {
            let target = self.expr(&generator.target)?;
            let iter = self.expr(&generator.iter)?;
            let ifs = self.exprs(&generator.ifs)?;
            out.push(self.push(
                K::Comprehension {
                    target,
                    iter,
                    ifs,
                    is_async: generator.is_async,
                },
                generator.range,
                false,
            ));
        }
        Ok(out)
    }

    /// The values of a JoinedStr or TemplateStr: adjacent literal text, including
    /// a debug expression's `x=` text, is one Constant; empty text is dropped.
    fn interpolated<'e>(
        &mut self,
        parts: impl IntoIterator<Item = Part<'e>>,
        template: bool,
        range: TextRange,
    ) -> Result<Vec<Id>> {
        let mut values = Vec::new();
        let mut text = String::new();
        let mut text_range = range;
        for part in parts {
            match part {
                Part::Text(literal, at) => {
                    if text.is_empty() {
                        text_range = at;
                    }
                    text.push_str(literal);
                }
                Part::Element(element) => match element {
                    ast::InterpolatedStringElement::Literal(literal) => {
                        if text.is_empty() {
                            text_range = literal.range;
                        }
                        text.push_str(&literal.value);
                    }
                    ast::InterpolatedStringElement::Interpolation(element) => {
                        if let Some(debug) = &element.debug_text {
                            if text.is_empty() {
                                text_range = element.range;
                            }
                            text.push_str(&debug.leading);
                            text.push_str(&self.source[element.expression.range()]);
                            text.push_str(&debug.trailing);
                        }
                        if !text.is_empty() {
                            values.push(
                                self.constant(Const::Str(std::mem::take(&mut text)), text_range),
                            );
                        }
                        let value = self.expr(&element.expression)?;
                        let format_spec = match &element.format_spec {
                            Some(spec) => {
                                let inner = self.interpolated(
                                    spec.elements.iter().map(Part::Element),
                                    false,
                                    spec.range,
                                )?;
                                Some(self.push(K::JoinedStr { values: inner }, spec.range, false))
                            }
                            None => None,
                        };
                        let k = if template {
                            K::Interpolation { value, format_spec }
                        } else {
                            K::FormattedValue { value, format_spec }
                        };
                        values.push(self.push(k, element.range, false));
                    }
                },
            }
        }
        if !text.is_empty() {
            values.push(self.constant(Const::Str(text), text_range));
        }
        Ok(values)
    }

    fn expr(&mut self, expr: &Expr) -> Result<Id> {
        let range = expr.range();
        let k = match expr {
            Expr::BoolOp(e) => K::BoolOp {
                values: self.exprs(&e.values)?,
            },
            Expr::Named(e) => K::NamedExpr {
                target: self.expr(&e.target)?,
                value: self.expr(&e.value)?,
            },
            Expr::BinOp(e) => {
                let op = match e.op {
                    ast::Operator::Div => Op::Div,
                    ast::Operator::Add => Op::Add,
                    _ => Op::Other,
                };
                K::BinOp {
                    left: self.expr(&e.left)?,
                    op,
                    right: self.expr(&e.right)?,
                }
            }
            Expr::UnaryOp(e) => K::UnaryOp {
                op: match e.op {
                    ast::UnaryOp::USub => '-',
                    ast::UnaryOp::UAdd => '+',
                    ast::UnaryOp::Invert => '~',
                    ast::UnaryOp::Not => 'n',
                },
                operand: self.expr(&e.operand)?,
            },
            Expr::Lambda(e) => {
                let args = self.arguments(e.parameters.as_deref(), range)?;
                K::Lambda {
                    args,
                    body: self.expr(&e.body)?,
                }
            }
            Expr::If(e) => K::IfExp {
                test: self.expr(&e.test)?,
                body: self.expr(&e.body)?,
                orelse: self.expr(&e.orelse)?,
            },
            Expr::Dict(e) => {
                let keys = e
                    .items
                    .iter()
                    .map(|item| self.opt(item.key.as_ref()))
                    .collect::<Result<_>>()?;
                let values = self.exprs(e.items.iter().map(|item| &item.value))?;
                K::Dict { keys, values }
            }
            Expr::Set(e) => K::Set {
                elts: self.exprs(&e.elts)?,
            },
            Expr::ListComp(e) => K::Comp {
                kind: CompKind::List,
                elt: self.expr(&e.elt)?,
                value: None,
                generators: self.comprehensions(&e.generators)?,
            },
            Expr::SetComp(e) => K::Comp {
                kind: CompKind::Set,
                elt: self.expr(&e.elt)?,
                value: None,
                generators: self.comprehensions(&e.generators)?,
            },
            Expr::Generator(e) => K::Comp {
                kind: CompKind::Generator,
                elt: self.expr(&e.elt)?,
                value: None,
                generators: self.comprehensions(&e.generators)?,
            },
            Expr::DictComp(e) => {
                let elt = self.expr(&e.key)?;
                let value = Some(self.expr(&e.value)?);
                K::Comp {
                    kind: CompKind::Dict,
                    elt,
                    value,
                    generators: self.comprehensions(&e.generators)?,
                }
            }
            Expr::Await(e) => K::Await {
                value: self.expr(&e.value)?,
            },
            Expr::Yield(e) => K::Yield {
                value: self.opt(e.value.as_deref())?,
            },
            Expr::YieldFrom(e) => K::YieldFrom {
                value: self.expr(&e.value)?,
            },
            Expr::Compare(e) => K::Compare {
                left: self.expr(&e.left)?,
                comparators: self.exprs(e.comparators.iter())?,
            },
            Expr::Call(e) => {
                let func = self.expr(&e.func)?;
                let (args, keywords) = self.call_arguments(&e.arguments)?;
                K::Call {
                    func,
                    args,
                    keywords,
                }
            }
            Expr::FString(e) => {
                let mut parts = Vec::new();
                for part in e.value.iter() {
                    match part {
                        ast::FStringPart::Literal(literal) => {
                            self.refuse_surrogates(literal.range, literal.flags.prefix().is_raw())?;
                            parts.push(Part::Text(&literal.value, literal.range))
                        }
                        ast::FStringPart::FString(f) => {
                            self.refuse_element_surrogates(&f.elements, f.flags.prefix().is_raw())?;
                            parts.extend(f.elements.iter().map(Part::Element))
                        }
                    }
                }
                K::JoinedStr {
                    values: self.interpolated(parts, false, range)?,
                }
            }
            Expr::TString(e) => {
                for t in e.value.iter() {
                    self.refuse_element_surrogates(&t.elements, t.flags.prefix().is_raw())?;
                }
                let parts: Vec<Part> = e
                    .value
                    .iter()
                    .flat_map(|t| t.elements.iter().map(Part::Element))
                    .collect();
                K::TemplateStr {
                    values: self.interpolated(parts, true, range)?,
                }
            }
            Expr::StringLiteral(e) => {
                for part in e.value.iter() {
                    self.refuse_surrogates(part.range, part.flags.prefix().is_raw())?;
                }
                K::Constant(Const::Str(e.value.to_str().to_string()))
            }
            Expr::BytesLiteral(e) => K::Constant(Const::Bytes(
                e.value
                    .iter()
                    .flat_map(|part| part.value.iter().copied())
                    .collect(),
            )),
            Expr::NumberLiteral(e) => K::Constant(match &e.value {
                ast::Number::Int(int) => Const::Int(int.as_i64(), decimal(&int.to_string())),
                ast::Number::Float(value) => Const::Float(*value),
                ast::Number::Complex { imag, .. } => Const::Complex(*imag),
            }),
            Expr::BooleanLiteral(e) => K::Constant(Const::Bool(e.value)),
            Expr::NoneLiteral(_) => K::Constant(Const::NoneValue),
            Expr::EllipsisLiteral(_) => K::Constant(Const::Ellipsis),
            Expr::Attribute(e) => K::Attribute {
                value: self.expr(&e.value)?,
                attr: e.attr.to_string(),
                ctx: ctx(e.ctx)?,
            },
            Expr::Subscript(e) => K::Subscript {
                value: self.expr(&e.value)?,
                slice: self.expr(&e.slice)?,
                ctx: ctx(e.ctx)?,
            },
            Expr::Starred(e) => K::Starred {
                value: self.expr(&e.value)?,
                ctx: ctx(e.ctx)?,
            },
            Expr::Name(e) => K::Name {
                id: e.id.to_string(),
                ctx: ctx(e.ctx)?,
            },
            Expr::List(e) => K::List {
                elts: self.exprs(&e.elts)?,
                ctx: ctx(e.ctx)?,
            },
            Expr::Tuple(e) => K::Tuple {
                elts: self.exprs(&e.elts)?,
                ctx: ctx(e.ctx)?,
            },
            Expr::Slice(e) => K::Slice {
                lower: self.opt(e.lower.as_deref())?,
                upper: self.opt(e.upper.as_deref())?,
                step: self.opt(e.step.as_deref())?,
            },
            Expr::IpyEscapeCommand(_) => bail!("IPython escape command in a Python file"),
        };
        Ok(self.push(k, range, false))
    }
}

/// An integer token (`0xFF`, `1_000`, decimal) as Python's `str(int)` writes it.
fn decimal(token: &str) -> String {
    let token = token.replace('_', "").to_ascii_lowercase();
    let (radix, digits) = match token.get(..2) {
        Some("0x") => (16, &token[2..]),
        Some("0o") => (8, &token[2..]),
        Some("0b") => (2, &token[2..]),
        _ => (10, token.as_str()),
    };
    // Little-endian base 10^9 limbs.
    let mut limbs: Vec<u64> = vec![0];
    for digit in digits.chars().filter_map(|c| c.to_digit(radix)) {
        let mut carry = u64::from(digit);
        for limb in &mut limbs {
            let value = *limb * u64::from(radix) + carry;
            *limb = value % 1_000_000_000;
            carry = value / 1_000_000_000;
        }
        if carry > 0 {
            limbs.push(carry);
        }
    }
    let mut out = limbs.last().copied().unwrap_or(0).to_string();
    for limb in limbs.iter().rev().skip(1) {
        out.push_str(&format!("{limb:09}"));
    }
    out
}

enum Part<'e> {
    Text(&'e str, TextRange),
    Element(&'e ast::InterpolatedStringElement),
}

fn ctx(ctx: ast::ExprContext) -> Result<Ctx> {
    Ok(match ctx {
        ast::ExprContext::Load => Ctx::Load,
        ast::ExprContext::Store => Ctx::Store,
        ast::ExprContext::Del => Ctx::Del,
        ast::ExprContext::Invalid => bail!("invalid expression context"),
    })
}

/// A canonical dump for differential tests against CPython's `ast`: one line
/// per `ast.walk` node, with its CPython class name and identifying fields.
pub fn dump(tree: &Tree) -> String {
    use crate::pyjson::{dumps, string};
    let opt = |v: &Option<String>| v.as_ref().map_or("null".to_string(), |s| string(s));
    let mut out = String::new();
    for id in tree.walk(tree.root) {
        let node = &tree.nodes[id as usize];
        let asynchronous = if node.is_async { "Async" } else { "" };
        let detail = match &node.k {
            K::Constant(Const::Str(value)) => format!("Constant str {}", string(value)),
            K::Constant(Const::Int(_, digits)) => format!("Constant int {digits}"),
            K::Constant(Const::Bool(value)) => format!("Constant bool {value}"),
            K::Constant(Const::Bytes(_)) => "Constant bytes".into(),
            K::Constant(Const::Float(_)) => "Constant float".into(),
            K::Constant(Const::Complex(_)) => "Constant complex".into(),
            K::Pass => "Simple".into(),
            K::Constant(Const::NoneValue) => "Constant None".into(),
            K::Constant(Const::Ellipsis) => "Constant Ellipsis".into(),
            K::Name { id, ctx } => format!("Name {id} {ctx:?}"),
            K::Attribute { attr, ctx, .. } => format!("Attribute {attr} {ctx:?}"),
            K::Subscript { ctx, .. } => format!("Subscript {ctx:?}"),
            K::Starred { ctx, .. } => format!("Starred {ctx:?}"),
            K::List { ctx, .. } => format!("List {ctx:?}"),
            K::Tuple { ctx, .. } => format!("Tuple {ctx:?}"),
            K::FunctionDef { name, .. } => format!("{asynchronous}FunctionDef {name}"),
            K::ClassDef { name, .. } => format!("ClassDef {name}"),
            K::For { .. } => format!("{asynchronous}For"),
            K::With { .. } => format!("{asynchronous}With"),
            K::ImportFrom { module, level, .. } => format!("ImportFrom {} {level}", opt(module)),
            K::Alias { name, asname } => format!("alias {name} {}", opt(asname)),
            K::Arg { arg, .. } => format!("arg {arg}"),
            K::Keyword { arg, .. } => format!("keyword {}", opt(arg)),
            K::BinOp { op, .. } => format!("BinOp {op:?}"),
            K::Global { names } => {
                format!("Global {}", dumps(&serde_json::json!(names), false, false))
            }
            K::Nonlocal { names } => format!(
                "Nonlocal {}",
                dumps(&serde_json::json!(names), false, false)
            ),
            K::ExceptHandler { name, .. } => format!("ExceptHandler {}", opt(name)),
            K::MatchAs { name, .. } => format!("MatchAs {}", opt(name)),
            K::MatchStar { name } => format!("MatchStar {}", opt(name)),
            K::MatchMapping { rest, .. } => format!("MatchMapping {}", opt(rest)),
            K::Comp { kind, .. } => match kind {
                CompKind::List => "ListComp",
                CompKind::Set => "SetComp",
                CompKind::Dict => "DictComp",
                CompKind::Generator => "GeneratorExp",
            }
            .into(),
            K::ExprStmt { .. } => "Expr".into(),
            K::Comprehension { .. } => "comprehension".into(),
            K::Arguments { .. } => "arguments".into(),
            K::WithItem { .. } => "withitem".into(),
            K::MatchCase { .. } => "match_case".into(),
            other => format!("{other:?}")
                .split([' ', '{', '('])
                .next()
                .unwrap_or("")
                .to_string(),
        };
        let line = if matches!(
            node.k,
            K::Name { .. } | K::Assign { .. } | K::AnnAssign { .. }
        ) {
            node.line
        } else {
            0
        };
        out.push_str(&format!("{line} {detail}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(source: &str) -> Vec<String> {
        dump(&parse(source).unwrap())
            .lines()
            .map(|l| l.split_once(' ').unwrap().1.to_string())
            .collect()
    }

    #[test]
    fn integers_print_in_decimal() {
        assert_eq!(decimal("0xFF"), "255");
        assert_eq!(
            decimal("1_000_000_000_000_000_000_000"),
            "1000000000000000000000"
        );
        assert_eq!(decimal("0x1_0000_0000_0000_0000"), "18446744073709551616");
    }

    #[test]
    fn adjacent_template_strings_join_their_literals() {
        let kinds = kinds("t\"a\" t\"b{x}\" t\"c\"\n");
        assert_eq!(
            kinds[2..],
            [
                "TemplateStr",
                "Constant str \"ab\"",
                "Interpolation",
                "Constant str \"c\"",
                "Name x Load"
            ]
        );
    }

    #[test]
    fn f_string_parts_follow_cpython() {
        let kinds = kinds("f\"{a=}\" \"b/\" f\"{c:{d}}\" rf\"\\\\x{e:}\"\n");
        assert_eq!(
            kinds[2..],
            [
                "JoinedStr",
                "Constant str \"a=\"",
                "FormattedValue",
                "Constant str \"b/\"",
                "FormattedValue",
                "Constant str \"\\\\\\\\x\"",
                "FormattedValue",
                "Name a Load",
                "Name c Load",
                "JoinedStr",
                "Name e Load",
                "JoinedStr",
                "FormattedValue",
                "Name d Load"
            ]
        );
    }

    #[test]
    fn elif_nests_and_constants_keep_their_type() {
        let kinds = kinds("if a:\n    pass\nelif b:\n    x = b'y' + 1.5 + 2j + None + ...\n");
        assert!(kinds.contains(&"If".to_string()));
        assert_eq!(kinds.iter().filter(|k| *k == "If").count(), 2);
        for constant in [
            "Constant bytes",
            "Constant float",
            "Constant complex",
            "Constant None",
            "Constant Ellipsis",
        ] {
            assert!(kinds.contains(&constant.to_string()), "{constant}");
        }
    }

    #[test]
    fn lone_surrogate_escapes_are_refused() {
        for source in [
            "x = '\\ud800'\n",
            "x = 'a' 'b\\U0000DFFF'\n",
            "x = f'{y}\\udc80'\n",
            "x = f'{y:\\udc80}'\n",
            "x = t'\\ud83d\\ude00'\n",
        ] {
            let error = parse(source)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default();
            assert!(error.contains("lone surrogate"), "{source}: {error}");
        }
        for source in [
            "x = r'\\ud800'\n",
            "x = '\\\\ud800'\n",
            "x = b'\\ud800'\n",
            "x = '\\U0001F600 \\uE000'\n",
            "x = fr'{y}\\udc80'\n",
        ] {
            assert!(parse(source).is_ok(), "{source}");
        }
    }

    #[test]
    fn syntax_errors_and_nul_bytes_fail() {
        assert!(parse("def (:\n").is_err());
        assert!(parse("x = 1\0").is_err());
        assert!(parse("\u{feff}x = 1").is_err());
        assert!(parse("t\"a\" \"b\"\n").is_err());
    }
}
