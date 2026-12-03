//! `tools/bazel/shard_count.py`: bound a test file's pytest fixture components
//! without importing it or expanding its matrix.

use crate::evidence::read_text;
use crate::ppath::PPath;
use crate::pyast::{self, Const, Id, K, Tree};
use anyhow::Result;
use rustc_hash::{FxHashMap, FxHashSet};

/// `DynamicCollection`: the source does not determine the number of items.
struct Dynamic;

type Found<T> = std::result::Result<T, Dynamic>;
/// A call's keyword arguments, `None` for `**kwargs`.
type Keywords = Vec<(Option<String>, Id)>;
/// A test's component keys, its directly parametrized names and its matrices.
type Constraints = (
    FxHashSet<(String, String)>,
    FxHashSet<String>,
    Vec<Option<Id>>,
);

const HOOKS: [&str; 7] = [
    "pytest_generate_tests",
    "pytest_pycollect_makeitem",
    "pytest_collect_file",
    "pytest_collection_modifyitems",
    "pytest_plugins",
    "__getattr__",
    "__dir__",
];

/// `str(constant)`, the text `xdist_group` keys and names compare by.
fn python_str(constant: &Const) -> String {
    match constant {
        Const::Str(text) => text.clone(),
        Const::Int(_, digits) => digits.clone(),
        Const::Bool(value) => if *value { "True" } else { "False" }.into(),
        Const::NoneValue => "None".into(),
        Const::Ellipsis => "Ellipsis".into(),
        Const::Float(value) => float_repr(*value),
        Const::Complex(imag) => format!("{}j", float_repr(*imag).trim_end_matches(".0")),
        Const::Bytes(bytes) => {
            let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') {
                '"'
            } else {
                '\''
            };
            let mut out = format!("b{quote}");
            for &byte in bytes {
                match byte {
                    b'\\' => out.push_str("\\\\"),
                    b'\t' => out.push_str("\\t"),
                    b'\n' => out.push_str("\\n"),
                    b'\r' => out.push_str("\\r"),
                    byte if byte as char == quote => {
                        out.push('\\');
                        out.push(quote);
                    }
                    0x20..=0x7e => out.push(byte as char),
                    byte => out.push_str(&format!("\\x{byte:02x}")),
                }
            }
            out.push(quote);
            out
        }
    }
}

fn float_repr(value: f64) -> String {
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.into();
    }
    crate::pyjson::float(value)
}

fn truthy(constant: &Const) -> bool {
    match constant {
        Const::Str(text) => !text.is_empty(),
        Const::Int(_, digits) => digits != "0",
        Const::Bool(value) => *value,
        Const::NoneValue => false,
        Const::Ellipsis => true,
        Const::Float(value) => *value != 0.0,
        Const::Complex(imag) => *imag != 0.0,
        Const::Bytes(bytes) => !bytes.is_empty(),
    }
}

/// A literal as a set member: a string is itself, any other constant cannot
/// equal an identifier, so it gets a tagged spelling that no identifier has.
fn key(constant: &Const) -> String {
    match constant {
        Const::Str(text) => text.clone(),
        Const::Bool(value) => format!("\0int {}", *value as u8),
        Const::Int(_, digits) => format!("\0int {digits}"),
        other => format!("\0{other:?}"),
    }
}

struct Scan<'t> {
    tree: &'t Tree,
    imports: FxHashMap<String, String>,
}

impl Scan<'_> {
    fn name(&self, node: Id) -> String {
        match self.tree.k(node) {
            K::Attribute { value, attr, .. } => format!("{}.{attr}", self.name(*value)),
            K::Call { func, .. } => self.name(*func),
            K::Name { id, .. } => self.imports.get(id).cloned().unwrap_or_default(),
            _ => String::new(),
        }
    }

    fn literal(&self, node: Id) -> Found<&Const> {
        match self.tree.k(node) {
            K::Constant(constant) => Ok(constant),
            _ => Err(Dynamic),
        }
    }

    fn options(&self, node: Id) -> (Vec<Id>, Keywords) {
        let K::Call { args, keywords, .. } = self.tree.k(node) else {
            return (Vec::new(), Vec::new());
        };
        let options = keywords
            .iter()
            .filter_map(|&k| match self.tree.k(k) {
                K::Keyword { arg, value } => Some((arg.clone(), *value)),
                _ => None,
            })
            .collect();
        (args.clone(), options)
    }
}

fn body(tree: &Tree) -> &[Id] {
    match tree.k(tree.root) {
        K::Module { body } => body,
        _ => &[],
    }
}

/// `_imports`: the module's top-level import bindings.
fn imports(tree: &Tree) -> FxHashMap<String, String> {
    let mut out = FxHashMap::default();
    for &statement in body(tree) {
        let (names, module) = match tree.k(statement) {
            K::Import { names } => (names, None),
            K::ImportFrom { names, module, .. } => (names, module.as_ref()),
            _ => continue,
        };
        for &alias in names {
            if let K::Alias { name, asname } = tree.k(alias) {
                let prefix = module
                    .filter(|m| !m.is_empty())
                    .map(|m| format!("{m}."))
                    .unwrap_or_default();
                out.insert(
                    asname.clone().unwrap_or_else(|| name.clone()),
                    format!("{prefix}{name}"),
                );
            }
        }
    }
    out
}

fn collection_hook(tree: &Tree) -> bool {
    let hook = |name: &str| HOOKS.contains(&name);
    tree.walk(tree.root)
        .into_iter()
        .any(|node| match tree.k(node) {
            K::FunctionDef { name, .. }
            | K::ClassDef { name, .. }
            | K::Alias { name, .. }
            | K::TypeVar { name, .. }
            | K::ParamSpec { name, .. }
            | K::TypeVarTuple { name, .. } => hook(name),
            K::ExceptHandler {
                name: Some(name), ..
            }
            | K::MatchAs {
                name: Some(name), ..
            }
            | K::MatchStar { name: Some(name) } => hook(name),
            K::Name { id, .. } => hook(id),
            _ => false,
        })
        || imports(tree).keys().any(|name| hook(name) || name == "*")
}

fn bound_names(tree: &Tree, target: Id, out: &mut Vec<String>) -> Found<()> {
    match tree.k(target) {
        K::Name { id, .. } => out.push(id.clone()),
        K::Tuple { elts, .. } | K::List { elts, .. } => {
            for &child in elts {
                bound_names(tree, child, out)?;
            }
        }
        _ => return Err(Dynamic),
    }
    Ok(())
}

/// `_arguments`: parameters without a default (positional, then keyword-only).
fn arguments(tree: &Tree, function: Id) -> FxHashSet<String> {
    let K::FunctionDef { args, .. } = tree.k(function) else {
        return FxHashSet::default();
    };
    let K::Arguments {
        args,
        kwonly,
        kw_defaults,
        defaults,
        ..
    } = tree.k(*args)
    else {
        return FxHashSet::default();
    };
    let len = args.len() as i64;
    let mut end = len - defaults.len() as i64;
    if end < 0 {
        end = (len + end).max(0);
    }
    let arg = |&a: &Id| {
        if let K::Arg { arg, .. } = tree.k(a) {
            arg.clone()
        } else {
            String::new()
        }
    };
    let mut out: FxHashSet<String> = args[..end as usize].iter().map(arg).collect();
    out.extend(
        kwonly
            .iter()
            .zip(kw_defaults)
            .filter(|(_, d)| d.is_none())
            .map(|(a, _)| arg(a)),
    );
    out
}

struct Fixture {
    scope: Option<String>,
    dependencies: FxHashSet<String>,
    params: Option<Id>,
}

struct Declarations {
    fixtures: FxHashMap<String, Fixture>,
    autouse: FxHashSet<String>,
    aliases: FxHashMap<String, Id>,
    tests: Vec<(FxHashSet<String>, Vec<Id>)>,
    module_names: FxHashSet<String>,
}

impl Scan<'_> {
    fn declarations(&self) -> Found<Declarations> {
        let tree = self.tree;
        let mut dynamic_calls: FxHashSet<String> = body(tree)
            .iter()
            .filter_map(|&n| {
                if let K::FunctionDef { name, .. } = tree.k(n) {
                    Some(name.clone())
                } else {
                    None
                }
            })
            .collect();
        dynamic_calls.extend(["globals", "locals", "setattr", "exec", "vars"].map(String::from));
        let mut declared = Declarations {
            fixtures: FxHashMap::default(),
            autouse: FxHashSet::default(),
            aliases: FxHashMap::default(),
            tests: Vec::new(),
            module_names: FxHashSet::default(),
        };
        declared.module_names =
            self.visit(body(tree), &[], false, &dynamic_calls, &mut declared)?;
        Ok(declared)
    }

    fn visit(
        &self,
        statements: &[Id],
        inherited: &[Id],
        method: bool,
        dynamic_calls: &FxHashSet<String>,
        declared: &mut Declarations,
    ) -> Found<FxHashSet<String>> {
        let tree = self.tree;
        let mut marks: Vec<Id> = inherited.to_vec();
        let mut bound: FxHashSet<String> = self.imports.keys().cloned().collect();
        for &n in statements {
            if let K::FunctionDef { name, .. } | K::ClassDef { name, .. } = tree.k(n)
                && !bound.insert(name.clone())
            {
                return Err(Dynamic);
            }
            if let K::Assign { targets, value } = tree.k(n) {
                let dynamic = tree.walk(*value).into_iter().any(|c| matches!(tree.k(c), K::Call { func, .. } if tree.name_id(*func).is_some_and(|f| dynamic_calls.contains(f))));
                if dynamic {
                    return Err(Dynamic);
                }
                for &target in targets {
                    let mut names = Vec::new();
                    bound_names(tree, target, &mut names)?;
                    let names: FxHashSet<String> = names.into_iter().collect();
                    let only_marks = names.len() == 1 && names.contains("pytestmark");
                    if names.iter().any(|n| bound.contains(n))
                        || names
                            .iter()
                            .any(|n| n.starts_with("test") || n.starts_with("Test"))
                        || method && !only_marks
                    {
                        return Err(Dynamic);
                    }
                    bound.extend(names);
                    let Some(id) = tree.name_id(target) else {
                        continue;
                    };
                    if id == "pytestmark" {
                        match tree.k(*value) {
                            K::List { elts, .. } | K::Tuple { elts, .. } => marks.extend(elts),
                            _ => marks.push(*value),
                        }
                    } else if matches!(tree.k(*value), K::Tuple { .. })
                        || self.name(*value).starts_with("pytest.mark.")
                    {
                        declared.aliases.insert(id.to_string(), *value);
                    }
                }
            }
        }
        for &n in statements {
            match tree.k(n) {
                K::FunctionDef {
                    name,
                    decorators,
                    args,
                    ..
                } => {
                    let mut fixture = false;
                    for &d in decorators {
                        if self.name(d) != "pytest.fixture" {
                            continue;
                        }
                        let (_, options) = self.options(d);
                        if method
                            || options.iter().any(|(k, _)| k.is_none())
                            || decorators.len() != 1
                        {
                            return Err(Dynamic);
                        }
                        let option = |key: &str| {
                            options
                                .iter()
                                .rev()
                                .find(|(k, _)| k.as_deref() == Some(key))
                                .map(|(_, v)| *v)
                        };
                        let fixture_name = match option("name") {
                            Some(value) => key(self.literal(value)?),
                            None => name.clone(),
                        };
                        if declared.fixtures.contains_key(&fixture_name) {
                            return Err(Dynamic);
                        }
                        let scope = match option("scope") {
                            Some(value) => Some(key(self.literal(value)?)),
                            None => Some("function".to_string()),
                        };
                        declared.fixtures.insert(
                            fixture_name.clone(),
                            Fixture {
                                scope,
                                dependencies: arguments(tree, n),
                                params: option("params"),
                            },
                        );
                        if let Some(value) = option("autouse")
                            && truthy(self.literal(value)?)
                        {
                            declared.autouse.insert(fixture_name);
                        }
                        fixture = true;
                        break;
                    }
                    if !fixture && name.starts_with("test") {
                        let mut requests = arguments(tree, n);
                        if method
                            && let K::Arguments { args, .. } = tree.k(*args)
                            && let Some(K::Arg { arg, .. }) = args.first().map(|&a| tree.k(a))
                        {
                            requests.remove(arg);
                        }
                        let mut all = marks.clone();
                        all.extend(decorators);
                        declared.tests.push((requests, all));
                    }
                }
                K::ClassDef {
                    name,
                    bases,
                    keywords,
                    decorators,
                    body,
                    ..
                } => {
                    let decorators: Vec<Id> = decorators
                        .iter()
                        .map(|&d| {
                            tree.name_id(d)
                                .and_then(|id| declared.aliases.get(id).copied())
                                .unwrap_or(d)
                        })
                        .collect();
                    if !bases.is_empty()
                        || !keywords.is_empty()
                        || decorators
                            .iter()
                            .any(|&d| !self.name(d).starts_with("pytest.mark."))
                    {
                        return Err(Dynamic);
                    }
                    if name.starts_with("Test") {
                        let mut inherited = marks.clone();
                        inherited.extend(&decorators);
                        self.visit(body, &inherited, true, dynamic_calls, declared)?;
                    }
                }
                K::Assign { .. } | K::Import { .. } | K::ImportFrom { .. } | K::Pass => {}
                K::ExprStmt { value } if matches!(tree.k(*value), K::Constant(_)) => {}
                _ => return Err(Dynamic),
            }
        }
        Ok(bound)
    }

    /// `_constraints`: (keys, directly parametrized names, matrices) of a test's marks.
    fn constraints(
        &self,
        marks: &[Id],
        aliases: &FxHashMap<String, Id>,
        requests: &mut FxHashSet<String>,
    ) -> Found<Constraints> {
        let tree = self.tree;
        let (mut keys, mut direct, mut matrices) =
            (FxHashSet::default(), FxHashSet::default(), Vec::new());
        for &mark in marks {
            let d = tree
                .name_id(mark)
                .and_then(|id| aliases.get(id).copied())
                .unwrap_or(mark);
            let name = self.name(d);
            if !name.starts_with("pytest.mark.") {
                return Err(Dynamic);
            }
            let (args, options) = self.options(d);
            if options.iter().any(|(k, _)| k.is_none()) {
                return Err(Dynamic);
            }
            let option = |key: &str| {
                options
                    .iter()
                    .rev()
                    .find(|(k, _)| k.as_deref() == Some(key))
                    .map(|(_, v)| *v)
            };
            match name.as_str() {
                "pytest.mark.parametrize" => {
                    if option("indirect").is_some() || option("scope").is_some() {
                        return Err(Dynamic);
                    }
                    let names = args.first().copied().or_else(|| option("argnames"));
                    match names.map(|n| tree.k(n)) {
                        Some(K::Constant(Const::Str(text))) => {
                            direct.extend(text.split(',').map(|n| {
                                n.trim_matches(|c: char| {
                                    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
                                })
                                .to_string()
                            }))
                        }
                        Some(K::List { elts, .. } | K::Tuple { elts, .. }) => {
                            for &element in elts {
                                direct.insert(key(self.literal(element)?));
                            }
                        }
                        _ => return Err(Dynamic),
                    }
                    matrices.push(args.get(1).copied().or_else(|| option("argvalues")));
                }
                "pytest.mark.xdist_group" => {
                    let group = match args.first().copied().or_else(|| option("name")) {
                        Some(value) => python_str(self.literal(value)?),
                        None => "default".to_string(),
                    };
                    keys.insert(("group".to_string(), group));
                }
                "pytest.mark.usefixtures" => {
                    for &argument in &args {
                        requests.insert(key(self.literal(argument)?));
                    }
                }
                _ => {}
            }
        }
        Ok((keys, direct, matrices))
    }

    fn matrix_size(
        &self,
        values: Option<Id>,
        aliases: &FxHashMap<String, Id>,
        module_names: &FxHashSet<String>,
    ) -> Found<u128> {
        let tree = self.tree;
        let values = match values {
            Some(v) => match tree.name_id(v) {
                Some(id) => aliases.get(id).copied(),
                None => Some(v),
            },
            None => None,
        };
        let Some(values) = values else {
            return Err(Dynamic);
        };
        match tree.k(values) {
            K::List { elts, .. } | K::Tuple { elts, .. }
                if !elts.iter().any(|&e| matches!(tree.k(e), K::Starred { .. })) =>
            {
                Ok((elts.len() as u128).max(1))
            }
            K::Call {
                func,
                args,
                keywords,
            } if tree.name_id(*func) == Some("range")
                && !module_names.contains("range")
                && keywords.is_empty() =>
            {
                let numbers: Option<Vec<i128>> =
                    args.iter().map(|&a| literal_int(tree, a)).collect();
                numbers
                    .and_then(|n| range_len(&n))
                    .map(|len| len.max(1))
                    .ok_or(Dynamic)
            }
            _ => Err(Dynamic),
        }
    }
}

/// `ast.literal_eval` of an int (a bool is one), with at most one sign; else None.
fn literal_int(tree: &Tree, node: Id) -> Option<i128> {
    let constant = |n: Id| match tree.k(n) {
        K::Constant(Const::Int(_, digits)) => digits.parse::<i128>().ok(),
        K::Constant(Const::Bool(value)) => Some(*value as i128),
        _ => None,
    };
    match tree.k(node) {
        K::UnaryOp { op: '-', operand } => constant(*operand).map(|value| -value),
        K::UnaryOp { op: '+', operand } => constant(*operand),
        _ => constant(node),
    }
}

/// `len(range(*args))`, or None where Python raises (wrong arity, step 0, overflow).
fn range_len(args: &[i128]) -> Option<u128> {
    let (start, stop, step) = match *args {
        [stop] => (0, stop, 1),
        [start, stop] => (start, stop, 1),
        [start, stop, step] => (start, stop, step),
        _ => return None,
    };
    if step == 0 {
        return None;
    }
    let span = if step > 0 { stop - start } else { start - stop };
    let step = step.abs();
    let len = if span <= 0 {
        0
    } else {
        ((span + step - 1) / step) as u128
    };
    (len <= i64::MAX as u128).then_some(len)
}

fn count(tree: &Tree, external: &FxHashSet<String>) -> Found<u128> {
    let scan = Scan {
        tree,
        imports: imports(tree),
    };
    if collection_hook(tree)
        || scan
            .imports
            .keys()
            .any(|name| name.starts_with("Test") || name.starts_with("test"))
    {
        return Err(Dynamic);
    }
    let declared = scan.declarations()?;
    if declared.tests.is_empty() {
        return Err(Dynamic);
    }
    let mut parent: FxHashMap<(String, String), (String, String)> = FxHashMap::default();
    fn find(
        parent: &mut FxHashMap<(String, String), (String, String)>,
        key: &(String, String),
    ) -> (String, String) {
        let next = parent.get(key).cloned().unwrap_or_else(|| key.clone());
        if &next == key {
            return next;
        }
        let root = find(parent, &next);
        parent.insert(key.clone(), root.clone());
        root
    }
    let mut singles: u128 = 0;
    for (requests, marks) in &declared.tests {
        let mut requests = requests.clone();
        let (mut keys, direct, mut matrices) =
            scan.constraints(marks, &declared.aliases, &mut requests)?;
        let mut pending: Vec<String> = requests.union(&declared.autouse).cloned().collect();
        let mut seen = direct;
        while let Some(name) = pending.pop() {
            if !seen.insert(name.clone()) {
                continue;
            }
            if let Some(fixture) = declared.fixtures.get(&name) {
                if fixture.scope.as_deref() == Some("module") {
                    keys.insert(("fixture".to_string(), name.clone()));
                }
                if fixture.params.is_some() {
                    matrices.push(fixture.params);
                }
                pending.extend(fixture.dependencies.iter().cloned());
            } else if declared.module_names.contains(&name) || external.contains(&name) {
                matrices.push(None);
            }
        }
        for key in &keys {
            parent.entry(key.clone()).or_insert_with(|| key.clone());
        }
        if let Some(first) = keys.iter().min().cloned() {
            let first_root = find(&mut parent, &first);
            for key in &keys {
                let root = find(&mut parent, key);
                if root != first_root {
                    parent.insert(root, first_root.clone());
                }
            }
        } else {
            let mut product: u128 = 1;
            for values in matrices {
                product = product.saturating_mul(scan.matrix_size(
                    values,
                    &declared.aliases,
                    &declared.module_names,
                )?);
            }
            singles = singles.saturating_add(product);
        }
    }
    let nodes: Vec<(String, String)> = parent.keys().cloned().collect();
    let components: FxHashSet<(String, String)> =
        nodes.iter().map(|k| find(&mut parent, k)).collect();
    Ok((singles + components.len() as u128).max(1))
}

/// `component_limit(path, root)`: None when collection can add items the file does not declare.
pub fn component_limit(path: &PPath, root: &PPath) -> Result<Option<u128>> {
    let mut external = FxHashSet::default();
    let mut directory = path.parent();
    loop {
        let config = directory.join("conftest.py");
        if config.os().is_file() {
            let tree = pyast::parse(&read_text(&config.os(), false)?)?;
            external.extend(imports(&tree).into_keys());
            let params = tree
                .walk(tree.root)
                .into_iter()
                .any(|n| matches!(tree.k(n), K::Keyword { arg: Some(arg), .. } if arg == "params"));
            if collection_hook(&tree) || params {
                return Ok(None);
            }
        }
        if directory == *root || directory.parts.is_empty() || directory.parent() == directory {
            break;
        }
        let next = directory.parent();
        if next != *root && next.relative_to(root).is_none() {
            break;
        }
        directory = next;
    }
    let tree = pyast::parse(&read_text(&path.os(), false)?)?;
    Ok(count(&tree, &external).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limit(source: &str) -> Option<u128> {
        count(&pyast::parse(source).unwrap(), &FxHashSet::default()).ok()
    }

    #[test]
    fn independent_tests_and_matrices_count_one_each() {
        assert_eq!(
            limit("def test_a():\n    pass\ndef test_b():\n    pass\n"),
            Some(2)
        );
        let source = "import pytest\n@pytest.mark.parametrize('x', [1, 2, 3])\ndef test_a(x):\n    pass\n@pytest.mark.parametrize('y', range(-1, 9, 2))\ndef test_b(y):\n    pass\n";
        assert_eq!(limit(source), Some(3 + 5));
        assert_eq!(
            limit("import pytest\n@pytest.mark.parametrize('x', [])\ndef test_a(x):\n    pass\n"),
            Some(1)
        );
    }

    #[test]
    fn module_fixtures_and_groups_join_components() {
        let source = "import pytest\n@pytest.fixture(scope='module')\ndef shared():\n    pass\ndef test_a(shared):\n    pass\ndef test_b(shared):\n    pass\n@pytest.mark.xdist_group('g')\ndef test_c():\n    pass\n@pytest.mark.xdist_group(name='g')\ndef test_d():\n    pass\ndef test_e():\n    pass\n";
        assert_eq!(limit(source), Some(3));
    }

    #[test]
    fn what_the_source_does_not_determine_is_dynamic() {
        for source in [
            "def pytest_generate_tests(metafunc):\n    pass\ndef test_a():\n    pass\n",
            "import pytest\n@pytest.mark.parametrize('x', VALUES)\ndef test_a(x):\n    pass\n",
            "import pytest\n@pytest.mark.parametrize('x', range(1, 9, 0))\ndef test_a(x):\n    pass\n",
            "import pytest\nfor i in range(3):\n    pass\ndef test_a():\n    pass\n",
            "x = 1\n",
            "import pytest\n@pytest.fixture\ndef f():\n    pass\n@pytest.fixture(name='f')\ndef g():\n    pass\ndef test_a(f):\n    pass\n",
        ] {
            assert_eq!(limit(source), None, "{source}");
        }
    }

    #[test]
    fn constants_print_as_python_str() {
        assert_eq!(python_str(&Const::Float(1e16)), "1e+16");
        assert_eq!(python_str(&Const::Complex(2.0)), "2j");
        assert_eq!(
            python_str(&Const::Bytes(b"a'\x00".to_vec())),
            "b\"a'\\x00\""
        );
        assert!(
            range_len(&[0, 10, 3]) == Some(4)
                && range_len(&[5, 0, -2]) == Some(3)
                && range_len(&[1, 2, 3, 4]).is_none()
        );
    }
}
