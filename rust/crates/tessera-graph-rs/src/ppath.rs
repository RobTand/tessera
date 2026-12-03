//! CPython 3.14 path semantics the evidence depends on: `PurePosixPath`,
//! `posixpath.normpath` and `realpath`, and `fnmatch`/`glob` translation.

use std::fmt;
use std::path::PathBuf;

/// A `PurePosixPath`: a root of "", "/" or "//", and parts without "" or ".".
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PPath {
    pub root: &'static str,
    pub parts: Vec<String>,
}

fn split_root(text: &str) -> (&'static str, &str) {
    if let Some(rest) = text.strip_prefix("//") {
        if rest.starts_with('/') {
            ("/", text.trim_start_matches('/'))
        } else {
            ("//", rest)
        }
    } else if let Some(rest) = text.strip_prefix('/') {
        ("/", rest)
    } else {
        ("", text)
    }
}

impl PPath {
    pub fn new(text: &str) -> Self {
        let (root, rest) = split_root(text);
        Self {
            root,
            parts: rest
                .split('/')
                .filter(|p| !p.is_empty() && *p != ".")
                .map(str::to_string)
                .collect(),
        }
    }

    pub fn is_absolute(&self) -> bool {
        !self.root.is_empty()
    }

    pub fn join(&self, text: &str) -> Self {
        let other = Self::new(text);
        if other.is_absolute() {
            return other;
        }
        let mut parts = self.parts.clone();
        parts.extend(other.parts);
        Self {
            root: self.root,
            parts,
        }
    }

    pub fn join_path(&self, other: &PPath) -> Self {
        if other.is_absolute() {
            return other.clone();
        }
        let mut parts = self.parts.clone();
        parts.extend(other.parts.iter().cloned());
        Self {
            root: self.root,
            parts,
        }
    }

    pub fn parent(&self) -> Self {
        let mut parts = self.parts.clone();
        parts.pop();
        Self {
            root: self.root,
            parts,
        }
    }

    /// `path.parents[index]`, or None for an IndexError.
    pub fn parents(&self, index: i64) -> Option<Self> {
        let len = self.parts.len() as i64;
        if index >= len || index < -len {
            return None;
        }
        let index = if index < 0 { index + len } else { index };
        Some(Self {
            root: self.root,
            parts: self.parts[..(len - index - 1) as usize].to_vec(),
        })
    }

    pub fn name(&self) -> &str {
        self.parts.last().map_or("", String::as_str)
    }

    /// `pathlib`'s `parts` tuple: the root, if any, then each part.
    pub fn all_parts(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        if !self.root.is_empty() {
            out.push(self.root);
        }
        out.extend(self.parts.iter().map(String::as_str));
        out
    }

    /// `relative_to(other)` without `walk_up`; None for a ValueError.
    pub fn relative_to(&self, other: &PPath) -> Option<Self> {
        (self.root == other.root && self.parts.starts_with(&other.parts)).then(|| Self {
            root: "",
            parts: self.parts[other.parts.len()..].to_vec(),
        })
    }

    pub fn os(&self) -> PathBuf {
        PathBuf::from(self.to_string())
    }
}

impl fmt::Display for PPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.root.is_empty() && self.parts.is_empty() {
            return f.write_str(".");
        }
        f.write_str(self.root)?;
        f.write_str(&self.parts.join("/"))
    }
}

/// `posixpath.normpath`.
pub fn normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".into();
    }
    let initial = if path.starts_with("//") && !path.starts_with("///") {
        "//"
    } else if path.starts_with('/') {
        "/"
    } else {
        ""
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part != ".." || (initial.is_empty() && parts.is_empty()) || parts.last() == Some(&"..") {
            parts.push(part);
        } else if !parts.is_empty() {
            parts.pop();
        }
    }
    let joined = initial.to_string() + &parts.join("/");
    if joined.is_empty() {
        ".".into()
    } else {
        joined
    }
}

/// `posixpath.join(base, tail)` for two strings.
pub fn join(base: &str, tail: &str) -> String {
    if tail.starts_with('/') || base.is_empty() {
        tail.to_string()
    } else if base.ends_with('/') {
        format!("{base}{tail}")
    } else {
        format!("{base}/{tail}")
    }
}

pub fn dirname(path: &str) -> &str {
    match path.rfind('/') {
        None => "",
        Some(index) => {
            let head = &path[..=index];
            let trimmed = head.trim_end_matches('/');
            if trimmed.is_empty() { head } else { trimmed }
        }
    }
}

/// `os.path.realpath(path, strict=False)` for an absolute path.
pub fn realpath(path: &str) -> String {
    let mut rest: Vec<Option<String>> =
        path.split('/').rev().map(|p| Some(p.to_string())).collect();
    let mut part_count = rest.len();
    let mut current = String::from("/");
    let mut seen: std::collections::HashMap<String, Option<String>> =
        std::collections::HashMap::new();
    while part_count > 0 {
        let Some(name) = rest.pop() else { break };
        let Some(name) = name else {
            if let Some(Some(link)) = rest.pop() {
                seen.insert(link, Some(current.clone()));
            }
            continue;
        };
        part_count -= 1;
        if name.is_empty() || name == "." {
            continue;
        }
        if name == ".." {
            let cut = current.rfind('/').unwrap_or(0);
            current = if cut == 0 {
                "/".into()
            } else {
                current[..cut].to_string()
            };
            continue;
        }
        let new = if current == "/" {
            format!("/{name}")
        } else {
            format!("{current}/{name}")
        };
        let Ok(meta) = std::fs::symlink_metadata(&new) else {
            current = new;
            continue;
        };
        if !meta.file_type().is_symlink() {
            current = new;
            continue;
        }
        if let Some(cached) = seen.get(&new) {
            current = cached.clone().unwrap_or(new);
            continue;
        }
        let Ok(target) = std::fs::read_link(&new) else {
            current = new;
            continue;
        };
        let target = target.to_string_lossy().into_owned();
        if target.starts_with('/') {
            current = "/".into();
        }
        seen.insert(new.clone(), None);
        rest.push(Some(new));
        rest.push(None);
        let parts: Vec<Option<String>> = target
            .split('/')
            .rev()
            .map(|p| Some(p.to_string()))
            .collect();
        part_count += parts.len();
        rest.extend(parts);
    }
    current
}

fn regex_escape(c: char, out: &mut String) {
    out.push_str(&regex::escape(c.encode_utf8(&mut [0; 4])));
}

/// `fnmatch._translate` plus `_join_translated_parts`, as a `regex` crate pattern.
/// Python's atomic groups `(?>.*?X)` become `.*?X`: for a full match the
/// accepted strings differ only where a later fixed part can match inside an
/// earlier star's span, which the anchored whole-string match still decides alike.
pub fn translate(pattern: &str, star: &str, question: &str) -> String {
    let chars: Vec<char> = pattern.chars().collect();
    let n = chars.len();
    let mut out = String::new();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        i += 1;
        match c {
            '*' => {
                out.push_str(star);
                while i < n && chars[i] == '*' {
                    i += 1;
                }
            }
            '?' => out.push_str(question),
            '[' => {
                let mut j = i;
                if j < n && chars[j] == '!' {
                    j += 1;
                }
                if j < n && chars[j] == ']' {
                    j += 1;
                }
                while j < n && chars[j] != ']' {
                    j += 1;
                }
                if j >= n {
                    out.push_str("\\[");
                    continue;
                }
                let stuff: String = chars[i..j].iter().collect();
                let stuff = if !stuff.contains('-') {
                    stuff.replace('\\', "\\\\")
                } else {
                    let mut chunks: Vec<String> = Vec::new();
                    let mut start = i;
                    let mut k = if chars[i] == '!' { i + 2 } else { i + 1 };
                    while let Some(found) = (k..j).find(|&x| chars[x] == '-') {
                        chunks.push(chars[start..found].iter().collect());
                        start = found + 1;
                        k = found + 3;
                    }
                    let chunk: String = chars[start..j].iter().collect();
                    if chunk.is_empty() {
                        if let Some(last) = chunks.last_mut() {
                            last.push('-');
                        }
                    } else {
                        chunks.push(chunk);
                    }
                    let mut k = chunks.len().saturating_sub(1);
                    while k > 0 {
                        let previous_last = chunks[k - 1].chars().last();
                        let first = chunks[k].chars().next();
                        if let (Some(a), Some(b)) = (previous_last, first)
                            && a > b
                        {
                            let mut merged: String = chunks[k - 1]
                                .chars()
                                .take(chunks[k - 1].chars().count() - 1)
                                .collect();
                            merged.extend(chunks[k].chars().skip(1));
                            chunks[k - 1] = merged;
                            chunks.remove(k);
                        }
                        k -= 1;
                    }
                    chunks
                        .iter()
                        .map(|s| s.replace('\\', "\\\\").replace('-', "\\-"))
                        .collect::<Vec<_>>()
                        .join("-")
                };
                i = j + 1;
                if stuff.is_empty() {
                    out.push_str("[^\\s\\S]");
                } else if stuff == "!" {
                    out.push('.');
                } else {
                    let mut set = String::new();
                    for ch in stuff.chars() {
                        if matches!(ch, '&' | '~' | '|' | '[') {
                            set.push('\\');
                        }
                        set.push(ch);
                    }
                    let set = if let Some(rest) = set.strip_prefix('!') {
                        format!("^{rest}")
                    } else if set.starts_with('^') {
                        format!("\\{set}")
                    } else {
                        set
                    };
                    out.push('[');
                    out.push_str(&set);
                    out.push(']');
                }
            }
            _ => regex_escape(c, &mut out),
        }
    }
    out
}

pub struct Matcher(regex::Regex);

impl Matcher {
    /// `fnmatch.fnmatchcase(name, pattern)`.
    pub fn fnmatch(pattern: &str) -> Self {
        Self::build(&translate(pattern, ".*", "."))
    }

    /// One `pathlib` glob component (`glob.translate`, hidden files included).
    pub fn component(pattern: &str) -> Self {
        Self::build(&translate(pattern, "[^/]*", "[^/]"))
    }

    fn build(body: &str) -> Self {
        let regex = regex::Regex::new(&format!("(?s)^(?:{body})$"))
            .unwrap_or_else(|_| regex::Regex::new("[^\\s\\S]").expect("static regex"));
        Self(regex)
    }

    pub fn is_match(&self, text: &str) -> bool {
        self.0.is_match(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_paths_follow_pathlib() {
        assert_eq!(PPath::new("a//b/./c/").to_string(), "a/b/c");
        assert_eq!(PPath::new("//a").to_string(), "//a");
        assert_eq!(PPath::new("///a").to_string(), "/a");
        assert_eq!(PPath::new("").to_string(), ".");
        assert_eq!(PPath::new("a/b").join("/c").to_string(), "/c");
        assert_eq!(PPath::new("/a/b/c").parents(0).unwrap().to_string(), "/a/b");
        assert_eq!(PPath::new("/a/b/c").parents(-1).unwrap().to_string(), "/");
        assert!(PPath::new("a").parents(1).is_none());
        assert_eq!(
            PPath::new("/r/x/y")
                .relative_to(&PPath::new("/r"))
                .unwrap()
                .to_string(),
            "x/y"
        );
        assert!(PPath::new("/rx").relative_to(&PPath::new("/r")).is_none());
    }

    #[test]
    fn normpath_matches_posixpath() {
        assert_eq!(normpath("a/../../b"), "../b");
        assert_eq!(normpath("/../a"), "/a");
        assert_eq!(normpath("//a/./b/"), "//a/b");
        assert_eq!(normpath("a/.."), ".");
        assert_eq!(dirname("a/b/c"), "a/b");
        assert_eq!(dirname("/a"), "/");
        assert_eq!(dirname("a"), "");
    }

    #[test]
    fn fnmatch_matches_python() {
        assert!(Matcher::fnmatch("*.py").is_match("a.py"));
        assert!(Matcher::fnmatch("*.py").is_match(".a.py"));
        assert!(!Matcher::fnmatch("*.py").is_match("a.pyc"));
        assert!(Matcher::fnmatch("[!a]b").is_match("cb"));
        assert!(!Matcher::fnmatch("[]").is_match("[]x"));
        assert!(Matcher::fnmatch("[a-c]x").is_match("bx"));
        assert!(!Matcher::component("*").is_match("a/b"));
        assert!(Matcher::fnmatch("a*b*c").is_match("aXbYbc"));
    }
}
