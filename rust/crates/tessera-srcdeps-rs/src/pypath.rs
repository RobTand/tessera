//! `pathlib.PurePosixPath` and `posixpath.normpath` as CPython 3.12 defines them.

use std::fmt;

/// A parsed POSIX path: root is "", "/" or "//", and the tail has no "" or "." part.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PyPath {
    root: &'static str,
    tail: Vec<String>,
}

impl PyPath {
    /// `PurePosixPath(text)`: `posixpath.splitroot`, then drop empty and "." parts.
    pub fn parse(text: &str) -> Self {
        let (root, rel) = if !text.starts_with('/') {
            ("", text)
        } else if !text[1..].starts_with('/') || text[2..].starts_with('/') {
            ("/", &text[1..])
        } else {
            ("//", &text[2..])
        };
        let tail = rel
            .split('/')
            .filter(|p| !p.is_empty() && *p != ".")
            .map(str::to_owned)
            .collect();
        Self { root, tail }
    }

    /// `Path(*parts)`: each part joined in turn.
    pub fn from_parts<S: AsRef<str>>(parts: &[S]) -> Self {
        parts.iter().fold(Self::parse(""), |path, part| {
            path.join(&Self::parse(part.as_ref()))
        })
    }

    /// `Path.parts`: the root first when there is one.
    pub fn parts(&self) -> Vec<&str> {
        let root = (!self.root.is_empty()).then_some(self.root);
        root.into_iter()
            .chain(self.tail.iter().map(String::as_str))
            .collect()
    }

    pub fn tail(&self) -> &[String] {
        &self.tail
    }

    pub fn is_absolute(&self) -> bool {
        !self.root.is_empty()
    }

    /// `self / other`: an absolute `other` replaces `self`.
    pub fn join(&self, other: &Self) -> Self {
        if other.is_absolute() {
            return other.clone();
        }
        let mut tail = self.tail.clone();
        tail.extend(other.tail.iter().cloned());
        Self {
            root: self.root,
            tail,
        }
    }

    pub fn join_str(&self, other: &str) -> Self {
        self.join(&Self::parse(other))
    }

    pub fn parent(&self) -> Self {
        let mut tail = self.tail.clone();
        tail.pop();
        Self {
            root: self.root,
            tail,
        }
    }

    /// `self.parents[index]`, or `None` where CPython raises `IndexError`.
    pub fn ancestor(&self, index: i64) -> Option<Self> {
        let count = i64::try_from(self.tail.len()).ok()?;
        if index >= count || index < -count {
            return None;
        }
        let index = if index < 0 { index + count } else { index };
        let keep = usize::try_from(count - index - 1).ok()?;
        Some(Self {
            root: self.root,
            tail: self.tail[..keep].to_vec(),
        })
    }
}

impl fmt::Display for PyPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.root.is_empty() && self.tail.is_empty() {
            return f.write_str(".");
        }
        write!(f, "{}{}", self.root, self.tail.join("/"))
    }
}

/// `posixpath.normpath`.
pub fn normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".to_owned();
    }
    let slashes = match (
        path.starts_with('/'),
        path.starts_with("//") && !path.starts_with("///"),
    ) {
        (false, _) => 0,
        (true, true) => 2,
        (true, false) => 1,
    };
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        if part.is_empty() || part == "." {
            continue;
        }
        if part != ".." || (slashes == 0 && parts.is_empty()) || parts.last() == Some(&"..") {
            parts.push(part);
        } else {
            parts.pop();
        }
    }
    let joined = "/".repeat(slashes) + &parts.join("/");
    if joined.is_empty() {
        ".".to_owned()
    } else {
        joined
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_like_pure_posix_path() {
        for (text, shown, parts) in [
            ("", ".", vec![]),
            ("a//b/./c/", "a/b/c", vec!["a", "b", "c"]),
            ("/", "/", vec!["/"]),
            ("//a", "//a", vec!["//", "a"]),
            ("///a", "/a", vec!["/", "a"]),
            ("a/../b", "a/../b", vec!["a", "..", "b"]),
        ] {
            let path = PyPath::parse(text);
            assert_eq!(path.to_string(), shown);
            assert_eq!(path.parts(), parts);
        }
    }

    #[test]
    fn joins_parents_and_normalizes_like_cpython() {
        let path = PyPath::parse("/r/a/b");
        assert_eq!(path.join_str("/x").to_string(), "/x");
        assert_eq!(PyPath::parse(".").join_str("b").to_string(), "b");
        assert_eq!(path.ancestor(0).unwrap().to_string(), "/r/a");
        assert_eq!(path.ancestor(-1).unwrap().to_string(), "/");
        assert_eq!(path.ancestor(3), None);
        assert_eq!(path.ancestor(-4), None);
        assert_eq!(PyPath::from_parts(&["//", "a"]).to_string(), "//a");
        assert_eq!(normpath("//a/./b/../c/"), "//a/c");
        assert_eq!(normpath("../a/.."), "..");
        assert_eq!(normpath("/.."), "/");
    }
}
