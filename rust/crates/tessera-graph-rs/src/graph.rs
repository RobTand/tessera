//! `tools/bazel/graph.py`: each test file's Bazel input closure.

use crate::evidence::{Evidence, Set, is_test, is_test_side};
use anyhow::Result;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

pub const CONFTEST: &str = "tests/conftest.py";
const SHARED_FILES: [&str; 1] = ["pyproject.toml"];

/// Tarjan's algorithm, iterative, over `nodes` in sorted order; children sorted.
/// Components are sorted, and so is the list.
pub fn strongly_connected(
    nodes: &BTreeSet<String>,
    edges: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<Vec<String>> {
    let empty = BTreeSet::new();
    let mut index: BTreeMap<&str, usize> = BTreeMap::new();
    let mut low: BTreeMap<&str, usize> = BTreeMap::new();
    let mut on_stack: BTreeSet<&str> = BTreeSet::new();
    let mut stack: Vec<&str> = Vec::new();
    let mut components: Vec<Vec<String>> = Vec::new();
    let mut counter = 0;
    for start in nodes {
        if index.contains_key(start.as_str()) {
            continue;
        }
        let children = |node: &str| {
            edges
                .get(node)
                .unwrap_or(&empty)
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
        };
        let mut work: Vec<(&str, Vec<&str>, usize)> = vec![(start.as_str(), children(start), 0)];
        index.insert(start, counter);
        low.insert(start, counter);
        counter += 1;
        stack.push(start);
        on_stack.insert(start);
        while let Some((node, kids, position)) = work.last_mut() {
            let node = *node;
            let mut advanced = None;
            while *position < kids.len() {
                let child = kids[*position];
                *position += 1;
                if !index.contains_key(child) {
                    index.insert(child, counter);
                    low.insert(child, counter);
                    counter += 1;
                    stack.push(child);
                    on_stack.insert(child);
                    advanced = Some(child);
                    break;
                }
                if on_stack.contains(child) {
                    let value = low[node].min(index[child]);
                    low.insert(node, value);
                }
            }
            if let Some(child) = advanced {
                work.push((child, children(child), 0));
                continue;
            }
            work.pop();
            if let Some((parent, _, _)) = work.last() {
                let value = low[parent].min(low[node]);
                low.insert(parent, value);
            }
            if low[node] == index[node] {
                let mut component = Vec::new();
                while let Some(member) = stack.pop() {
                    on_stack.remove(member);
                    component.push(member.to_string());
                    if member == node {
                        break;
                    }
                }
                component.sort();
                components.push(component);
            }
        }
    }
    components.sort();
    components
}

pub struct Graph<'e> {
    pub evidence: &'e Evidence,
    pub edges: BTreeMap<String, Set>,
    pub data: BTreeMap<String, Set>,
    pub tests: Vec<String>,
    reach: BTreeMap<String, Set>,
    tree_reads: BTreeMap<String, Set>,
    programs: BTreeMap<String, Set>,
}

impl<'e> Graph<'e> {
    pub fn new(evidence: &'e Evidence) -> Result<Self> {
        let modules = &evidence.modules;
        let edges: BTreeMap<String, Set> = modules
            .par_iter()
            .map(|p| (p.clone(), evidence.edges(p)))
            .collect();
        let data = modules
            .par_iter()
            .map(|p| Ok((p.clone(), evidence.data(p)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let tree_reads = modules
            .par_iter()
            .map(|p| Ok((p.clone(), evidence.tree_reads(p)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let programs = modules
            .par_iter()
            .map(|p| (p.clone(), evidence.programs(p)))
            .collect();
        let tests = modules.iter().filter(|p| is_test(p)).cloned().collect();
        let mut graph = Self {
            evidence,
            edges,
            data,
            tests,
            reach: BTreeMap::new(),
            tree_reads,
            programs,
        };
        let mut starts: Vec<String> = modules.clone();
        starts.push(CONFTEST.into());
        graph.reach = starts
            .par_iter()
            .map(|s| (s.clone(), graph.compute_reach(s)))
            .collect();
        Ok(graph)
    }

    fn compute_reach(&self, start: &str) -> Set {
        let mut seen: Set = [start.to_string()].into_iter().collect();
        let mut pending = vec![start.to_string()];
        while let Some(node) = pending.pop() {
            for module in self.edges.get(&node).into_iter().flatten() {
                if seen.insert(module.clone()) {
                    pending.push(module.clone());
                }
            }
        }
        seen
    }

    /// Every module `start` imports, transitively, itself included.
    pub fn reach(&self, start: &str) -> Set {
        self.reach
            .get(start)
            .cloned()
            .unwrap_or_else(|| self.compute_reach(start))
    }

    /// Tree reads of the production modules a test imports directly.
    pub fn test_data(&self, test: &str) -> Set {
        let mut found = Set::default();
        for module in self
            .edges
            .get(test)
            .into_iter()
            .flatten()
            .filter(|m| !is_test_side(m))
        {
            found.extend(self.tree_reads.get(module).into_iter().flatten().cloned());
        }
        found
    }

    /// (modules a test launches, files its shell scripts name).
    pub fn launches(&self, test: &str) -> (Set, Set) {
        let scripts_of = &self.evidence.scripts;
        let mut reached = self.reach(test);
        reached.extend(self.reach(CONFTEST));
        let (mut found, mut files) = (Set::default(), Set::default());
        let test_data = self.test_data(test);
        loop {
            let mut new = Set::default();
            for module in &reached {
                new.extend(self.programs.get(module).into_iter().flatten().cloned());
            }
            let mut scripts: BTreeSet<String> = test_data
                .iter()
                .chain(
                    reached
                        .iter()
                        .flat_map(|m| self.data.get(m).into_iter().flatten()),
                )
                .filter(|f| scripts_of.contains_key(*f))
                .cloned()
                .collect();
            let mut seen: BTreeSet<String> = BTreeSet::new();
            while let Some(script) = scripts.iter().find(|s| !seen.contains(*s)).cloned() {
                seen.insert(script.clone());
                let (modules, named) = &scripts_of[&script];
                new.extend(modules.iter().cloned());
                files.extend(named.iter().cloned());
                files.insert(script.clone());
                scripts.extend(
                    named
                        .iter()
                        .filter(|f| scripts_of.contains_key(*f))
                        .cloned(),
                );
            }
            new.retain(|m| !reached.contains(m) && !found.contains(m));
            if new.is_empty() {
                return (found, files);
            }
            for module in &new {
                reached.extend(self.reach(module));
            }
            found.extend(new);
        }
    }

    /// Every repository file the test target holds.
    pub fn closure(&self, test: &str) -> Set {
        let mut modules = self.reach(test);
        modules.extend(self.reach(CONFTEST));
        let (launched, script_files) = self.launches(test);
        for program in &launched {
            modules.extend(self.reach(program));
        }
        let mut files: Set = modules.clone();
        files.extend(SHARED_FILES.iter().map(|s| s.to_string()));
        files.extend(script_files);
        for module in &modules {
            files.extend(self.data.get(module).into_iter().flatten().cloned());
        }
        files.extend(self.test_data(test));
        files
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tarjan_groups_cycles_and_sorts() {
        let nodes: BTreeSet<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
        let mut edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for (a, b) in [("a", "b"), ("b", "a"), ("c", "d")] {
            edges.entry(a.into()).or_default().insert(b.into());
        }
        let components = strongly_connected(&nodes, &edges);
        assert_eq!(
            components,
            vec![
                vec!["a".to_string(), "b".into()],
                vec!["c".into()],
                vec!["d".into()]
            ]
        );
    }
}
