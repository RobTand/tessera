//! `graph_impact_tessera.measure_tree`: the shared core's `measure` over
//! Tessera's closures, plus the conftest edge group and the selectors.

use crate::evidence::{Evidence, Set, is_test_side};
use crate::graph::{CONFTEST, Graph, strongly_connected};
use anyhow::{Context, Result};
use rayon::prelude::*;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};

const TEST_PACKAGE: &str = "tests";

pub fn measure_tree(evidence: &Evidence, graph: &Graph) -> Result<Value> {
    let sources: BTreeSet<&String> = evidence
        .modules
        .iter()
        .filter(|m| !is_test_side(m))
        .collect();
    let closures: BTreeMap<_, (Set, BTreeSet<_>)> = graph
        .tests
        .par_iter()
        .map(|test| {
            let (mut modules, data) = graph.closure_parts(test);
            let data_only = data
                .difference(&modules)
                .filter(|file| sources.contains(file))
                .cloned()
                .collect();
            modules.extend(data);
            (test, (modules, data_only))
        })
        .collect();
    let data_only_reach: BTreeMap<_, _> = closures
        .iter()
        .filter_map(|(test, (_, data_only))| (!data_only.is_empty()).then_some((*test, data_only)))
        .collect();
    let reach: BTreeMap<&String, Vec<&String>> = closures
        .iter()
        .map(|(test, (files, _))| {
            let mut kept: Vec<&String> = files.iter().filter(|f| sources.contains(f)).collect();
            kept.sort();
            (*test, kept)
        })
        .collect();
    let mut edges: BTreeSet<(String, String)> = graph
        .edges
        .iter()
        .flat_map(|(s, targets)| targets.iter().map(move |t| (s.clone(), t.clone())))
        .collect();
    edges.extend(
        graph
            .tests
            .iter()
            .map(|t| (t.clone(), CONFTEST.to_string())),
    );
    let mut loc: BTreeMap<String, u64> = BTreeMap::new();
    for module in &sources {
        let bytes = crate::evidence::read_regular(&evidence.root.join(module).os())
            .with_context(|| format!("read {module}"))?;
        loc.insert(
            (*module).clone(),
            bytes.iter().filter(|&&b| b == b'\n').count() as u64,
        );
    }
    let mut nodes: BTreeSet<String> = edges
        .iter()
        .flat_map(|(a, b)| [a.clone(), b.clone()])
        .collect();
    nodes.extend(reach.keys().map(|t| (*t).clone()));
    let mut all_sources: BTreeSet<String> = loc.keys().cloned().collect();
    all_sources.extend(reach.values().flatten().map(|s| (*s).clone()));
    let weights: BTreeMap<&String, u64> = all_sources
        .iter()
        .map(|s| (s, loc.get(s).copied().unwrap_or(0)))
        .collect();
    let mut dependents: BTreeMap<&String, u64> = all_sources.iter().map(|s| (s, 0)).collect();
    for files in reach.values() {
        for source in files {
            *dependents.get_mut(source).context("dependent")? += 1;
        }
    }
    let count = reach.len() as u64;
    let denominator = count * all_sources.len() as u64;
    let total_loc: u64 = weights.values().sum();
    let mut adjacency: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (a, b) in &edges {
        adjacency.entry(a.clone()).or_default().insert(b.clone());
    }
    let mut graph_nodes = nodes.clone();
    graph_nodes.extend(all_sources.iter().cloned());
    let components = strongly_connected(&graph_nodes, &adjacency);
    let largest = components
        .iter()
        .max_by(|a, b| (a.len(), *a).cmp(&(b.len(), *b)))
        .cloned()
        .unwrap_or_default();
    let mut sizes: Vec<usize> = reach.values().map(Vec::len).collect();
    sizes.sort();
    let dependent_total: u64 = dependents.values().sum();
    let weighted: u64 = dependents.iter().map(|(p, n)| weights[p] * n).sum();
    let u_pct = if denominator > 0 {
        (100 * dependent_total) as f64 / denominator as f64
    } else {
        0.0
    };
    let loc_u_pct = if count > 0 && total_loc > 0 {
        (100 * weighted) as f64 / (count * total_loc) as f64
    } else {
        0.0
    };
    let median: Value = match sizes.len() {
        0 => json!(0),
        n if n % 2 == 1 => json!(sizes[n / 2]),
        n => json!((sizes[n / 2 - 1] + sizes[n / 2]) as f64 / 2.0),
    };
    let p90 = if sizes.is_empty() {
        0
    } else {
        sizes[((0.9 * sizes.len() as f64).ceil() as usize).max(1) - 1]
    };
    let test_to_test: Vec<String> = edges
        .iter()
        .filter(|(a, b)| reach.contains_key(a) && reach.contains_key(b))
        .map(|(a, b)| format!("{a} -> {b}"))
        .collect();
    let mut conftest: Vec<String> = graph
        .reach(CONFTEST)
        .iter()
        .filter(|m| !is_test_side(m))
        .map(|m| format!("{CONFTEST} -> {m}"))
        .collect();
    conftest.sort();
    let mut selectors: BTreeMap<&String, BTreeSet<&String>> = BTreeMap::new();
    for (test, (files, _)) in &closures {
        for file in files {
            selectors.entry(file).or_default().insert(test);
        }
    }
    let mut figures = Map::new();
    figures.insert("reach".into(), json!(reach));
    figures.insert("data_only_reach".into(), json!(data_only_reach));
    figures.insert(
        "test_packages".into(),
        Value::Object(
            reach
                .keys()
                .map(|t| ((*t).clone(), json!(TEST_PACKAGE)))
                .collect(),
        ),
    );
    figures.insert("base_package_max_reach".into(), Value::Null);
    figures.insert("edge_diff".into(), Value::Null);
    figures.insert("test_count".into(), json!(count));
    figures.insert("source_files".into(), json!(all_sources.len()));
    figures.insert(
        "edges".into(),
        json!(edges.iter().map(|(a, b)| [a, b]).collect::<Vec<_>>()),
    );
    figures.insert("loc".into(), json!(weights));
    figures.insert("dependents".into(), json!(dependents));
    figures.insert("u_pct".into(), json!(u_pct));
    figures.insert("loc_u_pct".into(), json!(loc_u_pct));
    figures.insert("scc_max".into(), json!(largest.len()));
    figures.insert("scc_members".into(), json!(largest));
    figures.insert("components".into(), json!(components));
    figures.insert("reach_median".into(), median);
    figures.insert("reach_p90".into(), json!(p90));
    figures.insert(
        "reach_max".into(),
        json!(sizes.last().copied().unwrap_or(0)),
    );
    figures.insert(
        "edge_groups".into(),
        json!({"test_to_test": test_to_test, "conftest_source": conftest}),
    );
    figures.insert("selectors".into(), json!(selectors));
    Ok(Value::Object(figures))
}
