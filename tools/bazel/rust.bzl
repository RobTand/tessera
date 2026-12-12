"""One macro per rust/crates crate: its cdylib or binary, and its unit tests."""

load("@rules_rust//rust:defs.bzl", "rust_binary", "rust_shared_library", "rust_test")

def ts_crate(crate, kind, srcs, deps = [], dev_deps = []):
    """Declare the Bazel targets of rust/crates/<crate>, an edition 2024 crate.

    Args:
      crate: the directory and Cargo package name.
      kind: "cdylib" or "bin", as Cargo builds it.
      srcs: the files under src/; the crate root is lib.rs or main.rs.
      deps: dependency labels from the crate's own crate_universe hub.
      dev_deps: dependencies of the tests only.
    """
    name = crate.replace("-", "_")
    common = dict(
        srcs = ["//:rust/crates/%s/src/%s" % (crate, path) for path in srcs],
        crate_root = "//:rust/crates/%s/src/%s" % (crate, "lib.rs" if kind == "cdylib" else "main.rs"),
        edition = "2024",
    )
    (rust_shared_library if kind == "cdylib" else rust_binary)(name = name, deps = deps, **common)
    rust_test(name = name + "_test", deps = deps + dev_deps, **common)

def _rust_bins_impl(ctx):
    artifacts = {}
    for target, crate in ctx.attr.crates.items():
        outputs = target[DefaultInfo].files.to_list()
        if len(outputs) != 1:
            fail("%s must build exactly one artifact, not %s" % (crate, outputs))
        artifacts[crate] = outputs[0]
    manifest = ctx.actions.declare_file(ctx.label.name + ".json")

    # {crate: {"path": its runfiles path, "sha256": its digest}}, which tools/bazel/runtime.py reads.
    entries = ['printf \'%s"%s":{"path":"%s/%s","sha256":"%%s"}\' "$(sha256sum %s | cut -d" " -f1)"' % (
        "," if index else "{",
        crate,
        ctx.workspace_name,
        artifact.short_path,
        artifact.path,
    ) for index, (crate, artifact) in enumerate(sorted(artifacts.items()))]
    ctx.actions.run_shell(
        inputs = artifacts.values(),
        outputs = [manifest],
        command = "set -eu; { %s; printf '}\\n'; } > %s" % ("; ".join(entries), manifest.path),
        mnemonic = "RustBinsManifest",
    )
    return [DefaultInfo(files = depset([manifest]), runfiles = ctx.runfiles(files = [manifest] + artifacts.values()))]

rust_bins = rule(
    implementation = _rust_bins_impl,
    doc = "The rust/crates artifacts and a manifest of their runfiles paths and SHA-256 digests.",
    attrs = {"crates": attr.label_keyed_string_dict(doc = "Each artifact target and its Cargo package name.")},
)
