"""Give a remote test the gate environment: no CUDA device, one math thread, no credentials."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import venv

# Every gate test runs with these.
GATE_ENVIRONMENT = {
    'CUDA_VISIBLE_DEVICES': '',
    'OMP_NUM_THREADS': '1',
    'RAYON_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'OPENBLAS_NUM_THREADS': '1',
    'GIT_AUTHOR_NAME': 'Tessera CI',
    'GIT_AUTHOR_EMAIL': 'ci@example.invalid',
    'GIT_COMMITTER_NAME': 'Tessera CI',
    'GIT_COMMITTER_EMAIL': 'ci@example.invalid',
    # A remote test has no .git. Exports stamp the commit they came from
    # (tessera.serving_parts.git_hash), and this is how a caller without git
    # supplies one. A fixed value keeps results cacheable across commits.
    'TESSERA_GIT': 'bazel-remote-test',
    # This lane builds every rust/crates engine (rust_engines below), so a Rust
    # parity test that has no engine here fails; it does not skip.
    'TESSERA_RUST_ENGINES': 'required',
}
# What Bazel's test runner adds. A hosted shard has none of it.
BAZEL_PREFIXES = ('TEST_', 'RUNFILES_', 'BASH_FUNC_', 'GTEST_', 'COVERAGE_', 'TESTBRIDGE_', 'LD_', 'TS_BAZEL_')
# A Remote Bazel runner holds BuildBuddy's API key in its environment, and a
# child that inherits it can print it into an uploaded log. No test needs one.
SECRET_NAMES = {'BUILDBUDDY_API_KEY', 'MERGIFY_TOKEN', 'GITHUB_TOKEN'}
SECRET_SUFFIXES = ('_API_KEY', '_TOKEN')


def is_secret(name):
    return name in SECRET_NAMES or name.endswith(SECRET_SUFFIXES)


BAZEL_NAMES = {'JAVA_RUNFILES', 'PYTHON_RUNFILES', 'XML_OUTPUT_FILE', 'BAZEL_TEST', 'PYTHONSAFEPATH',
               'RUNTEST_PRESERVE_CWD', 'TZ', 'BUILD_EXECROOT'}


def compilers(cc):
    """CC and CXX from the cc toolchain's C compiler: torch's cpp_extension and
    Inductor run CXX, and the C++ driver sits beside the C one."""
    if not cc:
        return {}
    path = Path(cc)
    cxx = path.with_name(path.name.replace('gcc', 'g++').replace('clang', 'clang++')) \
        if path.name.endswith(('gcc', 'clang')) else path.with_name('c++')
    return {'CC': str(path), 'CXX': str(cxx)}


def installed_tree(name):
    """The directory an installed package sits in, or None: what a checkout root
    of it would hold, as far as tests/box_artifacts.py reads one."""
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.origin:
        return None
    return str(Path(spec.origin).resolve().parent.parent)


def gate_environment(environ, root, scratch):
    """The pytest process's environment: the caller's minus Bazel's, plus the gate's.

    TMPDIR and HOME are short and on the execroot's filesystem: Bazel's
    TEST_TMPDIR is too long for the AF_UNIX sockets tests bind, and torch's
    build directories must allow execution.
    """
    environment = {name: value for name, value in environ.items()
                   if not name.startswith(BAZEL_PREFIXES) and name not in BAZEL_NAMES and not is_secret(name)}
    environment.update(GATE_ENVIRONMENT)
    environment.update(compilers(environ.get('TS_BAZEL_CC')))
    environment['TMPDIR'] = environment['HOME'] = str(scratch)
    # tests/box_artifacts.py's "prismaquant" root: the pinned, installed
    # PrismaQuant (tools/ci/gate_prismaquant_requirements.txt) unless a caller
    # named a checkout.
    tree = installed_tree('prismaquant')
    if tree and not environment.get('TESSERA_PRISMAQUANT_DIR'):
        environment['TESSERA_PRISMAQUANT_DIR'] = tree
    # gate_collect and the gate helpers in tools/ci first, then src.
    environment['PYTHONPATH'] = os.pathsep.join([str(root / 'tools/ci'), str(root / 'src')])
    return environment


# //tools/bazel:rust_bins (tools/bazel/rust.bzl): each engine's runfiles path and SHA-256.
RUST_BINS = '_main/tools/bazel/rust_bins.json'
# The variable that names each engine; its pin is that name with _SHA256.
RUST_VARIABLES = {'tessera-alphabet-rs': 'TESSERA_ALPHABET_RS', 'tessera-graph-rs': 'TESSERA_GRAPH_RS',
                  'tessera-srcdeps-rs': 'TESSERA_SRCDEPS_RS', 'tessera-wire-rs': 'TESSERA_WIRE_RS_BUILT'}


def rust_engines(environ):
    """Load the wire pins from runfiles and the other engines named in TS_BAZEL_RUST.

    Local runfiles are symlinks into Bazel's output base, and every loader
    refuses a link, so each path resolves to its real file. A named engine
    that the manifest does not hold raises.
    """
    names = environ.get('TS_BAZEL_RUST', '').split()
    if not names and 'TEST_SRCDIR' not in environ:
        return {}
    runfiles = Path(environ['TEST_SRCDIR'])
    built = json.loads((runfiles / RUST_BINS).read_text()) if names else {}
    wire = runfiles / '_main/tools/bazel/wire_rust_bin.json'
    if wire.is_file():
        built.update(json.loads(wire.read_text()))
        names.append('tessera-wire-rs')
    variables = {}
    for name in set(names):
        variables[RUST_VARIABLES[name]] = os.path.realpath(runfiles / built[name]['path'])
        variables[RUST_VARIABLES[name] + '_SHA256'] = built[name]['sha256']
    return variables


def short_scratch(private):
    """A new directory as near the root as possible, on TEST_TMPDIR's filesystem."""
    device, base = private.stat().st_dev, private
    for parent in private.parents:
        if parent.stat().st_dev != device or not os.access(parent, os.W_OK | os.X_OK):
            break
        base = parent
    return Path(tempfile.mkdtemp(prefix='t', dir=base))


def checkout_of(runfiles):
    """The runner's git checkout: runfiles of a local, unsandboxed test link into it."""
    root = (runfiles / 'pyproject.toml').resolve().parent
    if not (root / '.git').exists():
        raise RuntimeError(f'runner-lane test needs a git checkout; {root} is not one. '
                           'Run it on a Remote Bazel runner (docs/bazel.md).')
    return root


def prepare_remote_test(root):
    """Short scratch and an interpreter whose children keep Bazel's packages.

    Returns the scratch directory and the environment for pytest.
    """
    scratch = short_scratch(Path(os.environ['TEST_TMPDIR']).resolve())
    # Python's -I ignores PYTHONPATH, and tests start children with their own
    # environment. A real venv with a .pth keeps declared Bazel dependencies.
    environment = Path(os.environ['TEST_TMPDIR']).resolve() / 'python-environment'
    if not (environment / 'pyvenv.cfg').exists():
        venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
    site = next(environment.glob('lib/python*/site-packages'))
    paths = [str(Path(path).resolve()) for path in sys.path if path]
    (site / 'bazel-runfiles.pth').write_text('\n'.join(paths) + '\n')
    sys.executable = str(environment / 'bin/python')
    variables = gate_environment(os.environ, root, scratch)
    variables.update(rust_engines(os.environ))
    # Tests run python3 and python from PATH.
    variables['PATH'] = os.pathsep.join([str(environment / 'bin'), os.environ.get('PATH', '')])
    return scratch, variables
