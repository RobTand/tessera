"""A fresh extension directory is a valid pre-build measurement state."""
from pathlib import Path
import json
import os
import subprocess
import shutil
import sys

import pytest


def test_reviewed_launch_has_no_staged_transport_mode():
    root = Path(__file__).resolve().parents[1]
    expected = json.loads((root / 'experiments/configs/stageprev_793_expected.json').read_text())
    assert 'BENCH_STRICT_STAGED' not in expected['launch']
    wrapper = (root / 'experiments/t8r_speed/bench_t8r.sh').read_text()
    assert 'BENCH_STRICT_STAGED' not in wrapper


def extension_listing(directory):
    path=Path(__file__).resolve().parents[1]/'experiments/t8r_speed/bench_t8r.sh'
    source=path.read_text()
    start=source.index('ext_libs() {')
    end=source.index('\nEXT_BEFORE=',start)
    command=source[start:end]+'\nEXT_DIR=$1\nresult=$(ext_libs)\nprintf "%s" "$result"\n'
    return subprocess.run(['bash','-euo','pipefail','-c',command,'listing',str(directory)],
                          capture_output=True,text=True,check=True).stdout


def test_fresh_extension_directory_is_valid(tmp_path):
    assert extension_listing(tmp_path)==''


def test_existing_extension_identity_stays_visible(tmp_path):
    directory=tmp_path/'tessera_native';directory.mkdir()
    library=directory/'fixture.so';library.write_bytes(b'not-a-build-probe')
    result=extension_listing(tmp_path)
    timestamp,name=result.strip().split(maxsplit=1)
    assert int(timestamp)==int(library.stat().st_mtime)
    assert name.endswith('tessera_native/fixture.so')


def wrapper_environment(tmp_path):
    checkout = tmp_path / 'checkout'
    (checkout / 'experiments').mkdir(parents=True)
    (checkout / 'experiments/runtime_image.sh').write_text(
        'runtime_image_require() { RUNTIME_IMAGE_CONTAINER_ENV=""; RUNTIME_IMAGE_JSON="{}"; }\n')
    (checkout / 'pyproject.toml').write_text('[project]\nname="tessera-quant"\nversion="0.0.0"\n')
    tools = checkout / 'tools'
    tools.mkdir()
    root = Path(__file__).resolve().parents[1]
    shutil.copyfile(root / 'tools/_flux_gpu_jobspec.py', tools / '_flux_gpu_jobspec.py')
    shutil.copyfile(root / 'tools/_flux_shape.py', tools / '_flux_shape.py')
    source = tmp_path / 'frozen-src'
    kernel = source / 'tessera/serving/csrc/routed_fused_window.cu'
    kernel.parent.mkdir(parents=True)
    kernel.write_text('// reviewed frozen source\n')
    extensions = tmp_path / 'retained-extensions'
    packages = tmp_path / 'packages'
    packages.mkdir()
    for name in ('pytest', '_pytest', 'pluggy', 'iniconfig', 'packaging', 'pygments', 'xdist', 'execnet'):
        (packages / name).mkdir()
    (packages / 'py.py').write_text('')
    binaries = tmp_path / 'bin'
    binaries.mkdir()
    docker = binaries / 'docker'
    docker.write_text('#!/bin/bash\nprintf "%s\\0" "$@" > "$DOCKER_ARGV_PATH"\n')
    docker.chmod(0o755)
    podman = binaries / 'podman'
    podman.write_text("#!/usr/bin/env python3\nimport json, os, pathlib, sys\nargs=sys.argv[1:]\np=pathlib.Path(os.environ['DOCKER_ARGV_PATH'])\nif args[0]=='info': print('true')\nelif args[0]=='create':\n p.write_bytes(('\\0'.join(args)+'\\0').encode())\n pathlib.Path(args[args.index('--cidfile')+1]).write_text('b'*64)\nelif args[0]=='start':\n a=p.read_bytes().decode().rstrip('\\0').split('\\0')\n scratch=a[a.index('--volume')+1].split(':')[0]\n pathlib.Path(scratch,'container-status').write_text('Cpus_allowed_list:\\t'+','.join(map(str,sorted(os.sched_getaffinity(0))))+'\\n')\nelif args[:2]==['container','exists']: sys.exit(1)\n")
    podman.chmod(0o755)
    flux = binaries / 'flux'
    flux.write_text('#!/bin/sh\nif [ "$3" = --to=dec ]; then echo 123; else echo f123; fi\n')
    flux.chmod(0o755)
    findmnt = binaries / 'findmnt'
    findmnt.write_text('#!/bin/sh\necho ext4\n')
    findmnt.chmod(0o755)
    argv_path = tmp_path / 'argv'
    env = {k: v for k, v in os.environ.items() if not k.startswith(('BENCH_', 'NATIVE_', 'TEST_'))}
    env.update(PATH=str(binaries) + os.pathsep + os.environ['PATH'],
               ORACLE_IMAGE='example.invalid/cuda@sha256:' + 'a' * 64, TEST_RUNNER_SP=str(packages),
               BENCH_SRC=str(source), BENCH_EXT_DIR=str(extensions), TEST_XDIST='1',
               DOCKER_ARGV_PATH=str(argv_path), FLUX_JOB_ID="f123",
               CUDA_VISIBLE_DEVICES="0", FLUX_SCRATCH=str(tmp_path / "scratch"))
    return checkout, source, extensions, argv_path, env


@pytest.mark.parametrize('canonical', [False, True])
def test_gpu_test_wrapper_reuses_native_namespace_and_xdist(tmp_path, canonical):
    wrapper = Path(__file__).resolve().parents[1] / 'experiments/routed_fused_tests.sh'
    checkout, source, extensions, argv_path, env = wrapper_environment(tmp_path)
    container_source = '/tessera/src' if canonical else '/work/src'
    container_extensions = '/ext' if canonical else str(extensions)
    if canonical:
        env.update(NATIVE_CONTAINER_SRC=container_source, NATIVE_CONTAINER_EXT=container_extensions)
    subprocess.run(['bash', str(wrapper), str(checkout), str(tmp_path / 'out'),
                    '-n', '2', '--dist', 'worksteal', 'owned-case'],
                   env=env, check=True, capture_output=True, text=True)
    args = argv_path.read_bytes().decode().rstrip('\0').split('\0')
    assert str(source) + ':' + container_source + ':ro' in args
    assert str(extensions) + ':' + container_extensions in args
    assert 'TORCH_EXTENSIONS_DIR=' + container_extensions in args
    assert 'NATIVE_CONTAINER_SRC=' + container_source in args
    if canonical:
        assert 'native_test_source' in args
        assert str(checkout / 'pyproject.toml') + ':/tessera/pyproject.toml:ro' in args
    assert 'xdist.plugin' in args
    assert args[-5:] == ['-n', '2', '--dist', 'worksteal', 'owned-case']


@pytest.mark.parametrize('canonical', [False, True])
def test_build_wrapper_matches_the_consumer_namespace(tmp_path, canonical):
    wrapper = Path(__file__).resolve().parents[1] / 'experiments/t8r_speed/build_ext.sh'
    checkout, source, extensions, argv_path, env = wrapper_environment(tmp_path)
    container_source = '/tessera/src' if canonical else '/work/src'
    container_extensions = '/ext' if canonical else str(extensions)
    work = tmp_path / 'owned-library-work'
    env['NATIVE_BUILD_WORK_DIR'] = str(work)
    if canonical:
        env.update(NATIVE_CONTAINER_SRC=container_source, NATIVE_CONTAINER_EXT=container_extensions)
    result = subprocess.run(['bash', str(wrapper), str(checkout), str(extensions), 'e4m3mma'],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    args = argv_path.read_bytes().decode().rstrip('\0').split('\0')
    assert args[0] == 'create'
    assert str(source) + ':' + container_source + ':ro' in args
    assert str(extensions) + ':' + container_extensions in args
    assert 'TORCH_EXTENSIONS_DIR=' + container_extensions in args
    assert 'PYTHONPATH=' + container_source in args
    assert 'HOME=' + str(work / 'home') in args
    assert args.count('TMPDIR=/tessera-scratch/tmp') == 1
    assert not any(value.startswith('TMPDIR=' + str(work)) for value in args)
    assert not any(value.startswith('nvidia.com/gpu=') for value in args)
    assert 'CUDA_VISIBLE_DEVICES=' in args
    image_index = args.index(env['ORACLE_IMAGE'])
    assert args[image_index - 2:image_index] == ['--entrypoint', '/bin/sh']
    assert args[args.index('-w') + 1] == '/work'
    assert args[image_index + 1:image_index + 6] == [
        '-ec', 'cat /proc/self/status > /tessera-scratch/container-status; exec "$@"',
        'tessera-gpu', 'python3', '-c']
    program = args[image_index + 6]
    assert program.startswith('import glob, hashlib, json, os, sys, time\n')
    assert 'for lib in sys.argv[1:]:' in program
    assert 'finalize(Path(so).parent, source)' in program
    compile(program, '<build_ext python3 -c>', 'exec')
    assert args[image_index + 7:] == ['e4m3mma']


def test_build_program_refuses_an_empty_library_record(tmp_path):
    root = Path(__file__).resolve().parents[1]
    checkout, source, extensions, argv_path, env = wrapper_environment(tmp_path)
    result = subprocess.run(['bash', str(root / 'experiments/t8r_speed/build_ext.sh'),
                             str(checkout), str(extensions), 'e4m3mma'],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    args = argv_path.read_bytes().decode().rstrip('\0').split('\0')
    program = args[args.index('-c') + 1]
    empty = subprocess.run([sys.executable, '-c', program], cwd=root,
                           env={**env, 'TORCH_EXTENSIONS_DIR': str(extensions),
                                'NATIVE_BUILD_IMAGE_RECORD': '{}', 'PYTHONPATH': str(root / 'src')},
                           capture_output=True, text=True, timeout=30)
    assert empty.returncode != 0, empty.stdout + empty.stderr
    assert 'at least one library' in empty.stderr
    assert not (extensions / 'native-build-record.json').exists()


def test_build_wrapper_preserves_container_failure(tmp_path):
    root = Path(__file__).resolve().parents[1]
    checkout, source, extensions, argv_path, env = wrapper_environment(tmp_path)
    podman = Path(env['PATH'].split(os.pathsep)[0]) / 'podman'
    podman.write_text(podman.read_text().replace("elif args[:2]==['container','exists']:",
                                               " sys.exit(7)\nelif args[:2]==['container','exists']:"))
    result = subprocess.run(['bash', str(root / 'experiments/t8r_speed/build_ext.sh'),
                             str(checkout), str(extensions), 'e4m3mma'],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 7, result.stdout + result.stderr
    assert 'end=' not in result.stdout


@pytest.mark.parametrize('override', [False, True])
def test_native_build_scratch_root_uses_wrapper_convention(tmp_path, override):
    root = Path(__file__).resolve().parents[1]
    checkout, source, extensions, argv_path, env = wrapper_environment(tmp_path)
    (checkout / 'tools/_flux_gpu_jobspec.py').write_text(
        'import json, os, pathlib, sys\n'
        'pathlib.Path(os.environ["DOCKER_ARGV_PATH"]).write_text(json.dumps(sys.argv[1:]))\n')
    expected = env['FLUX_SCRATCH'] if override else '/tmp/flux-vanilla'
    if not override:
        env.pop('FLUX_SCRATCH')
    result = subprocess.run(['bash', str(root / 'experiments/t8r_speed/build_ext.sh'),
                             str(checkout), str(extensions), 'e4m3mma'],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    args = json.loads(argv_path.read_text())
    assert args[args.index('--scratch-root') + 1] == expected


@pytest.mark.parametrize('selection', ['0', '1'])
@pytest.mark.parametrize('canonical', [False, True])
def test_actual_wrapper_forwards_resident_layout_selection(tmp_path, selection, canonical):
    """Execute the real wrapper; image inspection and Docker only are inert."""
    wrapper = Path(__file__).resolve().parents[1] / 'experiments/t8r_speed/bench_t8r.sh'
    checkout, source, extensions, argv_path, env = wrapper_environment(tmp_path)
    artifact = tmp_path / 'artifact'
    artifact.mkdir()
    (artifact / 'config.json').write_text('{}')
    extensions.mkdir()
    env['TESSERA_ROUTED_PIECE_MAJOR'] = selection
    container_source = '/tessera/src' if canonical else '/work/src'
    container_extensions = '/ext' if canonical else str(extensions)
    if canonical:
        env.update(NATIVE_CONTAINER_SRC=container_source, NATIVE_CONTAINER_EXT=container_extensions)
    subprocess.run(['bash', str(wrapper), str(checkout), str(tmp_path / 'out'),
                    '--artifact', str(artifact), '--groups', 'experts.R1024.L10'],
                   env=env, check=True, capture_output=True, text=True)
    args = argv_path.read_bytes().decode().rstrip('\0').split('\0')
    forwarded = [args[i + 1] for i, value in enumerate(args[:-1]) if value == '-e']
    assert args[0] == 'create'
    assert 'TESSERA_ROUTED_PIECE_MAJOR=' + selection in forwarded
    assert str(source) + ':' + container_source + ':ro' in args
    assert str(extensions) + ':' + container_extensions in args
    assert 'TORCH_EXTENSIONS_DIR=' + container_extensions in forwarded
    assert 'PYTHONPATH=' + container_source + ':/work/tests' in forwarded
    if canonical:
        assert str(checkout / 'pyproject.toml') + ':/tessera/pyproject.toml:ro' in args


@pytest.mark.parametrize('phase', ['numeric', 'timing', 'repeatability'])
def test_direct_pm_requires_qualification_of_legacy_container_limits(tmp_path, phase):
    wrapper = Path(__file__).resolve().parents[1] / 'experiments/t8r_speed/bench_t8r.sh'
    checkout, source, extensions, argv_path, env = wrapper_environment(tmp_path)
    artifact = tmp_path / 'artifact'; artifact.mkdir()
    (artifact / 'config.json').write_text('{}')
    extensions.mkdir()
    timeout = Path(env['PATH'].split(os.pathsep)[0]) / 'timeout'
    timeout.write_text('#!/bin/bash\nprintf "%s\\0" "$@" > "$TIMEOUT_ARGV_PATH"\nshift 3\nexec "$@"\n')
    timeout.chmod(0o755)
    env['TIMEOUT_ARGV_PATH'] = str(tmp_path / 'timeout-argv')
    env.update(BENCH_DIRECT_VLLM='1', BENCH_OWNER_TOKEN='e' * 32,
               BENCH_FIXTURE_RUNNER_SP=env['TEST_RUNNER_SP'],
               NATIVE_CONTAINER_SRC='/tessera/src',
               NATIVE_CONTAINER_EXT='/ext')
    result = subprocess.run(['bash', str(wrapper), str(checkout), str(tmp_path / 'out'),
                    '--artifact', str(artifact), '--comparison-protocol', '/owned/protocol.json',
                    '--comparison-phase', phase], env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert 'BENCH_DIRECT_VLLM=1' in result.stderr and 'containment' in result.stderr
    assert not argv_path.exists(), 'unqualified legacy limits must not create a container'
    assert not (tmp_path / 'out').exists(), 'refusal must precede output staging'
    assert not Path(env['TIMEOUT_ARGV_PATH']).exists()



@pytest.mark.parametrize("key,on,library", [
    ("TESSERA_ROUTED_FUSED_MMA8_GATE_UP_B_PREFETCH", "1", "e4m3mma"),
    ("TESSERA_ROUTED_FUSED_MMA8_A_RING", "1", "e4m3mma"),
    ("TESSERA_ROUTED_FUSED_VALUE_A_PREFETCH", "4", "value"),
    ("TESSERA_ROUTED_FUSED_FP4_A_PREFETCH", "4", "e2m1"),
    ("TESSERA_ROUTED_FUSED_FP4_CROSS_M", "1", "e2m1"),
    ("TESSERA_ROUTED_FUSED_PAIRED_K32", "1", "e4m3mma")])
@pytest.mark.parametrize('kind', ['build', 'benchmark'])
@pytest.mark.parametrize('selection', [None, '', '0', 'on', 'bad'],
                         ids=['unset', 'empty', 'off', 'on', 'invalid'])
def test_native_build_choice_wrapper_preserves_declared_value(tmp_path, kind, selection, key, on, library):
    """Real shell paths preserve strict Python choice; only Docker/image are inert."""
    if selection == "on":
        selection = on
    root = Path(__file__).resolve().parents[1]
    checkout, source, extensions, argv_path, env = wrapper_environment(tmp_path)
    env.pop(key, None)
    if selection is not None:
        env[key] = selection
    if kind == 'build':
        wrapper = root / 'experiments/t8r_speed/build_ext.sh'
        command = ['bash', str(wrapper), str(checkout), str(extensions), library]
    else:
        wrapper = root / 'experiments/t8r_speed/bench_t8r.sh'
        artifact = tmp_path / 'artifact'; artifact.mkdir()
        (artifact / 'config.json').write_text('{}')
        extensions.mkdir()
        command = ['bash', str(wrapper), str(checkout), str(tmp_path / 'out'),
                   '--artifact', str(artifact), '--groups', 'experts.R1024.L10']
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    args = argv_path.read_bytes().decode().rstrip('\0').split('\0')
    forwarded = [args[i + 1] for i, arg in enumerate(args[:-1]) if arg == '-e']
    choices = [value for value in forwarded if value.startswith(key + '=')]
    if selection is None:
        assert choices == ([key + '=0'] if kind == 'build' else [])
    else:
        assert choices == [key + '=' + selection]


@pytest.mark.parametrize('extra', [
    ['--paired-k32-numerics'],
    ['--paired-k32-numerics', '--comparison-protocol', '/owned/protocol.json'],
    [],
])
def test_direct_paired_numeric_refuses_unqualified_container_limits(tmp_path, extra):
    """Every closed direct variant refuses before any output staging."""
    wrapper = Path(__file__).resolve().parents[1] / 'experiments/t8r_speed/bench_t8r.sh'
    checkout, source, extensions, argv_path, env = wrapper_environment(tmp_path)
    artifact = tmp_path / 'artifact'; artifact.mkdir()
    (artifact / 'config.json').write_text('{}')
    extensions.mkdir()
    fixture_sp = tmp_path / 'qualified-fixture-runner'; fixture_sp.mkdir()
    for package in ('pytest', '_pytest', 'pluggy', 'iniconfig', 'packaging'):
        (fixture_sp / package).mkdir()
    (fixture_sp / 'py.py').write_text('')
    timeout = Path(env['PATH'].split(os.pathsep)[0]) / 'timeout'
    timeout.write_text('#!/bin/bash\nprintf "%s\\0" "$@" > "$TIMEOUT_ARGV_PATH"\nshift 3\nexec "$@"\n')
    timeout.chmod(0o755)
    env['TIMEOUT_ARGV_PATH'] = str(tmp_path / 'timeout-argv')
    env.update(BENCH_DIRECT_VLLM='1', BENCH_OWNER_TOKEN='a' * 32,
               BENCH_FIXTURE_RUNNER_SP=str(fixture_sp))
    result = subprocess.run(['bash', str(wrapper), str(checkout), str(tmp_path / 'out'),
                             '--artifact', str(artifact), *extra],
                            env=env, capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    assert 'BENCH_DIRECT_VLLM=1' in result.stderr and 'containment' in result.stderr
    assert not (tmp_path / 'out').exists(), 'refusal must precede output staging'
