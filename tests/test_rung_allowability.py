"""The canonical admission home is metadata-only and fail closed on bad evidence.

Scoped performance admission is not inherited numerical or serving evidence."""
import copy
import json
import subprocess
import sys
import unittest
from tessera.rung_allowability import (
    PERFORMANT_POLICY, admit_rung, geometry_class_identity, measured_geometry_classes,
    performant_rungs, publication_scope, rung_quality, rung_speed, scope_cell_ids, validate_index, validate_table,
)

from rung_allowability_support import CHILD_ENV, fixture, fixture_v2
from rung_performant_policy_support import v3_fixture


class Admission(unittest.TestCase):
    def test_metadata_only_import(self):
        subprocess.run([sys.executable,"-c","import sys; import tessera.rung_allowability; assert 'torch' not in sys.modules; assert not any(k.startswith('tessera.serving') for k in sys.modules)"],check=True,env=CHILD_ENV)

    def test_valid_and_allowed(self):
        t=fixture()
        self.assertIs(validate_table(t),t)
        self.assertEqual(admit_rung(t,format=t['format'],kernel_build_id='build',rung=768)['status'],'allow')

    def test_missing_scope_and_build_wait(self):
        for table, kwargs in [(None,{}),(fixture(),{'kernel_build_id':'other'}),(fixture(),{'scope':{'grid_step_q256':2}}),(fixture(),{'rung':770})]:
            args=dict(format='TESSERA_E4M3_K1',kernel_build_id='build',rung=768); args.update(kwargs)
            self.assertEqual(admit_rung(table,**args)['status'],'wait')

    def test_pending_wait_not_numeric(self):
        t=fixture(); t['table_status']='partial'; r=t['rungs'][0]; r['measurement_status']='pending'; r['supported']=None; r['measurements']=[]; r['quality']={}
        self.assertEqual(admit_rung(t,format=t['format'],kernel_build_id='build',rung=768)['status'],'wait')

    def test_anomaly_hold_separate(self):
        t=fixture(); t["rungs"][0]["anomaly_flags"]=["quality_unexplained"]; t["rungs"][0]["quality"]["anomaly_flags"]=["quality_unexplained"]
        self.assertEqual(admit_rung(t,format=t['format'],kernel_build_id='build',rung=768)['status'],'hold')

    def test_observations_do_not_exclude(self):
        t=fixture(); t['rungs'][0]['observations']=[{'issue':689,'missing_census':True},{'issue':690,'slowdown_ratio':2}]
        self.assertEqual(admit_rung(t,format=t['format'],kernel_build_id='build',rung=768)['status'],'allow')

    def test_supported_failed_vocab(self):
        for status in ('unsupported','failed'):
            t=fixture(); r=t['rungs'][0]; r['measurement_status']=status; r['supported']=False; r['measurements']=[]; r['quality']={}
            self.assertEqual(admit_rung(t,format=t['format'],kernel_build_id='build',rung=768)['status'],status)

    def test_adjacent_higher_dominance(self):
        t=fixture(); r=t['rungs'][0]; r['excluded']=True; r['dominating_rung']=769
        r['dominance_evidence']=[{'cell_id':'dense:o:M1','lower_time_us':10,'higher_time_us':9,'comparison_id':'paired'}]
        self.assertEqual(admit_rung(t,format=t['format'],kernel_build_id='build',rung=768)['status'],'excluded')
        for mutate in [lambda x:x['rungs'][0].update(dominating_rung=770),lambda x:x['rungs'][1]['measurements'][0]['evidence'].update(comparison_id='other'),lambda x:x['rungs'][1]['measurements'][0].update(kernel_time_us=11),lambda x:x['rungs'][1].update(anomaly_flags=['bad'])]:
            bad=copy.deepcopy(t); mutate(bad)
            with self.assertRaises(ValueError): validate_table(bad)

    def test_invalid_numeric_coverage_quality_geometry(self):
        mutations=[lambda t:t['rungs'].pop(),lambda t:t['rungs'].append(copy.deepcopy(t['rungs'][0])),lambda t:t['rungs'][0]['measurements'][0].update(kernel_time_us=float('nan')),lambda t:t['rungs'][0]['measurements'][0].update(kernel_time_us=0),lambda t:t['rungs'][0].update(measurements=[]),lambda t:t['rungs'][0]['quality'].update(device='cuda'),lambda t:t['rungs'][0]['measurements'][0]['geometry'].update(register_pressure=None),lambda t:t['rungs'][0]['measurements'][0].update(measurement_build_id='other')]
        for mutate in mutations:
            bad=fixture(); mutate(bad)
            with self.assertRaises(ValueError):validate_table(bad)

    def test_index_current_and_safe_paths(self):
        index={'schema':'fleet.rung_allowability.index.v1','formats':{'TESSERA_E4M3_K1':{'kernel_builds':{'build':{'current_version':1,'versions':{'1':{'path':'TESSERA_E4M3_K1/build/v0001.json','table_schema':'fleet.rung_allowability.v1','table_status':'partial'}}}}}}}
        self.assertIs(validate_index(index),index)
        for path in ('../escape','/absolute','a/../b','a\\b','a//b','a/./b'):
            bad=copy.deepcopy(index); bad['formats']['TESSERA_E4M3_K1']['kernel_builds']['build']['versions']['1']['path']=path
            with self.assertRaises(ValueError):validate_index(bad)
        bad=copy.deepcopy(index);bad['formats']['TESSERA_E4M3_K1']['kernel_builds']['build']['current_version']=2
        with self.assertRaises(ValueError):validate_index(bad)

    def test_generated_timestamp_required_and_valid(self):
        for value in (None,"not-a-time","2026-10-06","2026-02-30T03:00:00Z","2026-10-06T03:00:00"):
            t=fixture()
            if value is None:t.pop('generated_at')
            else:t['generated_at']=value
            with self.assertRaises(ValueError):validate_table(t)

    def test_dominating_key_required_even_when_not_excluded(self):
        t=fixture();t['rungs'][0].pop('dominating_rung')
        with self.assertRaises(ValueError):validate_table(t)

    def test_pending_cell_required_structural_fields(self):
        t=fixture();t['table_status']='partial';r=t['rungs'][0]
        r.update(measurement_status='pending',supported=None,quality={})
        m=r['measurements'][0]
        m.update(measurement_status='pending',kernel_time_us=None,kernel_path=None,geometry=None,evidence={})
        self.assertIs(validate_table(t),t)
        self.assertEqual(admit_rung(t,format=t['format'],kernel_build_id='build',rung=768)['status'],'wait')
        for field in ('measurement_status','kernel_time_us','kernel_path','geometry','evidence'):
            bad=copy.deepcopy(t);bad['rungs'][0]['measurements'][0].pop(field)
            with self.assertRaises(ValueError):validate_table(bad)

    def test_reader_full_roster_pending_and_unlisted_wait(self):
        t=fixture();t['scope'].update(rung_min=896,rung_max=898);t['table_status']='partial'
        t['rungs'][0]['rung']=896;t['rungs'][1]['rung']=897
        pending=copy.deepcopy(t['rungs'][0]);pending.update(rung=898,measurement_status='pending',supported=None,measurements=[],quality={})
        t['rungs'].append(pending)
        validate_table(t)
        for q in (898,899):self.assertEqual(admit_rung(t,format=t['format'],kernel_build_id='build',rung=q)['status'],'wait')


    def test_boundary_overlap_uses_real_paired_witnesses(self):
        t=fixture();low,high=t['rungs']
        low.update(excluded=True,dominating_rung=769)
        a=copy.deepcopy(low['measurements'][0]);b=copy.deepcopy(high['measurements'][0])
        high['measurements'][0]['evidence']['comparison_id']='next-quantum'
        low['dominance_evidence']=[{'cell_id':a['cell_id'],'lower_time_us':a['kernel_time_us'],'higher_time_us':b['kernel_time_us'],'comparison_id':'paired','lower_measurement':a,'higher_measurement':b}]
        self.assertEqual(admit_rung(t,format=t['format'],kernel_build_id='build',rung=768)['status'],'excluded')
        for field,value in [('measurement_build_id','different'),('shape_id','wrong'),('kernel_time_us',float('inf'))]:
            bad=copy.deepcopy(t);bad['rungs'][0]['dominance_evidence'][0]['higher_measurement'][field]=value
            with self.assertRaises(ValueError):validate_table(bad)


    def test_empty_measured_geometry_is_missing_not_admitted(self):
        for field in ("alignment","decode_width"):
            t=fixture();t["rungs"][0]["measurements"][0]["geometry"][field]={}
            with self.assertRaises(ValueError):validate_table(t)

    def test_quality_flags_must_match_row_flags(self):
        t=fixture();t['rungs'][0]['quality']['anomaly_flags']=['unexplained_quality']
        with self.assertRaises(ValueError):validate_table(t)

    def test_aggregate_must_match_paired_passes(self):
        t=fixture();t['rungs'][0]['measurements'][0]['kernel_time_us']=9.0
        t['rungs'][0]['measurements'][0]['pass_times_us']=[10.0,10.0]
        with self.assertRaises(ValueError):validate_table(t)



class GeometryHarvestIsolation(unittest.TestCase):
    def test_class_imports_restore_the_runtime_and_import_path(self):
        import importlib.util
        from pathlib import Path
        if importlib.util.find_spec('torch') is None:
            self.skipTest('torch is required by experiments/t8r_speed/bench_rates.py')
        code = r"""
import os, sys, types
sys.path.insert(0, sys.argv[1])
from test_rung_allowability import GeometryHarvest
if sys.argv[2] == 'existing':
    sys.modules['vllm'] = types.ModuleType('vllm')
    sys.modules['vllm.config'] = types.ModuleType('vllm.config')
def runtime_modules():
    return {name: module for name, module in sys.modules.items()
            if name == 'vllm' or name.startswith('vllm.')}
before = runtime_modules()
path_before = list(sys.path)
mode_before = os.environ.get('TESSERA_SERVE_MODE')
class ExplosiveModule(types.ModuleType):
    def __getattr__(self, name):
        raise AssertionError(f'unexpected module attribute lookup: {name}')
opaque = object()
try:
    GeometryHarvest.setUpClass()
    sys.modules['vllm.explosive'] = ExplosiveModule('vllm.explosive')
    sys.modules['vllm.opaque'] = opaque
    GeometryHarvest('test_bf16_true_step_and_wide_boundaries').debug()
finally:
    GeometryHarvest.doClassCleanups()
assert not GeometryHarvest.tearDown_exceptions, GeometryHarvest.tearDown_exceptions
after = runtime_modules()
assert after.get('vllm.opaque') is opaque, 'unknown runtime entry removed'
assert all(after.get(name) is module for name, module in before.items()), 'existing vLLM modules changed'
assert {name: module for name, module in after.items()
        if isinstance(module, types.ModuleType) and module.__dict__.get('__file__') is None} == {
        name: module for name, module in before.items()
        if isinstance(module, types.ModuleType) and module.__dict__.get('__file__') is None}, 'benchmark vLLM stubs leaked'
assert sys.path == path_before, 'benchmark import path leaked'
assert os.environ.get('TESSERA_SERVE_MODE') == mode_before, 'benchmark serve mode leaked'
"""
        tests = str(Path(__file__).resolve().parent)
        for runtime in ('absent', 'existing'):
            with self.subTest(runtime=runtime):
                result = subprocess.run([sys.executable, '-c', code, tests, runtime],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class GeometryHarvest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import importlib.util
        if importlib.util.find_spec('torch') is None:
            # bench_rates imports torch at module level; the hosted bytes-only run has none.
            raise unittest.SkipTest('torch is required by experiments/t8r_speed/bench_rates.py')
        import os
        import types
        from pathlib import Path
        before = {name: module for name, module in sys.modules.items()
                  if name == 'vllm' or name.startswith('vllm.')}
        path_before = list(sys.path)
        mode_before = os.environ.get('TESSERA_SERVE_MODE')

        def restore_import_state():
            # bench_rates imports bench_t8r, which installs stubs without vLLM.
            # Keep real runtime imports: Torch registration cannot be undone.
            for name, module in tuple(sys.modules.items()):
                if ((name == 'vllm' or name.startswith('vllm.')) and name not in before
                        and isinstance(module, types.ModuleType)):
                    if module.__dict__.get('__file__') is None:
                        del sys.modules[name]
            sys.modules.update(before)
            sys.path[:] = path_before
            if mode_before is None:
                os.environ.pop('TESSERA_SERVE_MODE', None)
            else:
                os.environ['TESSERA_SERVE_MODE'] = mode_before

        cls.addClassCleanup(restore_import_state)
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'/'t8r_speed'))
        import bench_rates, rung_allowability_table
        cls.rates,cls.harvest=bench_rates,rung_allowability_table

    def test_job_identity_reads_pb_action_only_before_the_meta_schema_boundary(self):
        meta_v2 = {'meta_schema': self.harvest.META_V2, 'flux_job_id': 'fJOB', 'pb_action': 'ignored'}
        self.assertEqual(self.harvest.job_identity(meta_v2), 'fJOB')
        self.assertIsNone(self.harvest.job_identity({'meta_schema': self.harvest.META_V2, 'pb_action': 'old'}))
        self.assertEqual(self.harvest.job_identity({'pb_action': 'historical-action'}), 'historical-action')
        self.assertIsNone(self.harvest.job_identity({'flux_job_id': 'fJOB'}))
        with self.assertRaises(ValueError):
            self.harvest.job_identity({'meta_schema': 'tessera.geometry_meta.v3', 'flux_job_id': 'fJOB'})

    def test_increment_reader_findings_preserve_correctness_holds(self):
        import importlib.util
        if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("jsonschema") is None:
            self.fail("jsonschema is missing in this venv. Install it before running this test. The pool venv runs this test with CPU torch. PB x86 CPU actions also run it. Hosted pure has no torch and never covers it.")
        import tempfile
        from pathlib import Path
        from rung_performant_policy_support import v3_fixture
        table = v3_fixture()
        table['evidence'] = {}
        table['kernel_build']['metadata'] = {'observed_signature': {'kernel_sha': 'reader-source'}}
        table['rungs'][1]['anomaly_flags'] = ['prior_hold']
        table['rungs'][1]['quality']['anomaly_flags'] = ['prior_hold']
        prior = {'kind': 'reader_correctness_finding', 'blocking': True, 'finding': {'anomaly_flag': 'prior_hold'}}
        table['rungs'][1]['observations'].append(prior)
        finding = {'format': table['format'], 'kernel_sha': 'reader-source', 'anomaly_flag': 'reader_wrong'}
        findings = [finding, dict(finding, kernel_sha='other-source', anomaly_flag='other_source'),
                    dict(finding, format='TESSERA_BF16_K1', anomaly_flag='other_family')]
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'input.json').write_text(json.dumps(table))
            (root / 'findings.json').write_text(json.dumps(findings))
            command = [sys.executable, str(repo / 'experiments/t8r_speed/rung_allowability_table.py'),
                       '--input-table', str(root / 'input.json'), '--reader-findings', str(root / 'findings.json'),
                       '--root', str(root), '--out', str(root / 'out'), '--version', '2',
                       '--schema', str(repo / 'docs/schema/allowable-rung-table.v3.schema.json'),
                       '--index-schema', str(repo / 'docs/schema/index.v2.schema.json')]
            result = subprocess.run(command, capture_output=True, text=True, env=CHILD_ENV)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            actual = json.loads((root / 'out/table.json').read_text())
        decision = admit_rung(actual, format=table['format'], kernel_build_id='build', rung=768, cell_ids=['dense:o:M1'])
        self.assertEqual(decision['status'], 'hold')
        self.assertEqual(actual['rungs'][0]['anomaly_flags'], ['reader_wrong'])
        self.assertEqual(actual['rungs'][1]['anomaly_flags'], ['prior_hold', 'reader_wrong'])
        self.assertIn(prior, actual['rungs'][1]['observations'])
        for row in actual['rungs']:
            self.assertEqual(row['quality']['anomaly_flags'], row['anomaly_flags'])
            self.assertIn({'kind': 'reader_correctness_finding', 'blocking': True, 'exclusion_basis': False,
                           'finding': finding}, row['observations'])

    def test_bf16_true_step_and_wide_boundaries(self):
        for q in (256,257,2048,2049,3584,3585,3840,3841,4095,4096):
            rate,fraction=self.rates.parse_case(f'q{q}','value')
            self.assertEqual(self.rates.q256_of(rate,fraction),q)
        for q in (255,4097):
            with self.assertRaises(ValueError):self.rates.parse_case(f'q{q}','value')
        with self.assertRaises(ValueError):self.rates.parse_case('q2049','e4m3')

    def test_bf16_projection_uses_actual_recipe_width_and_finite_table(self):
        import torch
        from tessera import routed_fused
        for q,width in ((3584,14),(3585,15),(3840,15),(3841,16),(4096,16)):
            rate,fraction=self.rates.parse_case(f'q{q}','value')
            p=self.rates.build_projection(routed_fused,1,512,256,rate,
                round(256*(fraction or 0)),41,torch.device('cpu'),False,bf16_table=True)
            self.assertEqual(p['window_bits'],width)
            self.assertEqual(p['table'].numel(),1<<width)
            self.assertTrue(bool(torch.isfinite(p['table'].view(torch.bfloat16)).all()))
            self.assertTrue(bool(((p['init']>=0)&(p['init']<(1<<width))).all()))

    def test_index_merge_preserves_t8_and_immutable_versions(self):
        index={'schema':'fleet.rung_allowability.index.v1','formats':{
            'TESSERA_E4M3_K1':{'kernel_builds':{'existing':{
                'current_version':9,'versions':{'9':{'path':'TESSERA_E4M3_K1/existing/v0009.json',
                'table_schema':'fleet.rung_allowability.v1','table_status':'complete'}}}}}}}
        before=copy.deepcopy(index['formats']['TESSERA_E4M3_K1'])
        table={'schema':'fleet.rung_allowability.v1','table_status':'partial'}
        self.harvest.merge_index(index,'TESSERA_BF16_K1','value',1,'TESSERA_BF16_K1/value/v0001.json',table)
        self.assertEqual(index['formats']['TESSERA_E4M3_K1'],before)
        with self.assertRaises(ValueError):
            self.harvest.merge_index(index,'TESSERA_BF16_K1','value',1,'TESSERA_BF16_K1/value/changed.json',table)

    def test_select_identical_published_version_preserves_history(self):
        index={'schema':'fleet.rung_allowability.index.v1','formats':{'TESSERA_E4M3_K1':{'kernel_builds':{'old':{'current_version':9,'versions':{'9':{'path':'TESSERA_E4M3_K1/old/v0009.json','table_schema':'fleet.rung_allowability.v1','table_status':'complete'}}}}}}}
        prior=copy.deepcopy(index['formats']['TESSERA_E4M3_K1'])
        table={'schema':'fleet.rung_allowability.v2','table_status':'partial'}
        args=(index,'TESSERA_BF16_K1','value',2,'TESSERA_BF16_K1/value/v0002.json',table)
        self.harvest.merge_index(*args)
        self.harvest.merge_index(*args)
        self.assertEqual(index['formats']['TESSERA_E4M3_K1'],prior)
        with self.assertRaises(ValueError):
            self.harvest.merge_index(index,'TESSERA_BF16_K1','value',2,'TESSERA_BF16_K1/value/changed.json',table)


    def test_activation_uses_staged_candidate_and_keeps_immutable_history(self):
        import tempfile,hashlib
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);published=root/'tables';published.mkdir()
            versions={}
            hashes={}
            for version in (1,2,3):
                t=fixture();t['table_version']=version
                relative=f'TESSERA_E4M3_K1/build/v{version:04d}.json'
                path=published/relative;path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(t));hashes[relative]=hashlib.sha256(path.read_bytes()).hexdigest()
                versions[str(version)]={'path':relative,'table_schema':t['schema'],'table_status':t['table_status']}
            current={'schema':'fleet.rung_allowability.index.v1','formats':{'TESSERA_E4M3_K1':{'kernel_builds':{'build':{'current_version':1,'versions':{k:versions[k] for k in ('1','3')}}}}}}
            candidate=copy.deepcopy(current);candidate['schema']='fleet.rung_allowability.index.v2'
            candidate['formats']['TESSERA_E4M3_K1']['kernel_builds']['build']={'current_version':2,'versions':{k:versions[k] for k in ('1','2')}}
            (published/'index.json').write_text(json.dumps(current));(published/'index.v2-candidate.json').write_text(json.dumps(candidate))
            script=Path(__file__).resolve().parents[1]/'experiments'/'t8r_speed'/'rung_allowability_table.py'
            command=[sys.executable,str(script),'--activate-index','--publish-root',str(published),
                     '--root',str(root/'must-not-reharvest'),'--schema',str(root/'unused-schema'),
                     '--index-schema',str(root/'unused-index-schema'),'--out',str(root/'report'),
                     '--version','2','--format','TESSERA_E4M3_K1']
            result=subprocess.run(command,capture_output=True,text=True,env=CHILD_ENV)
            self.assertEqual(result.returncode,0,result.stderr+result.stdout)
            selected=json.loads((published/'index.json').read_text())['formats']['TESSERA_E4M3_K1']['kernel_builds']['build']
            self.assertEqual(selected['current_version'],2)
            self.assertEqual(set(selected['versions']),{'1','2','3'})
            self.assertEqual(json.loads((published/'index.v1-history.json').read_text()),current)
            self.assertEqual(subprocess.run(command,capture_output=True,text=True,env=CHILD_ENV).returncode,0)
            for relative,digest in hashes.items():self.assertEqual(hashlib.sha256((published/relative).read_bytes()).hexdigest(),digest)





class BodyAwareGrammar(unittest.TestCase):
    def test_empty_required_native_input_planes_refuse(self):
        for name in ('select','label','nibbles'):
            t=fixture_v2('tcq','native_tcq');a=t['rungs'][0]['measurements'][0]['geometry']['alignment']
            a['plane_shapes'][name]=[0];a['plane_bytes'][name]=0
            with self.assertRaises(ValueError):validate_table(t)

    def test_nonempty_point_for_zero_width_field_refuses(self):
        t=fixture_v2('tcq','native_tcq');g=t['rungs'][0]['measurements'][0]['geometry']
        g['decode_width']['run_widths']=[1]
        g['alignment']['plane_shapes']['code_nibbles']=[4];g['alignment']['plane_bytes']['code_nibbles']=4
        with self.assertRaises(ValueError):validate_table(t)


    def test_quality_scope_missing_or_wrong_family_refuses(self):
        for change in ('missing','family','grid','arity','recipe'):
            t=fixture_v2('tcq','native_tcq');s=t['rungs'][0]['quality']['scope']
            if change=='missing':t['rungs'][0]['quality'].pop('scope')
            elif change=='family':s['format']='TESSERA_BF16_K1'
            elif change=='grid':s['grid']='BF16'
            elif change=='arity':s['arity']=1
            else:s['recipe']['body']='window'
            with self.assertRaises(ValueError):validate_table(t)


    def test_native_plane_census_missing_real_input_refuses(self):
        for name in ('select','label','point','nibbles','lut_bytes','label_lut','code_nibbles'):
            t=fixture_v2('tcq','native_tcq');a=t['rungs'][0]['measurements'][0]['geometry']['alignment']
            for field in ('plane_shapes','plane_bytes','plane_element_bytes'):a[field].pop(name)
            with self.assertRaises(ValueError):validate_table(t)

    def test_native_plane_byte_count_matches_actual_tensor_width(self):
        t=fixture_v2('tcq','native_tcq')
        t['rungs'][0]['measurements'][0]['geometry']['alignment']['plane_bytes']['label_lut']+=1
        with self.assertRaises(ValueError):validate_table(t)


    def test_actual_zero_width_point_has_zero_bytes_not_a_placeholder(self):
        t=fixture_v2('tcq','native_tcq');row=t['rungs'][0];row['rung']=128
        t['scope'].update(rung_min=128,rung_max=128)
        cell=row['measurements'][0];key=t['scope']['required_cells'][0]
        cell.update(cell_id='routed:gate_up:M1',kernel_kind='routed',shape_id='gate_up')
        key.update(cell_id='routed:gate_up:M1',kernel_kind='routed',shape_id='gate_up')
        g=cell['geometry'];g['decode_width']['run_widths']=[1]
        g['alignment']['plane_shapes']['point']=[0];g['alignment']['plane_bytes']['point']=0
        g['alignment']['plane_shapes']['code_nibbles']=[4];g['alignment']['plane_bytes']['code_nibbles']=4
        row['quality']['scope'].update(rung=128,kernel_kinds=['routed'])
        validate_table(t)
        g['alignment']['plane_bytes']['point']=1
        with self.assertRaises(ValueError):validate_table(t)


    def test_valid_native_tcq_and_explicit_v1_history(self):
        t=fixture_v2('tcq','native_tcq')
        self.assertIs(validate_table(t),t)
        self.assertEqual(admit_rung(t,format=t['format'],kernel_build_id='build',rung=896)['status'],'allow')
        legacy=fixture();self.assertIs(validate_table(legacy),legacy)

    def test_window_zero_remains_invalid_in_both_versions(self):
        for t in (fixture(),fixture_v2()):
            t['rungs'][0]['measurements'][0]['geometry']['decode_width']['window_bits']=0
            with self.assertRaises(ValueError):validate_table(t)

    def test_unknown_missing_body_or_owner_refuses(self):
        for field,value in (('body_kind','unknown'),('body_kind',None),('decoder_owner',None),('word_ring',{})):
            t=fixture_v2('tcq','native_tcq');g=t['rungs'][0]['measurements'][0]['geometry']
            if value is None:g.pop(field)
            else:g[field]=value
            with self.assertRaises(ValueError):validate_table(t)

    def test_native_tcq_scope_and_history_are_real_facts(self):
        for mutate in (lambda g:g.update(execution_scope='raw_packed_window'),
                       lambda g:g['decode_width'].update(window_bits=14),
                       lambda g:g['decode_width'].update(history_lookup_bits=6),
                       lambda g:g['decode_width'].update(label_lut_entries=64),
                       lambda g:g['alignment'].update(slot_words=8)):
            t=fixture_v2('tcq','native_tcq');mutate(t['rungs'][0]['measurements'][0]['geometry'])
            with self.assertRaises(ValueError):validate_table(t)

    def test_v2_witness_preserves_scope_and_finite_paired_mean(self):
        t=fixture_v2();low,high=t['rungs'];low.update(excluded=True,dominating_rung=769)
        a=copy.deepcopy(low['measurements'][0]);b=copy.deepcopy(high['measurements'][0])
        low['dominance_evidence']=[{'cell_id':a['cell_id'],'lower_time_us':a['kernel_time_us'],
            'higher_time_us':b['kernel_time_us'],'comparison_id':'paired','lower_measurement':a,'higher_measurement':b}]
        validate_table(t)
        for mutate in (lambda w:w['geometry'].update(body_kind='tcq'),
                       lambda w:w['geometry'].update(execution_scope='native_tcq_decode_gemm'),
                       lambda w:w.update(kernel_time_us=float('nan')),
                       lambda w:w.update(pass_times_us=[8,8])):
            bad=copy.deepcopy(t);mutate(bad['rungs'][0]['dominance_evidence'][0]['higher_measurement'])
            with self.assertRaises(ValueError):validate_table(bad)



if __name__=='__main__': unittest.main()


def _rd_widths(q):
    """The run widths a k-step rung q256 mixes: one whole rate, or the two that bracket it."""
    low, remainder = divmod(q, 256)
    return [low, low + 1] if remainder else [low]


def _rd_geometry(rates):
    """Actual register-direct facts (eng-regdirect-build stage 1): fragment-order units of
    R words x 32 lanes, a register prefetch ring, the 16 KiB E4M3 table in shared memory."""
    from tessera.fragment_rates import history_lanes
    return {"bits_per_256_weight_tile": {"numerator": 256 * rates[0], "denominator": 1},
            "alignment": {"kind": "fragment_order", "owner": "tessera.fragment_wire", "lanes": 32,
                          "history_lanes": [history_lanes(r) for r in rates],
                          "unit_words": [32 * r for r in rates], "slot_words": None},
            "shared_memory": {"kind": "used", "requested_bytes": 16384, "available_bytes": 101376, "fits": True},
            "register_pressure": {"compiler": "cuda_ptxas", "REG": 128, "STACK": 0, "LOCAL": 0, "SHARED": 0},
            "decode_width": {"window_bits": 14, "value_bits": 8, "run_widths": list(rates), "word_stages": None,
                             "kstep_columns": 32, "prefetch_depth": 4, "superblock_routes": 8, "k_parts": 3},
            "body_kind": "window", "decoder_kind": "register_direct", "decoder_owner": "tessera.regdirect_routed",
            "execution_scope": "register_direct_fragment",
            "word_ring": {"kind": "register", "owner": "tessera.regdirect_routed"},
            "recipe": {"body": "window", "span": 1, "plane": "channel", "window_bits": 14, "seed": 0,
                       "sigma": None, "channel_sigma": 1.0}}


def fixture_register_direct(steps=None, rungs=(768, 770), shapes=("gate_up",)):
    """A v2 table for the register-direct kernel; ``steps`` is the per-shape q256 grid."""
    build = {"id": "regdirect-sm_121", "source_commit": "abc", "library_variant": "regdirect",
             "architecture": "sm_121", "activation_contract": "fp8", "metadata": {"serving_qualified": False}}
    cells = [{"cell_id": f"routed:{s}:M1", "kernel_kind": "routed", "shape_id": s, "M": 1} for s in shapes]
    dims = {"gate_up": (1024, 4096), "down": (4096, 1024)}
    scope = {"rung_min": rungs[0], "rung_max": rungs[-1], "grid_step_q256": rungs[1] - rungs[0],
             "grid_owner": "tessera.grammar k-step quota", "required_cells": cells}
    scope["shapes"] = [{"shape_id": s, "kernel_kind": "routed", "rows": dims[s][0], "columns": dims[s][1]} for s in shapes]
    if steps is not None:
        scope["grid_steps_q256"] = steps
    rows = []
    for q in range(rungs[0], rungs[-1] + 1, rungs[1] - rungs[0]):
        evidence = {"comparison_id": "paired", "paired_seed_contract": "same", "timing_statistic": "F/R", "timer": "graph"}
        measured = []
        for cell in cells:
            step = (steps or {}).get(cell["shape_id"], scope["grid_step_q256"])
            if (q - rungs[0]) % step:
                continue
            measured.append({**cell, "measurement_status": "measured", "kernel_time_us": 100.0 + q - rungs[0],
                             "kernel_path": "rd_decode<0, false>", "geometry": _rd_geometry(_rd_widths(q)),
                             "evidence": dict(evidence, rows=dims[cell["shape_id"]][0], columns=dims[cell["shape_id"]][1]),
                             "pass_times_us": [100.0 + q - rungs[0]] * 2,
                             "measurement_build_id": build["id"]})
        quality = {"measurement_status": "measured", "source_kind": "actual_sampled_expert_weights", "device": "cpu",
                   "anomaly_flags": [], "samples": [{"source_sha256": "actual", "source_squared_norm": 2.0,
                                                    "relative_sse": .1, "exact_bytes": 3}],
                   "scope": {"format": "TESSERA_E4M3_K1", "grid": "E4M3", "arity": 1, "rung": q,
                             "recipe": _rd_geometry([3])["recipe"], "kernel_kinds": ["routed"],
                             "owner": "tessera.export.encode_linear"}}
        rows.append({"rung": q, "measurement_status": "measured", "supported": True, "anomaly_flags": [],
                     "observations": [], "excluded": False, "dominating_rung": None, "measurements": measured,
                     "quality": quality, "dominance_evidence": [], "lineage": {}})
    return {"schema": "fleet.rung_allowability.v2", "table_version": 1, "table_status": "complete",
            "format": "TESSERA_E4M3_K1", "generated_at": "2026-10-07T08:00:00Z", "kernel_build": build,
            "scope": scope, "rungs": rows}


class RegisterDirect(unittest.TestCase):
    """dec-1007-074543-94b8: the register-direct decoder states its own geometry, a shape
    may carry its own rung step, and a build not yet serving-qualified admits nothing."""

    def test_register_direct_geometry_validates(self):
        t = fixture_register_direct()
        self.assertIs(validate_table(t), t)

    def test_register_direct_history_lanes_matches_fragment_rates(self):
        from tessera.fragment_rates import FRAGMENT_RATES, history_lanes
        # Every uniform rate in FRAGMENT_RATES and every adjacent two-rate mix validates with per-rate history_lanes.
        for r in FRAGMENT_RATES:
            q_pure = 256 * r
            rungs = (q_pure, q_pure + 2) if r + 1 in FRAGMENT_RATES else (q_pure - 2, q_pure)
            t = fixture_register_direct(rungs=rungs)
            self.assertIs(validate_table(t), t)
            for row in t["rungs"]:
                rates = _rd_widths(row["rung"])
                expected = [history_lanes(w) for w in rates]
                self.assertEqual(row["measurements"][0]["geometry"]["alignment"]["history_lanes"], expected)
        # Explicit R2 ([12]) and R2/R3 ([12, 8]) oracle checks, including v3 geometry_classes round-trip.
        t_r2 = fixture_register_direct(rungs=(512, 514))
        self.assertEqual(t_r2["rungs"][0]["measurements"][0]["geometry"]["alignment"]["history_lanes"], [12])
        self.assertEqual(t_r2["rungs"][1]["measurements"][0]["geometry"]["alignment"]["history_lanes"], [12, 8])
        self.assertIs(validate_table(t_r2), t_r2)
        from tessera import rung_allowability as ra
        t_r2_v3 = copy.deepcopy(t_r2)
        t_r2_v3["schema"] = "fleet.rung_allowability.v3"
        t_r2_v3["performant_policy"] = {"kind": "whole_bit_per_structure"}
        t_r2_v3["geometry_classes"] = ra.measured_geometry_classes(t_r2_v3)
        self.assertEqual(
            {tuple(c["observed_rungs"]): c["identity"]["alignment"]["history_lanes"] for c in t_r2_v3["geometry_classes"]},
            {(512,): [12], (514,): [12, 8]},
        )
        self.assertIs(validate_table(t_r2_v3), t_r2_v3)

        # Refuse legacy scalar 8, wrong per-rate lane widths, float/bool smuggling, unsupported rates, and wrong window.
        bad_cases = (
            ("scalar_on_r3", (768, 770), 0, "fragment lanes", lambda g: g["alignment"].update(history_lanes=8)),
            ("scalar_on_r2", (512, 514), 0, "fragment lanes", lambda g: g["alignment"].update(history_lanes=8)),
            ("stale_8_on_r2", (512, 514), 0, "fragment lanes", lambda g: g["alignment"].update(history_lanes=[8])),
            ("stale_8_8_on_r2_r3", (512, 514), 1, "fragment lanes", lambda g: g["alignment"].update(history_lanes=[8, 8])),
            ("r2_width_on_r3", (768, 770), 0, "fragment lanes", lambda g: g["alignment"].update(history_lanes=[12])),
            ("float_lane", (512, 514), 0, "fragment lanes", lambda g: g["alignment"].update(history_lanes=[12.0])),
            ("float_lanes", (768, 770), 0, "fragment lanes", lambda g: g["alignment"].update(lanes=32.0)),
            ("float_unit_words", (768, 770), 0, "fragment unit words", lambda g: g["alignment"].update(unit_words=[96.0])),
            ("wrong_len", (768, 770), 0, "fragment lanes", lambda g: g["alignment"].update(history_lanes=[8, 8])),
            ("rate_1", (768, 770), 0, "register-direct run widths", lambda g: (
                g["decode_width"].update(run_widths=[1]),
                g["alignment"].update(unit_words=[32], history_lanes=[12]),
            )),
            ("rate_6", (768, 770), 0, "register-direct run widths", lambda g: (
                g["decode_width"].update(run_widths=[6]),
                g["alignment"].update(unit_words=[192], history_lanes=[8]),
            )),
            ("window_12", (512, 514), 0, "register-direct window/value width",
             lambda g: g["decode_width"].update(window_bits=12)),
        )
        for label, rungs, row_idx, pattern, mutate in bad_cases:
            t = fixture_register_direct(rungs=rungs)
            mutate(t["rungs"][row_idx]["measurements"][0]["geometry"])
            with self.assertRaisesRegex(ValueError, pattern, msg=label):
                validate_table(t)

    def test_register_direct_refuses_a_foreign_owner_ring_or_layout(self):
        for change in ("owner", "ring", "layout", "units", "dense", "rates"):
            t = fixture_register_direct()
            m = t["rungs"][0]["measurements"][0]
            g = m["geometry"]
            if change == "owner":
                g["decoder_owner"] = "tessera.routed_fused"
            elif change == "ring":
                g["word_ring"]["kind"] = "staged"
            elif change == "layout":
                g["alignment"]["owner"] = "tessera.kernel_window_gemv.Repacked"
            elif change == "units":
                g["alignment"]["unit_words"] = [64]
            elif change == "dense":
                for cell in [m, t["scope"]["required_cells"][0]]:
                    cell.update(kernel_kind="dense")
            else:
                g["decode_width"]["run_widths"] = [3, 4, 5]
                g["alignment"]["history_lanes"] = [8, 8, 8]
                g["alignment"]["unit_words"] = [96, 128, 160]
            with self.assertRaises(ValueError, msg=change):
                validate_table(t)

    def test_a_shape_measures_only_the_rungs_on_its_own_grid(self):
        t = fixture_register_direct(steps={"down": 16}, rungs=tuple(range(768, 786, 2)), shapes=("gate_up", "down"))
        self.assertIs(validate_table(t), t)
        by_rung = {r["rung"]: {m["shape_id"] for m in r["measurements"]} for r in t["rungs"]}
        self.assertEqual(by_rung[768], {"gate_up", "down"})
        self.assertEqual(by_rung[770], {"gate_up"})
        self.assertEqual(by_rung[784], {"gate_up", "down"})

    def test_per_shape_grid_refuses_off_grid_cells_missing_cells_and_bad_steps(self):
        base = dict(steps={"down": 16}, rungs=tuple(range(768, 786, 2)), shapes=("gate_up", "down"))
        off = fixture_register_direct(**base)
        extra = copy.deepcopy(off["rungs"][0]["measurements"][1])
        off["rungs"][1]["measurements"].append(extra)                   # down at 770: not on its grid
        missing = fixture_register_direct(**base)
        missing["rungs"][0]["measurements"].pop(1)                      # down at 768: on its grid, absent
        bad_step = fixture_register_direct(**base)
        bad_step["scope"]["grid_steps_q256"]["down"] = 3                # not a multiple of the table step
        unknown = fixture_register_direct(**base)
        unknown["scope"]["grid_steps_q256"]["o_proj"] = 16              # no such shape in the scope
        v1 = fixture()
        v1["scope"]["grid_steps_q256"] = {"o": 1}                       # v1 is frozen
        for name, t in (("off", off), ("missing", missing), ("bad_step", bad_step), ("unknown", unknown), ("v1", v1)):
            with self.assertRaises(ValueError, msg=name):
                validate_table(t)

    def test_a_build_not_serving_qualified_admits_nothing(self):
        t = fixture_register_direct()
        decision = admit_rung(t, format=t["format"], kernel_build_id=t["kernel_build"]["id"], rung=768)
        self.assertEqual((decision["status"], decision["reason"]), ("wait", "kernel_not_serving_qualified"))
        t["kernel_build"]["metadata"]["serving_qualified"] = True
        self.assertEqual(admit_rung(t, format=t["format"], kernel_build_id=t["kernel_build"]["id"], rung=768)["status"], "allow")


def _without_descriptions(node):
    if isinstance(node, dict):
        return {k: _without_descriptions(v) for k, v in node.items() if k != "description"}
    if isinstance(node, list):
        return [_without_descriptions(v) for v in node]
    return node


def _dominated(t, low, high):
    """Mark rung ``low`` excluded by ``high``, with ``high`` faster in every cell it shares."""
    rows = {r["rung"]: r for r in t["rungs"]}
    for m in rows[high]["measurements"]:
        m["kernel_time_us"] = 1.0
        m["pass_times_us"] = [1.0, 1.0]
    row = rows[low]
    row.update(excluded=True, dominating_rung=high)
    row["dominance_evidence"] = [{"cell_id": m["cell_id"], "lower_time_us": m["kernel_time_us"], "higher_time_us": 1.0,
                                  "comparison_id": "paired"} for m in row["measurements"]]
    return t


class RegisterDirectReview(unittest.TestCase):
    """Review rev-1007-091801-de68 of PR 1027."""

    def test_published_schema_files_match_the_python_schemas_and_accept_register_direct(self):
        from pathlib import Path
        from tessera import rung_allowability as ra
        root = Path(__file__).resolve().parents[1] / "docs" / "schema"
        for version, schema in (("v2", ra.TABLE_SCHEMA_V2), ("v3", ra.TABLE_SCHEMA_V3)):
            published = json.loads((root / f"allowable-rung-table.{version}.schema.json").read_text())
            self.assertEqual(_without_descriptions(published), _without_descriptions(schema), version)
        published = json.loads((root / "allowable-rung-table.v2.schema.json").read_text())
        t = fixture_register_direct(steps={"down": 16}, rungs=tuple(range(768, 786, 2)), shapes=("gate_up", "down"))
        ra._structure(t, published)

    def test_unscoped_admission_waits_for_a_rung_a_declared_shape_does_not_measure(self):
        t = fixture_register_direct(steps={"down": 16}, rungs=tuple(range(768, 786, 2)), shapes=("gate_up", "down"))
        t["kernel_build"]["metadata"]["serving_qualified"] = True
        args = dict(format=t["format"], kernel_build_id=t["kernel_build"]["id"])
        self.assertEqual(admit_rung(t, rung=768, **args)["status"], "allow")
        self.assertEqual(admit_rung(t, rung=770, **args)["status"], "wait")

    def test_per_shape_dominance_needs_the_higher_rung_to_carry_every_lower_cell(self):
        base = dict(steps={"down": 16}, rungs=tuple(range(768, 786, 2)), shapes=("gate_up", "down"))
        validate_table(_dominated(fixture_register_direct(**base), 770, 772))        # same cells
        validate_table(_dominated(fixture_register_direct(**base), 782, 784))        # higher carries more
        with self.assertRaises(ValueError):                                          # higher lacks down
            validate_table(_dominated(fixture_register_direct(**base), 768, 770))


class RegisterDirectPublishedV3(unittest.TestCase):
    """Review rev-1007-091801-de68: a register-direct record validates against each published schema."""

    def test_a_register_direct_record_validates_against_the_v3_schema_file(self):
        from pathlib import Path
        from tessera import rung_allowability as ra
        t = fixture_register_direct(steps={"down": 16}, rungs=tuple(range(768, 786, 2)), shapes=("gate_up", "down"))
        t["schema"] = "fleet.rung_allowability.v3"
        t["performant_policy"] = {"kind": "whole_bit_per_structure"}
        # A producer fills the classes from its rows through the owner; the validator requires equality.
        t["geometry_classes"] = ra.measured_geometry_classes(t)
        self.assertEqual(len(t["geometry_classes"]), 4)      # pure and mixed, for each of the two shapes
        published = json.loads((Path(__file__).resolve().parents[1] / "docs" / "schema"
                                / "allowable-rung-table.v3.schema.json").read_text())
        ra._structure(t, published)
        self.assertIs(validate_table(t), t)


def decide(table, rung=768, **kwargs):
    return admit_rung(table, format=table['format'], kernel_build_id=table['kernel_build']['id'], rung=rung, **kwargs)


def approved_t4_table():
    # Ground truth read from the approved table v0003 (SHA-256 35e1f829...dad3c6).
    # The source fix must record this same scope in E2M1_K2_PERFORMANT_MENU.
    dims = {'gate_up': (1024, 4096, 0, 'SwiGLU clipped at 10'),
            'down': (4096, 1024, 2, 'route-weighted BF16 down'),
            'o_proj': (4096, 4096, 2, 'BF16 linear output'),
            'q_b': (8192, 1536, 2, 'BF16 linear output')}
    from tessera.rung_allowability import E2M1_K2_PERFORMANT_MENU
    table = fixture_v2('tcq', 'native_tcq')
    table['schema'] = 'fleet.rung_allowability.v3'
    table['performant_policy'] = dict(PERFORMANT_POLICY)
    menu = E2M1_K2_PERFORMANT_MENU
    table['scope']['required_cells'] = [
        {'cell_id': cell_id, 'kernel_kind': 'routed' if cell_id.startswith('routed') else 'dense',
         'shape_id': cell_id.split(':')[1], 'M': int(cell_id.split(':')[2][1:])}
        if not cell_id.endswith(':recorded') else
        {'cell_id': cell_id, 'kernel_kind': 'routed', 'shape_id': cell_id.split(':')[1],
         'M': int(cell_id.split(':')[2][1:]), 'routing': 'recorded'}
        for cell_id in menu['cell_ids']]
    table['scope']['shapes'] = [{'kernel_kind': 'routed' if name in ('gate_up', 'down') else 'dense',
                                 'shape_id': name, 'rows': rows, 'columns': columns, 'mode': mode}
                                for name, (rows, columns, mode, _epilogue) in dims.items()]
    table['kernel_build']['id'] = menu['kernel_build_id']
    table['kernel_build']['activation_contract'] = menu['activation_contract']
    paths = {'routed': 'tessera.kernel_a4.a4_span2_grouped_gemm', 'dense': 'tessera.kernel_a4.a4_span2_gemm'}
    base = table['rungs'][0]['measurements'][0]
    row = table['rungs'][0]
    row['measurements'] = []
    for cell in table['scope']['required_cells']:
        measurement = copy.deepcopy(base)
        rows, columns, mode, epilogue = dims[cell['shape_id']]
        routing = 'recorded' if cell['cell_id'].endswith(':recorded') else ('balanced' if cell['kernel_kind'] == 'routed' else 'none')
        measurement.update(cell_id=cell['cell_id'], kernel_kind=cell['kernel_kind'],
                           shape_id=cell['shape_id'], M=cell['M'],
                           measurement_build_id=menu['kernel_build_id'],
                           kernel_path=paths[cell['kernel_kind']])
        measurement['evidence'].update(rows=rows, columns=columns, mode=mode, routing=routing,
                                       epilogue=epilogue, input_distribution=menu['activation_contract'])
        row['measurements'].append(measurement)
    table['geometry_classes'] = measured_geometry_classes(table)
    return table


class PerformantPolicy(unittest.TestCase):
    def test_menu_is_structure_specific(self):
        self.assertEqual(performant_rungs('TESSERA_E4M3_K1', 'dense'), (768, 896, 1024))
        self.assertEqual(performant_rungs('TESSERA_BF16_K1', 'routed'), tuple(sorted((*range(256, 2049, 256), 896))))
        self.assertEqual(performant_rungs('TESSERA_BF16_K1', 'dense'), tuple(sorted((*range(256, 3585, 256), 896))))
        self.assertEqual(performant_rungs('TESSERA_E2M1_K2', 'dense'), (896,))
        self.assertEqual(performant_rungs('TESSERA_E2M1_K2', 'routed'), (896,))

    def test_diagnostic_measurement_is_not_admission(self):
        table = v3_fixture()
        self.assertEqual(decide(table, 769)['status'], 'excluded')
        speed = rung_speed(table, rung=769, cell_id='dense:o:M1')
        self.assertEqual(speed['status'], 'measured')
        self.assertFalse(speed['menu_admitted'])
        self.assertFalse(speed['numerical_qualification_inherited'])
        self.assertFalse(speed['serving_qualification_inherited'])

    def test_actual_scope_can_allow_without_fake_aggregate_measured(self):
        table = v3_fixture()
        table['scope']['required_cells'].append({'cell_id': 'dense:o:M16', 'kernel_kind': 'dense', 'shape_id': 'o', 'M': 16})
        table['table_status'] = 'partial'
        for row in table['rungs']:
            row['measurement_status'] = 'pending'
        self.assertEqual(decide(table)['status'], 'wait')
        self.assertEqual(decide(table, cell_ids=['dense:o:M1'])['status'], 'allow')
        self.assertEqual(table['rungs'][0]['measurement_status'], 'pending')
        self.assertEqual(scope_cell_ids(table, kernel_kind='dense', rows=512, columns=256, M=1), ('dense:o:M1',))
        self.assertEqual(scope_cell_ids(table, kernel_kind='routed', rows=512, columns=256, M=1), ())

    def test_missing_shape_activation_recipe_and_M_wait(self):
        table = v3_fixture()
        for kwargs in ({'cell_ids': []}, {'cell_ids': ['missing']}, {'activation_contract': 'different'}, {'recipe': {'body': 'tcq'}}):
            self.assertEqual(decide(table, **kwargs)['status'], 'wait')
        with self.assertRaises(ValueError):
            scope_cell_ids(table, kernel_kind='dense', rows=512, columns=256, M=True)

    def test_quality_sample_reversal_does_not_admit_or_exclude(self):
        table = v3_fixture()
        table['rungs'][0]['quality']['samples'][0]['relative_sse'] = 999
        table['rungs'][1]['quality']['samples'][0]['relative_sse'] = 0.00001
        self.assertEqual(decide(table)['status'], 'allow')
        self.assertEqual(decide(table, 769)['status'], 'excluded')
        derived = rung_quality(896, lower_rung=768, upper_rung=1024, lower_value=0.1, upper_value=0.05)
        self.assertEqual(derived['status'], 'derived')
        self.assertAlmostEqual(derived['value'], 0.075)

    def test_class_and_actual_shape_mismatch_refuse(self):
        for mutation in ('class', 'shape', 'payload'):
            table = v3_fixture()
            if mutation == 'class':
                table['geometry_classes'][0]['identity']['shape'] = [1024, 256]
            elif mutation == 'shape':
                table['scope']['shapes'][0]['rows'] = 1024
            else:
                table['rungs'][0]['measurements'][0]['geometry']['decode_width']['value_bits'] = 16
            with self.assertRaises(ValueError):
                validate_table(table)

    def test_pair_arity_q896_is_pure_seven(self):
        table = fixture_v2('tcq', 'native_tcq')
        measurement = table['rungs'][0]['measurements'][0]
        measurement['evidence'].update(rows=512, columns=256)
        identity = geometry_class_identity(table, 896, measurement)
        self.assertEqual((identity['kind'], identity['arity'], identity['run_widths']), ('pure', 2, [7]))

    def test_legacy_semantics_and_new_query_do_not_mix(self):
        table = fixture_v2()
        self.assertEqual(decide(table)['status'], 'allow')
        self.assertEqual(decide(table, cell_ids=['dense:o:M1'])['reason'], 'scoped_policy_requires_v3_table')


    def test_class_inheritance_does_not_set_measurement_or_admission(self):
        table = v3_fixture()
        last = copy.deepcopy(table['rungs'][1]); last['rung'] = 771
        last['quality']['scope']['rung'] = 771
        last['measurements'][0].update(kernel_time_us=8, pass_times_us=[8, 8])
        missing = copy.deepcopy(last); missing.update(rung=770, measurement_status='pending', supported=None, measurements=[], quality={})
        table['rungs'] += [missing, last]
        table['scope']['rung_max'] = 771; table['table_status'] = 'partial'
        table['geometry_classes'] = measured_geometry_classes(table)
        identity = geometry_class_identity(table, 769, table['rungs'][1]['measurements'][0])
        result = rung_speed(table, rung=770, class_identity=identity)
        self.assertEqual(result['status'], 'inherited')
        self.assertFalse(result['menu_admitted'])
        self.assertEqual(missing['measurement_status'], 'pending')
        self.assertEqual(decide(table, 770)['status'], 'excluded')
        self.assertEqual(rung_speed(table, rung=1200, class_identity=identity)['status'], 'wait')
        self.assertEqual(rung_speed(table, rung=770, cell_id='other', class_identity=identity)['status'], 'wait')

    def test_present_partial_cell_waits_before_class_reconstruction(self):
        for state in ('pending', 'failed', 'unsupported'):
            table = v3_fixture()
            row = table['rungs'][1]
            cell = row['measurements'][0]
            identity = geometry_class_identity(table, row['rung'], cell)
            row.update(measurement_status=state, supported=None)
            cell.update(measurement_status=state, kernel_time_us=None, kernel_path=None,
                        evidence={}, pass_times_us=[])
            cell['geometry']['decode_width'].pop('run_widths')
            table['table_status'] = 'partial'
            table['geometry_classes'] = measured_geometry_classes(table)
            result = rung_speed(table, rung=row['rung'], class_identity=identity)
            self.assertEqual(result['status'], 'wait' if state == 'pending' else state)
            self.assertNotIn('kernel_time_us', result)

    def test_class_donors_never_supply_held_or_refused_times(self):
        for state in ('hold', 'failed', 'unsupported', 'unsupported_support'):
            table = v3_fixture()
            donor = table['rungs'][1]
            last = copy.deepcopy(donor)
            last['rung'] = 771
            last['quality']['scope']['rung'] = 771
            last['measurements'][0].update(kernel_time_us=8, pass_times_us=[8, 8])
            missing = copy.deepcopy(last)
            missing.update(rung=770, measurement_status='pending', supported=None, measurements=[], quality={})
            table['rungs'] += [missing, last]
            table['scope']['rung_max'] = 771
            table['table_status'] = 'partial'
            if state == 'hold':
                donor['anomaly_flags'] = donor['quality']['anomaly_flags'] = ['reader_correctness']
            elif state == 'unsupported_support':
                donor.update(measurement_status='pending', supported=False)
            else:
                donor.update(measurement_status=state, supported=False)
            table['geometry_classes'] = measured_geometry_classes(table)
            identity = geometry_class_identity(table, donor['rung'], donor['measurements'][0])
            result = rung_speed(table, rung=770, class_identity=identity)
            self.assertIn(result['status'], ('hold', 'wait', 'failed', 'unsupported'))
            self.assertNotIn('kernel_time_us', result)
            self.assertNotIn('observed_range_us', result)

    def test_measured_r896_uses_its_actual_scoped_cost(self):
        table = v3_fixture()
        row = table['rungs'][1]
        table['rungs'] = [row]
        table['scope'].update(rung_min=896, rung_max=896)
        row['rung'] = row['quality']['scope']['rung'] = 896
        cell = row['measurements'][0]
        cell.update(kernel_time_us=12.5, pass_times_us=[12.5, 12.5])
        for family, value_bits in (('TESSERA_E4M3_K1', 8), ('TESSERA_BF16_K1', 16)):
            table['format'] = family
            cell['geometry']['decode_width']['value_bits'] = value_bits
            table['geometry_classes'] = measured_geometry_classes(table)
            self.assertEqual(decide(table, 896, cell_ids=[cell['cell_id']])['status'], 'allow')
            speed = rung_speed(table, rung=896, cell_id=cell['cell_id'])
            self.assertEqual(speed['status'], 'measured')
            self.assertEqual(speed['measurement']['kernel_time_us'], 12.5)
            self.assertTrue(speed['menu_admitted'])
            self.assertFalse(speed['numerical_qualification_inherited'])
            self.assertFalse(speed['serving_qualification_inherited'])
            self.assertEqual(decide(table, 896, cell_ids=['missing'])['status'], 'wait')
            self.assertEqual(decide(table, 896, recipe={'body': 'tcq'})['status'], 'wait')
        row.update(measurement_status='pending', supported=None, measurements=[], quality={})
        table['table_status'] = 'partial'
        table['geometry_classes'] = []
        self.assertEqual(decide(table, 896)['status'], 'wait')
        self.assertEqual(rung_speed(table, rung=896, cell_id=cell['cell_id'])['status'], 'wait')


class TimingPublication(unittest.TestCase):
    def test_retained_samples_publish_descriptive_uncertainty(self):
        table = v3_fixture()
        cell = table['rungs'][0]['measurements'][0]
        cell['evidence'].update(action_key='original-action', paired_seed_contract='paired seed', timer='graph')
        cell['evidence']['F'] = {'samples_ms': [0.009, 0.01, 0.011], 'median_ms': 0.01}
        cell['evidence']['R'] = {'samples_ms': [0.009, 0.01, 0.012], 'median_ms': 0.01}
        cell.update(kernel_time_us=10, pass_times_us=[10, 10])
        result = rung_speed(table, rung=768, cell_id=cell['cell_id'])
        self.assertEqual(result['value_kind'], 'measured')
        self.assertEqual(result['timing']['passes']['F']['sample_count'], 3)
        self.assertEqual(result['timing']['passes']['F']['sample_range_us'], [9, 11])
        self.assertEqual(result['timing']['confidence_interval']['status'], 'unavailable')
        self.assertEqual(result['timing']['source']['action_key'], 'original-action')

    def test_missing_samples_are_not_fake_repetitions(self):
        table = v3_fixture()
        result = rung_speed(table, rung=768, cell_id='dense:o:M1')
        self.assertEqual(result['timing']['passes']['F']['status'], 'unavailable')
        self.assertEqual(result['timing']['passes']['F']['sample_count'], 0)
        self.assertEqual(result['timing']['confidence_interval']['status'], 'unavailable')

    def assert_publication_consistent(self, table):
        """Every published rate's timing flag, admission and qualified menu tell one story."""
        scope = publication_scope(table)
        expected = {'dense': set(), 'routed': set()}
        rates = []
        for entry in scope['cells']:
            kind = entry['cell']['kernel_kind']
            for rate in entry['rates']:
                flag = rate['timing'].get('menu_admitted', False)
                allowed = rate['admission']['status'] == 'allow'
                self.assertEqual(flag, allowed, (entry['cell']['cell_id'], rate['rung'], rate['admission']))
                if allowed:
                    expected[kind].add(rate['rung'])
                    self.assertIn(rate['rung'], scope['qualified_menu'][kind])
                    self.assertEqual(rate['timing']['status'], 'measured')
                    for key in ('numerical', 'native', 'serving'):
                        self.assertIs(rate['timing'][key + '_qualification_inherited'], False)
                rates.append(rate)
        self.assertEqual(scope['qualified_menu'], {kind: sorted(rungs) for kind, rungs in expected.items()})
        return scope, rates

    def test_foreign_build_measured_timing_does_not_claim_menu_admission(self):
        table = approved_t4_table()
        foreign = copy.deepcopy(table)
        foreign['kernel_build']['id'] = 'other-build'
        for measurement in foreign['rungs'][0]['measurements']:
            measurement['measurement_build_id'] = 'other-build'
        foreign['geometry_classes'] = measured_geometry_classes(foreign)
        speed = rung_speed(foreign, rung=896, cell_id='dense:o_proj:M1')
        self.assertEqual(speed['status'], 'measured')
        self.assertEqual(speed['value_kind'], 'measured')
        self.assertIn('kernel_time_us', speed)
        scope = publication_scope(foreign)
        self.assertEqual(scope['qualified_menu'], {'dense': [], 'routed': []})
        cell = next(c for c in scope['cells'] if c['cell']['cell_id'] == 'dense:o_proj:M1')
        rate = cell['rates'][0]
        self.assertEqual(rate['rung'], 896)
        self.assertEqual(rate['admission']['status'], 'wait')
        self.assertEqual(rate['timing']['status'], 'measured')
        self.assertFalse(rate['timing']['menu_admitted'])
        self.assertFalse(speed['menu_admitted'])

    def test_menu_admitted_agrees_with_published_admission_and_qualified_menu(self):
        approved = approved_t4_table()
        scope, rates = self.assert_publication_consistent(approved)
        self.assertEqual(scope['qualified_menu'], {'dense': [896], 'routed': [896]})
        self.assertEqual(len(rates), 20)
        self.assertTrue(all(rate['timing']['menu_admitted'] for rate in rates))
        self.assertTrue(all(rate['timing']['kernel_time_us'] == rate['timing']['measurement']['kernel_time_us']
                            for rate in rates))
        # Foreign build: timing is still measured, but nothing is admitted.
        foreign = copy.deepcopy(approved)
        foreign['kernel_build']['id'] = 'other-build'
        for measurement in foreign['rungs'][0]['measurements']:
            measurement['measurement_build_id'] = 'other-build'
        foreign['geometry_classes'] = measured_geometry_classes(foreign)
        scope, rates = self.assert_publication_consistent(foreign)
        self.assertEqual(scope['qualified_menu'], {'dense': [], 'routed': []})
        self.assertTrue(all(rate['timing']['status'] == 'measured' for rate in rates))
        self.assertFalse(any(rate['timing']['menu_admitted'] for rate in rates))
        # An approved-scope field that no longer matches fails only that cell.
        mutated = copy.deepcopy(approved)
        target = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == 'dense:o_proj:M1')
        target['evidence']['mode'] = 99
        mutated['geometry_classes'] = measured_geometry_classes(mutated)
        scope, rates = self.assert_publication_consistent(mutated)
        broken = next(c for c in scope['cells'] if c['cell']['cell_id'] == 'dense:o_proj:M1')['rates'][0]
        self.assertEqual(broken['admission']['status'], 'wait')
        self.assertEqual(broken['timing']['status'], 'measured')
        self.assertFalse(broken['timing']['menu_admitted'])
        self.assertEqual(sum(rate['timing']['menu_admitted'] for rate in rates), 19)
        # A cell that is not declared is not published at all and cannot be admitted.
        absent = copy.deepcopy(approved)
        absent['scope']['required_cells'] = [c for c in absent['scope']['required_cells']
                                             if c['cell_id'] != 'dense:o_proj:M1']
        absent['rungs'][0]['measurements'] = [m for m in absent['rungs'][0]['measurements']
                                              if m['cell_id'] != 'dense:o_proj:M1']
        absent['geometry_classes'] = measured_geometry_classes(absent)
        scope, rates = self.assert_publication_consistent(absent)
        self.assertEqual(scope['qualified_menu'], {'dense': [], 'routed': []})
        self.assertEqual(rung_speed(absent, rung=896, cell_id='dense:o_proj:M1')['status'], 'wait')
        self.assertNotIn('menu_admitted', rung_speed(absent, rung=896, cell_id='dense:o_proj:M1'))
        # A build that is not serving qualified admits nothing, though its timing stays measured.
        unserved = v3_fixture()
        unserved['kernel_build'].setdefault('metadata', {})['serving_qualified'] = False
        scope, rates = self.assert_publication_consistent(unserved)
        self.assertEqual(scope['qualified_menu'], {'dense': [], 'routed': []})
        first = scope['cells'][0]['rates'][0]
        self.assertEqual((first['admission']['status'], first['admission']['reason']),
                         ('wait', 'kernel_not_serving_qualified'))
        self.assertEqual(first['timing']['status'], 'measured')
        self.assertFalse(first['timing']['menu_admitted'])
        self.assertFalse(rung_speed(unserved, rung=768, cell_id='dense:o:M1')['menu_admitted'])
        # The same table, serving qualified, admits the same rung and cell.
        unserved['kernel_build']['metadata']['serving_qualified'] = True
        scope, rates = self.assert_publication_consistent(unserved)
        self.assertEqual(scope['qualified_menu']['dense'], [768])
        self.assertTrue(rung_speed(unserved, rung=768, cell_id='dense:o:M1')['menu_admitted'])

    def test_refusals_and_unscoped_tables_carry_no_menu_admission(self):
        # Held row: the existing hold status, no flag, admission hold.
        table = approved_t4_table()
        table['rungs'][0]['anomaly_flags'] = table['rungs'][0]['quality']['anomaly_flags'] = ['reader_bounds']
        scope, rates = self.assert_publication_consistent(table)
        for rate in rates:
            self.assertEqual(rate['timing'], {'status': 'hold', 'reason': 'recorded_correctness_hold'})
            self.assertNotIn('menu_admitted', rate['timing'])
            self.assertEqual(rate['admission']['status'], 'hold')
        # Failed, unsupported and pending cells keep their refusal status.
        for state in ('pending', 'failed', 'unsupported'):
            table = v3_fixture()
            row = table['rungs'][0]
            cell = row['measurements'][0]
            identity = geometry_class_identity(table, row['rung'], cell)
            row.update(measurement_status=state, supported=None)
            cell.update(measurement_status=state, kernel_time_us=None, kernel_path=None, evidence={}, pass_times_us=[])
            cell['geometry']['decode_width'].pop('run_widths')
            table['table_status'] = 'partial'
            table['geometry_classes'] = measured_geometry_classes(table)
            for kwargs in ({'cell_id': cell['cell_id']}, {'class_identity': identity}):
                result = rung_speed(table, rung=row['rung'], **kwargs)
                self.assertEqual(result['status'], 'wait' if state == 'pending' else state, state)
                self.assertNotIn('menu_admitted', result)
                self.assertNotIn('kernel_time_us', result)
            scope, rates = self.assert_publication_consistent(table)
            first = scope['cells'][0]['rates'][0]
            self.assertEqual(first['rung'], row['rung'])
            self.assertNotEqual(first['admission']['status'], 'allow')
            self.assertNotIn('menu_admitted', first['timing'])
            self.assertEqual(scope['qualified_menu']['dense'], [])
        # A row-level refusal keeps its refusal status and carries no flag.
        for state in ('failed', 'unsupported'):
            table = v3_fixture()
            table['rungs'][0].update(measurement_status=state, supported=False)
            result = rung_speed(table, rung=768, cell_id='dense:o:M1')
            self.assertEqual((result['status'], result['reason']), (state, 'recorded_source_refusal'))
            self.assertNotIn('menu_admitted', result)
            self.assertNotEqual(decide(table, 768)['status'], 'allow')
        # A cell that is not declared never raises and carries no flag.
        table = v3_fixture()
        for cell_id in ('missing', None):
            result = rung_speed(table, rung=768, cell_id=cell_id)
            self.assertEqual(result['status'], 'wait')
            self.assertFalse(result.get('menu_admitted', False))
            self.assertNotIn('menu_admitted', result)
        # A table without scoped v3 semantics has no scoped admission to agree with.
        legacy = fixture_v2()
        result = rung_speed(legacy, rung=768, cell_id='dense:o:M1')
        self.assertEqual(result['status'], 'measured')
        self.assertIs(result['menu_admitted'], False)
        self.assertIs(result['numerical_qualification_inherited'], False)
        self.assertEqual(decide(legacy, cell_ids=['dense:o:M1'])['reason'], 'scoped_policy_requires_v3_table')

    def test_measured_samples_must_agree_with_their_pass_median(self):
        for samples in ([1, 2, 3], [1e308]):
            table = v3_fixture()
            cell = table['rungs'][0]['measurements'][0]
            cell['evidence']['F'] = {'samples_ms': samples}
            with self.assertRaisesRegex(ValueError, 'sample median'):
                rung_speed(table, rung=768, cell_id=cell['cell_id'])

    def test_publication_preserves_noise_observations_and_hard_refusals(self):
        from tessera.rung_allowability import publication_scope
        table = v3_fixture()
        table['rungs'][0]['quality']['adjacent_higher_raw_error_ratios'] = [1.2]
        table['rungs'][1]['anomaly_flags'] = table['rungs'][1]['quality']['anomaly_flags'] = ['reader_bounds']
        scope = publication_scope(table)
        self.assertEqual(scope['cells'][0]['rates'][0]['admission']['status'], 'allow')
        self.assertEqual(scope['cells'][0]['rates'][0]['timing']['status'], 'measured')
        self.assertEqual(scope['quality_observations'][0]['blocking'], False)
        self.assertEqual(scope['correctness_holds'][0]['flags'], ['reader_bounds'])
        self.assertEqual(scope['unavailable_rates'][0]['rung'], 640)
        self.assertEqual(scope['pricing_anchors'][0]['rung'], 1280)
        self.assertFalse(scope['pricing_anchors'][0]['performance_admitted'])

    def test_class_publication_binds_all_observed_times(self):
        from tessera.rung_allowability import TIMING_PUBLICATION
        table = v3_fixture()
        table['timing_publication'] = dict(TIMING_PUBLICATION)
        table['geometry_classes'] = measured_geometry_classes(table)
        timing = table['geometry_classes'][0]['timings'][0]
        self.assertEqual(timing['value_kind'], 'measured')
        table['geometry_classes'][0]['timings'][0]['kernel_time_us'] *= 2
        with self.assertRaisesRegex(ValueError, 'class identity'):
            validate_table(table)

    def test_pair_publication_binds_only_the_approved_build(self):
        from tessera.rung_allowability import publication_scope
        table = fixture_v2('tcq', 'native_tcq')
        table['schema'] = 'fleet.rung_allowability.v3'
        table['performant_policy'] = dict(PERFORMANT_POLICY)
        table['scope']['shapes'] = [{'kernel_kind': 'dense', 'shape_id': 'o', 'rows': 512, 'columns': 256, 'mode': 2}]
        for row in table['rungs']:
            row['measurements'][0]['evidence'].update(rows=512, columns=256)
        table['geometry_classes'] = measured_geometry_classes(table)
        scope = publication_scope(table)
        self.assertEqual(scope['qualified_menu'], {'dense': [], 'routed': []})
        self.assertEqual(scope['rate_semantics']['scalar_weights_per_code'], 2)
        self.assertEqual(scope['rate_semantics']['code_bits_per_symbol_denominator'], 128)
        self.assertEqual(scope['rate_semantics']['body_bits_per_scalar_denominator'], 256)
        self.assertFalse(scope['rate_semantics']['metadata_fees_included'])

    def test_approved_scope_admits_exact_cells_and_waits_elsewhere(self):
        table = approved_t4_table()
        scope = publication_scope(table)
        self.assertEqual(scope['qualified_menu'], {'dense': [896], 'routed': [896]})
        allowed = decide(table, 896)
        self.assertEqual(allowed['status'], 'allow')
        self.assertTrue(all(cell['status'] == 'allow' for cell in allowed['cells']))
        self.assertEqual(len(allowed['cells']), 20)
        foreign = copy.deepcopy(table)
        foreign['kernel_build']['id'] = 'other-build'
        for measurement in foreign['rungs'][0]['measurements']:
            measurement['measurement_build_id'] = 'other-build'
        foreign['geometry_classes'] = measured_geometry_classes(foreign)
        refused = decide(foreign, 896)
        self.assertEqual(refused['status'], 'wait')
        self.assertTrue(all(cell['reason'] == 'performance_admission_not_established' for cell in refused['cells']))
        self.assertEqual(decide(table, 768)['cells'][0]['reason'], 'performance_admission_not_established')
        held = copy.deepcopy(table)
        held['rungs'][0]['anomaly_flags'] = held['rungs'][0]['quality']['anomaly_flags'] = ['reader_bounds']
        self.assertEqual(decide(held, 896)['status'], 'hold')
        failed = copy.deepcopy(table)
        failed['rungs'][0].update(measurement_status='failed', supported=None, measurements=[], quality={})
        failed['geometry_classes'] = measured_geometry_classes(failed)
        self.assertEqual(decide(failed, 896)['status'], 'wait')

    def test_approved_semantic_scope_binds_every_field(self):
        from tessera.rung_allowability import E2M1_K2_PERFORMANT_MENU
        menu = E2M1_K2_PERFORMANT_MENU
        table = approved_t4_table()
        self.assertEqual(decide(table, 896)['status'], 'allow')
        self.assertEqual(publication_scope(table)['qualified_menu'], {'dense': [896], 'routed': [896]})
        cell_id = 'dense:o_proj:M1'
        cases = [
            ('routing', {'routing': 'shuffled'}, 'unmeasured_shape_or_M_scope'),
            ('mode', {'mode': 99}, 'unmeasured_execution_scope'),
            ('epilogue', {'epilogue': 'other epilogue'}, 'unmeasured_execution_scope'),
            ('kernel_path', {'kernel_path': 'tessera.kernel_a4.other'}, 'unmeasured_execution_scope'),
            ('input_distribution', {'input_distribution': 'other contract'}, 'unmeasured_activation_scope'),
            ('recipe', {'recipe': dict(menu['recipe'], body='window')}, 'unmeasured_recipe_scope'),
        ]
        for name, mutation, reason in cases:
            with self.subTest(field=name):
                mutated = copy.deepcopy(table)
                target = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == cell_id)
                for key, value in mutation.items():
                    if key == 'kernel_path':
                        target[key] = value
                    elif key == 'recipe':
                        target['geometry']['recipe'] = value
                    else:
                        target['evidence'][key] = value
                mutated['geometry_classes'] = measured_geometry_classes(mutated)
                result = decide(mutated, 896, cell_ids=[cell_id])
                self.assertEqual(result['cells'][0]['status'], 'wait', name)
                self.assertEqual(result['cells'][0]['reason'], reason, name)
        with self.subTest(field='dims'):
            mutated = copy.deepcopy(table)
            target = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == cell_id)
            shape = next(s for s in mutated['scope']['shapes'] if s['shape_id'] == target['shape_id'])
            shape.update(rows=1, columns=1)
            for measurement in mutated['rungs'][0]['measurements']:
                if measurement['shape_id'] == target['shape_id']:
                    measurement['evidence'].update(rows=1, columns=1)
            mutated['geometry_classes'] = measured_geometry_classes(mutated)
            result = decide(mutated, 896)
            self.assertEqual(result['status'], 'wait')
            self.assertTrue(all(cell['reason'] == 'performance_admission_not_established'
                                for cell in result['cells']))
        with self.subTest(field='decoder'):
            mutated = copy.deepcopy(table)
            target = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == cell_id)
            target['geometry']['decoder_kind'] = 'fused_window'
            with self.assertRaises(ValueError):
                validate_table(mutated)
        with self.subTest(field='extra_M'):
            mutated = copy.deepcopy(table)
            template = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == cell_id)
            extra = copy.deepcopy(template)
            extra.update(cell_id='dense:o_proj:M7', M=7, measurement_build_id=menu['kernel_build_id'])
            mutated['scope']['required_cells'].append(
                {'cell_id': 'dense:o_proj:M7', 'kernel_kind': 'dense', 'shape_id': 'o_proj', 'M': 7})
            mutated['rungs'][0]['measurements'].append(extra)
            mutated['geometry_classes'] = measured_geometry_classes(mutated)
            result = decide(mutated, 896)
            self.assertEqual(result['status'], 'wait')
            self.assertTrue(all(cell['reason'] == 'performance_admission_not_established'
                                for cell in result['cells']))
        with self.subTest(field='shape_dims'):
            mutated = copy.deepcopy(table)
            shape = next(s for s in mutated['scope']['shapes'] if s['shape_id'] == 'o_proj')
            shape.update(rows=1, columns=1)
            for measurement in mutated['rungs'][0]['measurements']:
                if measurement['shape_id'] == 'o_proj':
                    measurement['evidence'].update(rows=1, columns=1)
            mutated['geometry_classes'] = measured_geometry_classes(mutated)
            result = decide(mutated, 896)
            self.assertEqual(result['status'], 'wait')
            self.assertTrue(all(cell['reason'] == 'performance_admission_not_established'
                                for cell in result['cells']))
        with self.subTest(field='absent_cell'):
            absent = copy.deepcopy(table)
            absent['scope']['required_cells'] = [cell for cell in absent['scope']['required_cells']
                                                 if cell['cell_id'] != cell_id]
            absent['rungs'][0]['measurements'] = [m for m in absent['rungs'][0]['measurements']
                                                  if m['cell_id'] != cell_id]
            absent['geometry_classes'] = measured_geometry_classes(absent)
            self.assertEqual(publication_scope(absent)['qualified_menu'], {'dense': [], 'routed': []})
            missing = decide(absent, 896, cell_ids=[cell_id])
            self.assertEqual(missing['reason'], 'unmeasured_shape_or_M_scope')
    def test_approved_cell_records_bind_M_shape_and_kind(self):
        from tessera.rung_allowability import E2M1_K2_PERFORMANT_MENU
        menu = E2M1_K2_PERFORMANT_MENU
        table = approved_t4_table()
        cell_id = 'dense:o_proj:M1'
        with self.subTest(field='substituted_M'):
            mutated = copy.deepcopy(table)
            declared = next(c for c in mutated['scope']['required_cells'] if c['cell_id'] == cell_id)
            declared['M'] = 16
            target = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == cell_id)
            target['M'] = 16
            mutated['geometry_classes'] = measured_geometry_classes(mutated)
            result = decide(mutated, 896, cell_ids=[cell_id])
            self.assertEqual(result['cells'][0]['status'], 'wait')
            self.assertEqual(result['cells'][0]['reason'], 'performance_admission_not_established')
            self.assertEqual(publication_scope(mutated)['qualified_menu'], {'dense': [], 'routed': []})
        with self.subTest(field='substituted_shape'):
            mutated = copy.deepcopy(table)
            declared = next(c for c in mutated['scope']['required_cells'] if c['cell_id'] == cell_id)
            declared['shape_id'] = 'q_b'
            target = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == cell_id)
            target['shape_id'] = 'q_b'
            target['evidence'].update(rows=8192, columns=1536)
            mutated['geometry_classes'] = measured_geometry_classes(mutated)
            result = decide(mutated, 896, cell_ids=[cell_id])
            self.assertEqual(result['cells'][0]['status'], 'wait')
            self.assertEqual(result['cells'][0]['reason'], 'performance_admission_not_established')
            self.assertEqual(publication_scope(mutated)['qualified_menu'], {'dense': [], 'routed': []})
        with self.subTest(field='substituted_kind'):
            mutated = copy.deepcopy(table)
            mutated['scope']['shapes'].append(
                {'kernel_kind': 'routed', 'shape_id': 'o_proj', 'rows': 4096, 'columns': 4096, 'mode': 2})
            declared = next(c for c in mutated['scope']['required_cells'] if c['cell_id'] == cell_id)
            declared['kernel_kind'] = 'routed'
            target = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == cell_id)
            target['kernel_kind'] = 'routed'
            target['kernel_path'] = 'tessera.kernel_a4.a4_span2_grouped_gemm'
            target['evidence']['routing'] = 'balanced'
            mutated['geometry_classes'] = measured_geometry_classes(mutated)
            result = decide(mutated, 896, cell_ids=[cell_id])
            self.assertEqual(result['cells'][0]['status'], 'wait')
            self.assertEqual(result['cells'][0]['reason'], 'performance_admission_not_established')
            self.assertEqual(publication_scope(mutated)['qualified_menu'], {'dense': [], 'routed': []})
        with self.subTest(field='substituted_measurement_M'):
            mutated = copy.deepcopy(table)
            target = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == cell_id)
            target['M'] = 16
            with self.assertRaisesRegex(ValueError, 'unknown/duplicate measurement cell'):
                validate_table(mutated)
        with self.subTest(field='substituted_measurement_shape'):
            mutated = copy.deepcopy(table)
            target = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == cell_id)
            target['shape_id'] = 'q_b'
            with self.assertRaisesRegex(ValueError, 'unknown/duplicate measurement cell'):
                validate_table(mutated)
        with self.subTest(field='swapped_measurement_identity'):
            mutated = copy.deepcopy(table)
            first = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == 'dense:o_proj:M1')
            second = next(m for m in mutated['rungs'][0]['measurements'] if m['cell_id'] == 'dense:o_proj:M16')
            first['M'], second['M'] = second['M'], first['M']
            with self.assertRaisesRegex(ValueError, 'unknown/duplicate measurement cell'):
                validate_table(mutated)
        with self.subTest(field='approved_record_admits'):
            result = decide(table, 896, cell_ids=[cell_id])
            self.assertEqual(result['cells'][0]['status'], 'allow')
            self.assertEqual(result['cells'][0]['reason'], 'measured_performant_scope')


    def test_release_units_link_exact_rank_shapes_without_qualification(self):
        from tessera.rung_allowability import publication_scope
        units = {'release': 'retained-release', 'config': {}, 'units': [
            {'name': 'layer.0.mlp.gate', 'category': 'dense_mlp', 'role': 'gate', 'shape': [512, 512],
             'tensor_parallel_shapes': {'1': [512, 512], '2': [512, 256]}}]}
        scope = publication_scope(v3_fixture(), unit_inventory=units)
        coverage = scope['release_unit_coverage'][0]['coverage']
        self.assertEqual(coverage[0]['status'], 'wait')
        self.assertEqual(coverage[1]['cell_ids'], ['dense:o:M1'])
        self.assertFalse(scope['native_qualification_inherited'])
        units['units'][0]['tensor_parallel_shapes'] = {}
        missing = publication_scope(v3_fixture(), unit_inventory=units)['release_unit_coverage'][0]
        self.assertEqual(missing['geometry_status'], 'wait')
        self.assertEqual(missing['coverage'], [])

    def test_all_class_spots_bound_the_derived_value(self):
        table = v3_fixture()
        donor = table['rungs'][1]
        for q, time in ((770, 30), (771, 10), (772, 11), (773, 12)):
            row = copy.deepcopy(donor)
            row['rung'] = row['quality']['scope']['rung'] = q
            row['measurements'][0].update(kernel_time_us=time, pass_times_us=[time, time])
            table['rungs'].append(row)
        missing = copy.deepcopy(donor)
        missing.update(rung=774, measurement_status='pending', supported=None, measurements=[], quality={})
        table['rungs'].append(missing)
        table['scope']['rung_max'] = 774
        table['table_status'] = 'partial'
        table['geometry_classes'] = measured_geometry_classes(table)
        identity = geometry_class_identity(table, 769, donor['measurements'][0])
        result = rung_speed(table, rung=774, class_identity=identity)
        self.assertEqual(result['kernel_time_us'], 30)
        self.assertEqual(result['value_kind'], 'derived')
        self.assertEqual(result['anchors'], [769, 770, 771, 772, 773])
        self.assertFalse(result['menu_admitted'])

    def test_candidate_table_digest_is_a_byte_integrity_refusal(self):
        import tempfile
        import json
        import importlib.util
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location('publication_producer', root/'experiments/t8r_speed/rung_allowability_table.py')
        producer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(producer)
        table = v3_fixture()
        record = {'path': 'table.json', 'table_schema': table['schema'], 'table_status': table['table_status'], 'sha256': '0' * 64}
        index = {'schema': 'fleet.rung_allowability.index.v2', 'formats': {table['format']: {'kernel_builds': {
            table['kernel_build']['id']: {'current_version': 1, 'versions': {'1': record}}}}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            active = json.dumps(index)
            (path/'index.json').write_text(active)
            (path/'index.v3-candidate.json').write_text(active)
            (path/'table.json').write_text(json.dumps(table))
            with self.assertRaisesRegex(ValueError, 'bytes differ from their digest'):
                producer.activate_published_index(path, 'index.v3-candidate.json')
            self.assertEqual((path/'index.json').read_text(), active)

    def test_supplier_prose_is_not_a_new_identity_gate(self):
        import tempfile
        import json
        import subprocess
        import sys
        from pathlib import Path
        from rung_allowability_support import CHILD_ENV
        repo = Path(__file__).resolve().parents[1]
        # The native pair fixture already carries the physical two-scalar grammar.
        table = fixture_v2('tcq', 'native_tcq')
        table['evidence'] = {}
        table['scope']['shapes'] = [{'kernel_kind': 'dense', 'shape_id': 'o', 'rows': 512, 'columns': 256, 'mode': 2}]
        for row in table['rungs']:
            row['measurements'][0]['evidence'].update(rows=512, columns=256)
        packet = {'canonical_producer': 'paired-value-owner',
                  'paired_value_semantics': {'arity': 2, 'one_code': 'One code encodes two scalar weights.',
                                             'code_bits_per_symbol': 7, 'body_bits_per_scalar_weight': 3.5,
                                             'metadata_fees_included': False},
                  'qualified_class_menu': {'dense': [896], 'routed': [896]}, 'missing_evidence': {}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'table.json').write_text(json.dumps(table))
            (root/'packet.json').write_text(json.dumps(packet))
            command = [sys.executable, str(repo/'experiments/t8r_speed/rung_allowability_table.py'),
                       '--input-table', str(root/'table.json'), '--paired-value-packet', str(root/'packet.json'),
                       '--root', str(root), '--out', str(root/'out'), '--version', '2',
                       '--schema', str(repo/'docs/schema/allowable-rung-table.v3.schema.json'),
                       '--index-schema', str(repo/'docs/schema/index.v2.schema.json')]
            result = subprocess.run(command, env=CHILD_ENV, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)


class SupplierRevision(unittest.TestCase):
    def test_metadata_increment_uses_pure_grid_owner(self):
        import json
        import subprocess
        import sys
        from rung_allowability_support import CHILD_ENV, SRC
        for version in ('fleet.rung_allowability.v2', 'fleet.rung_allowability.v3'):
            table = v3_fixture()
            table['schema'] = version
            table['evidence'] = {}
            program = (
                'import json,sys; '
                'sys.path.insert(0, "experiments/t8r_speed"); '
                'from rung_allowability_table import performance_increment; '
                'table=json.loads(sys.argv[1]); '
                'result=performance_increment(table, [], 2); '
                'assert result["schema"] == "fleet.rung_allowability.v3"; '
                'assert "torch" not in sys.modules; '
                'assert "tessera.control" not in sys.modules'
            )
            result = subprocess.run([sys.executable, '-c', program, json.dumps(table)],
                                    cwd=SRC.parent, env=CHILD_ENV, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_routed_release_unit_never_matches_dense_cell(self):
        from tessera.rung_allowability import publication_scope
        table = v3_fixture()
        unit = {'name': 'expert.gate', 'kernel_kind': 'routed', 'category': 'routed_moe',
                'tensor_parallel_shapes': {'2': [512, 256]}}
        inventory = {'units': [unit]}
        unmatched = publication_scope(table, unit_inventory=inventory)['release_unit_coverage'][0]['coverage'][0]
        self.assertEqual(unmatched['status'], 'wait')
        self.assertEqual(unmatched['cell_ids'], [])
        table['scope']['required_cells'].append({'cell_id': 'routed:o:M1', 'kernel_kind': 'routed', 'shape_id': 'o', 'M': 1})
        table['scope']['shapes'].append({'kernel_kind': 'routed', 'shape_id': 'o', 'rows': 512, 'columns': 256, 'mode': 2})
        for row in table['rungs']:
            cell = copy.deepcopy(row['measurements'][0])
            cell.update(cell_id='routed:o:M1', kernel_kind='routed')
            cell['evidence'].update(routing='balanced', epilogue='route-weighted BF16 down')
            row['measurements'].append(cell)
        table['geometry_classes'] = measured_geometry_classes(table)
        matched = publication_scope(table, unit_inventory=inventory)['release_unit_coverage'][0]['coverage'][0]
        self.assertEqual(matched['cell_ids'], ['routed:o:M1'])
        unit.pop('kernel_kind')
        unit['structure'] = 'routed_moe'
        mapped = publication_scope(table, unit_inventory=inventory)['release_unit_coverage'][0]['coverage'][0]
        self.assertEqual(mapped['cell_ids'], ['routed:o:M1'])

    def test_missing_rank_shape_field_returns_wait(self):
        from tessera.rung_allowability import publication_scope
        unit = {'name': 'shared.gate', 'kernel_kind': 'dense'}
        result = publication_scope(v3_fixture(), unit_inventory={'units': [unit]})['release_unit_coverage'][0]
        self.assertEqual(result['geometry_status'], 'wait')
        self.assertEqual(result['coverage'], [])
        self.assertEqual(result['unavailable_reason'], 'The retained inventory supplies no tensor-parallel shape.')
