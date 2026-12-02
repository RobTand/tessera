"""Shared fixtures for rung allowability tests."""
import copy
import os
from pathlib import Path
#: The tree under test.  A child interpreter does not see the ``sys.path``
#: entry ``conftest.py`` gives this process, so without this it imports an
#: installed ``tessera`` pin -- one that may predate this checkout, or none.
SRC = Path(__file__).resolve().parents[1] / "src"
CHILD_ENV = {**os.environ, "PYTHONPATH": os.pathsep.join(
    [str(SRC), *filter(None, [os.environ.get("PYTHONPATH")])])}


def fixture():
    cell={"cell_id":"dense:o:M1","kernel_kind":"dense","shape_id":"o","M":1}
    build={"id":"build","source_commit":"abc","library_variant":"e4m3mma","architecture":"sm_121","activation_contract":"fp8"}
    rows=[]
    for q in (768,769):
        evidence={"comparison_id":"paired","paired_seed_contract":"same","timing_statistic":"F/R","timer":"graph"}
        geom={"bits_per_256_weight_tile":{"numerator":q,"denominator":1},"alignment":{"lane_bits":[24],"lane_ends_on_word":[False],"half_bytes":[24],"half_copy":["8B tail"],"slot_words":8},"shared_memory":{"requested_bytes":2,"available_bytes":3,"fits":True},"register_pressure":{"REG":32,"STACK":0,"LOCAL":0,"SHARED":0},"decode_width":{"window_bits":14,"value_bits":8,"run_widths":[3],"word_stages":3,"superblock_rows":64,"k_split":1}}
        m={**cell,"measurement_status":"measured","kernel_time_us":10-q%2,"kernel_path":"native","geometry":geom,"evidence":evidence,"pass_times_us":[10-q%2,10-q%2],"measurement_build_id":"build"}
        quality={"measurement_status":"measured","source_kind":"actual_sampled_expert_weights","device":"cpu","anomaly_flags":[],"samples":[{"source_sha256":"actual","source_squared_norm":2.0,"relative_sse":.1,"exact_bytes":3}]}
        rows.append({"rung":q,"measurement_status":"measured","supported":True,"anomaly_flags":[],"observations":[],"excluded":False,"dominating_rung":None,"measurements":[m],"quality":quality,"dominance_evidence":[],"lineage":{}})
    return {"schema":"fleet.rung_allowability.v1","table_version":1,"table_status":"complete","format":"TESSERA_E4M3_K1","generated_at":"2026-10-06T03:00:00Z","kernel_build":build,"scope":{"rung_min":768,"rung_max":769,"grid_step_q256":1,"grid_owner":"owner","required_cells":[cell]},"rungs":rows}


def fixture_v2(body='window',decoder='fused_window'):
    t=fixture()
    t['schema']='fleet.rung_allowability.v2'
    for row in t['rungs']:
        g=row['measurements'][0]['geometry']
        g.update(body_kind=body,decoder_kind=decoder,decoder_owner='tessera.routed_fused',
                 execution_scope='raw_packed_window',word_ring={'kind':'staged','owner':'tessera.routed_fused'})
        g['shared_memory']['kind']='used'
        g['register_pressure']['compiler']='cuda_cuobjdump'
    if body=='tcq':
        t['format']='TESSERA_E2M1_K2';t['scope'].update(rung_min=896,rung_max=896)
        t['rungs']=t['rungs'][:1];t['rungs'][0]['rung']=896
        g=t['rungs'][0]['measurements'][0]['geometry']
        g.update(decoder_owner='tessera.kernel_a4',execution_scope='native_tcq_decode_gemm',
                 word_ring={'kind':'none','owner':'tessera.kernel_a4'})
        g['decode_width']={'window_bits':0,'word_stages':None,'value_bits':4,'arity':2,
            'run_widths':[7],'memory':6,'span':2,'history_lookup_bits':7,'label_lut_entries':128,
            'block_m':64,'block_n':64,'block_k':128,'mma_k':64,'scale_group':16}
        # Recorded native o_proj census from cff24a0e7d05; not a synthetic two-plane proxy.
        g['alignment']={"rate":7,"arity":2,"span":2,"plane_shapes":{"select":[528392],"label":[1048576],"point":[6291456],"nibbles":[524288],"lut_bytes":[16],"label_lut":[128],"code_nibbles":[256]},"plane_bytes":{"select":528392,"label":1048576,"point":6291456,"nibbles":524288,"lut_bytes":16,"label_lut":512,"code_nibbles":256},"kind":"tcq_planes","owner":"tessera.compact_prep.prepare_span2_compact","slot_words":None,"plane_element_bytes":{"select":1,"label":1,"point":1,"nibbles":1,"lut_bytes":1,"label_lut":4,"code_nibbles":1}}
        g['shared_memory']={'kind':'used','requested_bytes':12800,'available_bytes':101376,'fits':True}
        g['register_pressure']={'compiler':'triton_compiled_kernel','REG':196,'SPILLS':0,
            'STACK':None,'LOCAL':None,'SHARED':12800,'compiler_symbol':'_a4_span2_gemm_kernel'}
    for row in t['rungs']:
        cfg={'body':body,'span':2 if body=='tcq' else 1,'plane':'lut16' if body=='tcq' else 'channel',
             'window_bits':0 if body=='tcq' else 14,'seed':0,'sigma':None,'channel_sigma':None if body=='tcq' else 1.0}
        row['measurements'][0]['geometry']['recipe']=copy.deepcopy(cfg)
        row['quality']['scope']={'format':t['format'],'grid':'E2M1x2' if body=='tcq' else 'E4M3',
            'arity':2 if body=='tcq' else 1,'rung':row['rung'],'recipe':cfg,'kernel_kinds':['dense','routed'],
            'owner':'tessera.export.encode_linear'}

    return t
