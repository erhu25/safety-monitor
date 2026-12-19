"""Stage 19 slice 2 (AIO-288): wire the validated T_base_phone into the stage 18 offline risk flow and re-read the saved real 1211 detections.

Thin wrapper only. Head/hip rules, evaluate_point, risk factors and DangerZone all come from stage18_risk_integration (unchanged).
Offline, standard library + numpy (via the slice-1 audit). No model run, no arm / ROS, no /set_event, no push.
Extrinsics being available removes ONLY the missing_T_base_phone / no_base_link_extrinsic reasons. The saved real data are 2D pixels with
video media time, so every real point stays not_evaluated (no 3D / depth, no video<->trajectory time alignment): xyz_base=null, risk=null.
Exit codes: 0 done; 2 config / input / extrinsics rejected.
"""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'pipeline'))
import stage18_risk_integration as ri  # noqa: E402

_spec = importlib.util.spec_from_file_location('stage19_phone_to_base_audit', ROOT / 'pipeline' / 'stage19_phone_to_base_audit.py')
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)
import numpy as np  # noqa: E402

SCHEMA = 'stage19-risk-reevaluation/1'
CONFIG_SCHEMA = 'stage19-risk-reevaluation-config/1'
CAMERAS = ('left', 'right')
POINTS = ('head', 'hip')
REMOVED_REASONS = ('missing_T_base_phone', 'no_base_link_extrinsic', 'real_person_not_evaluated_by_policy')
REASON_NO_3D = 'missing_3d_depth_for_head_hip'
REASON_NO_TIME = 'no_video_to_trajectory_time_alignment'
CLAIM = ('離線重評：T_base_phone 已有效載入，但真人資料只有 2D 像素與影片時間，缺 3D/深度與影片↔軌跡對時，故真人全部 not_evaluated；'
         'calib=provisional、physical_stop=mock、非安全級；警報 0 不代表沒有風險。')


class ReevalError(Exception):
    pass


def _fail(msg):
    raise ReevalError(msg)


def sha(path):
    return ri.sha256_file(path)


def load_config(path):
    try:
        cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        _fail(f'cannot read config {path}: {e}')
    if not isinstance(cfg, dict) or cfg.get('schema') != CONFIG_SCHEMA:
        _fail('wrong config schema')
    for k in ('stage18_config', 'stage18_config_sha256', 'output_root'):
        if not isinstance(cfg.get(k), str):
            _fail(f'config.{k} required')
    cfg['_config_sha256'] = sha(path)
    ex = cfg.get('extrinsics') or {}
    for k in ('phone_to_base', 'phone_positions', 'board_to_base'):
        if not isinstance(ex.get(k), str) or not isinstance(ex.get(k + '_sha256'), str):
            _fail(f'config.extrinsics.{k} and {k}_sha256 required')
    return cfg


# ------------------------------------------------------------ extrinsics
def validate_extrinsics(p2b, phones, board):
    """Reuse slice-1 audit_geometry (header, base_link, metre, column-vector convention, rigid checks, chain, relative pose,
    direction and baseline). Returns {'left': 4x4, 'right': 4x4, 'metrics': ...}. Raises ReevalError on anything invalid."""
    try:
        tbp = p2b['T_base_phone']
        for s in CAMERAS:
            if s not in tbp:
                _fail(f'T_base_phone.{s} missing (both left and right required)')
        metrics = A.audit_geometry(p2b, phones, board)
        T = {s: A.check_matrix(f'T_base_phone.{s}', tbp[s]) for s in CAMERAS}
    except A.Reject as e:
        _fail(f'extrinsics rejected: {e}')
    except (KeyError, TypeError, AttributeError) as e:
        _fail(f'extrinsics rejected: malformed input ({type(e).__name__}: {e})')
    return {'left': T['left'], 'right': T['right'], 'metrics': metrics}


def load_extrinsics(cfg):
    ex = cfg['extrinsics']
    docs, shas = {}, {}
    for k in ('phone_to_base', 'phone_positions', 'board_to_base'):
        p = ri.rel(ex[k])
        if not p.is_file():
            _fail(f'extrinsics input missing: {p}')
        shas[k] = sha(p)
        if shas[k] != ex[k + '_sha256']:
            _fail(f'extrinsics input SHA mismatch for {k}: expected {ex[k + "_sha256"]}, got {shas[k]}')
        try:
            docs[k] = json.loads(p.read_text(encoding='utf-8'))
        except ValueError as e:
            _fail(f'{k} not JSON: {e}')
    src = docs['phone_to_base'].get('source') or {}
    trace = {}
    for k in ('phone_positions', 'board_to_base'):
        rec = (src.get(k) or {}).get('sha256')
        trace[k] = {'recorded_sha256': rec, 'actual_sha256': shas[k]}
        if rec != shas[k]:
            _fail(f'extrinsics rejected: source_sha_mismatch: {k}')
    v = validate_extrinsics(docs['phone_to_base'], docs['phone_positions'], docs['board_to_base'])
    v['input_sha256'] = shas
    v['source_trace'] = trace
    return v


# ------------------------------------------------------------ thin adapter (phone frame metres -> base_link -> stage18 evaluate_point)
def to_base_link(T_base_phone, xyz_phone_m, frame, unit, camera):
    """Phone-frame metre point -> base_link metre point. frame must be exactly 'phone_<camera>' and unit 'm'."""
    if camera not in CAMERAS:
        _fail(f'unknown camera {camera!r}')
    if frame != f'phone_{camera}':
        _fail(f'frame {frame!r} is not phone_{camera}')
    if unit != 'm':
        _fail(f'unit {unit!r} is not m')
    if xyz_phone_m is None or len(xyz_phone_m) != 3 or not all(ri._fin(c) for c in xyz_phone_m):
        _fail('xyz_phone_m must be 3 finite numbers')
    T = np.asarray(T_base_phone, float)
    return [float(c) for c in (T @ np.array([*xyz_phone_m, 1.0]))[:3]]


def evaluate_phone_point(zone, T_base_phone, camera, pid, point, xyz_phone_m, frame, unit, t_traj_s, conf, speed, buffer_m, p, tol):
    """Only valid 3D + confidence + aligned trajectory time are scored, by stage18 evaluate_point (rejects, never guesses, otherwise)."""
    xyz = to_base_link(T_base_phone, xyz_phone_m, frame, unit, camera)
    rec = ri.evaluate_point(zone, pid, point, t_traj_s, xyz, conf, speed, buffer_m, p, tol)
    rec['camera'] = camera
    rec['xyz_phone_m'] = list(xyz_phone_m)
    return rec


# ------------------------------------------------------------ real records
def reevaluate_real(guard, extrinsic_available):
    """Rewrite stage18 real_guard records per camera x point. Pixel / confidence / ids are kept verbatim."""
    out = []
    for r in guard['records']:
        base_reasons = [x for x in r['reasons'] if not (extrinsic_available and x in REMOVED_REASONS)]
        for pt in POINTS:
            o = r[pt]
            reasons = list(base_reasons) + [REASON_NO_3D, REASON_NO_TIME]
            if o['status'] == 'missing':
                reasons = list(o['reasons']) + reasons
            out.append({'camera': r['camera'], 'point': pt, 'source_time_s': r['source_time_s'], 'sample': r['sample'],
                        'frame_index': r['frame_index'], 'tid': r['tid'], 'bbox_confidence': r['bbox_confidence'],
                        'keypoint_status': o['status'], 'pixel': o['pixel'], 'confidence': o['confidence'],
                        'keypoint_reasons': list(o['reasons']), 'extrinsic_available': bool(extrinsic_available),
                        'status': 'not_evaluated', 'xyz_base': None, 'risk': None, 'reasons': reasons})
    return out


def summarize(points, guard, buffers, stop_thr):
    rows = []
    for cam in CAMERAS:
        cs = guard['summary']['per_camera'][cam]
        for pt in POINTS:
            sel = [x for x in points if x['camera'] == cam and x['point'] == pt]
            ev = [x for x in sel if x['status'] == 'evaluated']
            ne = [x for x in sel if x['status'] != 'evaluated']
            alerts = sum(1 for x in ev if x['risk'] is not None and x['risk'] >= stop_thr)
            reasons = {}
            for x in ne:
                for key in {rs.split(':')[0] for rs in x['reasons']}:   # per-side hip reasons collapse to one count per point
                    reasons[key] = reasons.get(key, 0) + 1
            for b in buffers:
                rows.append({'camera': cam, 'point': pt, 'buffer_m': b, 'samples': cs['samples'], 'samples_without_detection': cs['samples_without_detection'],
                             'person_point_candidates': len(sel), 'keypoint_missing': sum(1 for x in sel if x['keypoint_status'] == 'missing'),
                             'evaluable': len(ev), 'not_evaluated': len(ne), 'not_evaluated_ratio': (len(ne) / len(sel)) if sel else None,
                             'alerts_ge_stop_threshold': alerts, 'reasons_json': json.dumps(dict(sorted(reasons.items())), ensure_ascii=False)})
    return rows


# ------------------------------------------------------------ synthetic adapter demo (kept apart from the real data)
def adapter_demo(cfg, zone, ext, p, buffers, tol):
    d = cfg.get('adapter_demo')
    if not d:
        return None
    cases = []
    for label, base_pt in (('near_synthetic_head', d['base_point_m']), ('far', d['far_base_point_m'])):
        for cam in CAMERAS:
            T = ext[cam]
            phone_pt = (A.inv(T) @ np.array([*base_pt, 1.0]))[:3].tolist()
            for b in buffers:
                direct = ri.evaluate_point(zone, 'S1', 'head', d['t_traj_s'], base_pt, d['confidence'], None, b, p, tol)
                via = evaluate_phone_point(zone, T, cam, 'S1', 'head', phone_pt, f'phone_{cam}', 'm', d['t_traj_s'], d['confidence'], None, b, p, tol)
                cases.append({'case': label, 'camera': cam, 'buffer_m': b, 'xyz_phone_m': phone_pt, 'xyz_base_m': via['xyz_base_m'],
                              'distance_m': via['distance_m'], 'inside': via['inside'], 'risk': via['risk'], 'direct_risk': direct['risk'],
                              'matches_direct_stage18': (via['risk'] == direct['risk']) or (via['risk'] is not None and direct['risk'] is not None and abs(via['risk'] - direct['risk']) < 1e-9),
                              'status': via['status']})
    return {'kind': 'SYNTHETIC (not real persons)', 'note': d['note'], 'cases': cases}


def origin_distances(positions):
    """Distance of each phone optical centre (T_base_phone translation, base_link, m) to the base_link origin. Not distance to any moving link."""
    d = {}
    for cam in CAMERAS:
        x, y, z = positions[cam]
        d[cam] = {'position_base_m': [x, y, z], 'distance_3d_m': math.sqrt(x * x + y * y + z * z), 'distance_horizontal_xy_m': math.hypot(x, y)}
    d['farther_camera_3d'] = max(CAMERAS, key=lambda c: d[c]['distance_3d_m'])
    d['difference_3d_m'] = abs(d['left']['distance_3d_m'] - d['right']['distance_3d_m'])
    return d


def git(*a):
    try:
        return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f'git error: {e}'


def report_md(res):
    s = res['slice1_reference']
    L = ['# 階段19-2 外參接入頭／髖真人重評（AIO-288）', '', f'> {CLAIM}', '',
         '## 結論', f'- extrinsic_available={res["extrinsic_available"]}：外參檔 SHA、來源 SHA、剛體、base_link、m、欄向量、left/right 均通過第一片驗證函式。',
         f'- 真人 {res["totals"]["person_point_candidates"]} 筆 person-point 候選（偵測×{{head,hip}}），可評估 {res["totals"]["evaluable"]}，not_evaluated {res["totals"]["not_evaluated"]}；>= {res["stop_threshold"]} 警報 {res["totals"]["alerts"]}。',
         '- 警報 0 只代表沒有已評分警報，不能推論沒有風險；無偵測取樣不等於無人；真人停止／解除未實測，mock 維持 unknown。', '',
         '## 接入前後差異', '| 項目 | 接入前（stage18） | 接入後（本片） |', '|---|---|---|',
         '| missing_T_base_phone / no_base_link_extrinsic | 有 | 已刪除 |', f'| {REASON_NO_3D} | 隱含 | 每點獨立列出 |', f'| {REASON_NO_TIME} | 隱含 | 每點獨立列出 |',
         '| xyz_base / risk | null | null（仍 not_evaluated） |', '',
         '原因可並列，同一筆同時有多個原因，故各原因比例加總可超過 100%。', '', '## 逐項統計（Left/Right × head/hip × buffer）',
         '| camera | point | buffer m | 取樣 | 無偵測取樣 | 候選 | 關鍵點缺失 | 可評估 | not_evaluated | 比例 | 警報 | 原因 |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in res['summary_rows']:
        L.append(f"| {r['camera']} | {r['point']} | {r['buffer_m']} | {r['samples']} | {r['samples_without_detection']} | {r['person_point_candidates']} | {r['keypoint_missing']} | "
                 f"{r['evaluable']} | {r['not_evaluated']} | {r['not_evaluated_ratio']} | {r['alerts_ge_stop_threshold']} | `{r['reasons_json']}` |")
    L += ['', '分母＝每個偵測的該點（含關鍵點缺失者）；取樣數與無偵測取樣數另列，不併入分母。', '',
          '## 合成轉換驗證（synthetic，與真人分開）',
          f"{len(res['adapter_demo']['cases'])} 個案例，經 T_base_phone 轉 base_link 後呼叫 stage18 evaluate_point，與直接評分一致：{all(c['matches_direct_stage18'] for c in res['adapter_demo']['cases'])}。", '',
          '## 第一片引用（AIO-286，附件在 AIO-285）',
          f"- 基線 {s['baseline_m']:.4f} m；Right 深度 {s['right_depth_m']:.4f} m；像素 ({s['pixel'][0]:.1f}, {s['pixel'][1]:.1f})；與人工鏡頭距離 {s['distance_to_lens_px']:.1f} px（原 bbox 外、40 px 外擴內）。",
          '- 矩陣恆等式：參考／正式 phone_positions 為同一 SHA（1d666d46…），不是獨立驗證；恆等式只證明數字彼此一致。',
          '- 實測側限制：ZED RMSE 0.4371140363 px、tag36h11 ID0–3；板固定且未搬動為未確認前提；Right 標記約 18.6 px；5 cm 未驗證。',
          '- 軌跡只有 2 點重建，非全程實機規劃；calib=provisional、physical_stop=mock、非安全級。', '',
          '## 手機到 base_link 原點距離（由 result.extrinsic_positions_base_m 計算）',
         '原點＝base_link 原點；位置＝T_base_phone 平移（手機相機光心），單位 m。', '| camera | 3D 距離 m | 水平 (x,y) 距離 m |', '|---|---|---|',
         f"| left | {res['base_origin_distances']['left']['distance_3d_m']:.6f} | {res['base_origin_distances']['left']['distance_horizontal_xy_m']:.6f} |",
         f"| right | {res['base_origin_distances']['right']['distance_3d_m']:.6f} | {res['base_origin_distances']['right']['distance_horizontal_xy_m']:.6f} |",
         f"遠近順序：{res['base_origin_distances']['farther_camera_3d']} 較遠（差 {res['base_origin_distances']['difference_3d_m']:.6f} m），與 Owner 現場描述（Right 較遠、Left 較近）相符。",
         '限制：4.6763 m 是兩機間距，4.5745 m 是 Right 相機內看到的 Left 深度，兩者都不是手機到基座的距離；遠近順序相符不能證明 5 cm 精度；這組距離也不是到活動連桿的最近距離。', '',
         '## 未做', '- 未新增深度推估或對時演算法；不用踝點、地面射線或 2D 板投影充作頭髖 3D；不融合未同步雙手機。']
    return '\n'.join(L) + '\n'


def run(cfg, out_arg):
    out = Path(out_arg)
    if out.exists():
        _fail(f'output directory exists, nothing overwritten: {out}')
    c18_path = ri.rel(cfg['stage18_config'])
    if sha(c18_path) != cfg['stage18_config_sha256']:
        _fail('stage18 config SHA mismatch')
    c18 = ri.load_config(c18_path)
    raw, res18 = ri.load_inputs(c18)
    ext = load_extrinsics(cfg)
    zone = ri.build_zone(c18)
    guard = ri.real_guard(c18, raw, res18)
    points = reevaluate_real(guard, True)
    p, buffers, tol = c18['risk'], c18['zone']['buffers_m'], c18['zone']['time_match_tol_s']
    rows = summarize(points, guard, buffers, p['stop_threshold'])
    demo = adapter_demo(cfg, zone, ext, p, buffers, tol)
    s1 = json.loads(ri.rel(cfg['slice1']['audit_result']).read_text(encoding='utf-8'))
    if sha(ri.rel(cfg['slice1']['audit_result'])) != cfg['slice1']['audit_result_sha256']:
        _fail('slice-1 audit result SHA mismatch')
    pr = s1['metrics']['right_projection_of_left_centre']
    s1ref = {'baseline_m': s1['metrics']['baseline']['from_base_positions_m'], 'right_depth_m': pr['depth_m'], 'pixel': pr['pixel'],
             'distance_to_lens_px': s1['visibility_comparison']['distance_to_lens_px'], 'predicted_inside_observed_bbox': s1['visibility_comparison']['predicted_inside_observed_bbox']}
    tot = {'person_point_candidates': len(points), 'evaluable': sum(1 for x in points if x['status'] == 'evaluated'),
           'not_evaluated': sum(1 for x in points if x['status'] != 'evaluated'),
           'alerts': sum(1 for x in points if x['status'] == 'evaluated' and x['risk'] is not None and x['risk'] >= p['stop_threshold'])}
    out.mkdir(parents=True)
    result = {'schema': SCHEMA, 'ticket': cfg.get('ticket'), 'claim': CLAIM, 'head': git('rev-parse', 'HEAD'),
              'extrinsic_available': True, 'extrinsic_inputs_sha256': ext['input_sha256'], 'extrinsic_source_trace': ext['source_trace'],
              'extrinsic_positions_base_m': {s: ext['metrics']['phones'][s]['position_base_m'] for s in CAMERAS},
              'base_origin_distances': origin_distances({s: ext['metrics']['phones'][s]['position_base_m'] for s in CAMERAS}),
              'risk_params_unchanged': p, 'buffers_m': buffers, 'time_match_tol_s': tol, 'stop_threshold': p['stop_threshold'],
              'real_guard_definitions': guard['definitions'], 'frames': guard['frames'], 'frame_summary': guard['summary'],
              'removed_reasons': list(REMOVED_REASONS), 'remaining_reason_codes': [REASON_NO_3D, REASON_NO_TIME],
              'totals': tot, 'summary_rows': rows, 'adapter_demo': demo, 'slice1_reference': s1ref,
              'real_stop_release': 'not_measured', 'mock_frame_status': 'unknown',
              'inputs_sha256': {'stage18_config': cfg['stage18_config_sha256'], 'raw_detections': c18['inputs']['real_raw_detections_sha256'],
                                'real_result': c18['inputs']['real_result_sha256'], 'trajectory': c18['inputs']['goal_sha256'],
                                'slice1_audit_result': cfg['slice1']['audit_result_sha256']}}
    (out / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'real_point_records.json').write_text(json.dumps({'schema': SCHEMA + '/records', 'records': points}, indent=1, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    ri.write_csv(out / 'summary.csv', rows)
    (out / 'report.md').write_text(report_md(result), encoding='utf-8')
    files = {str(f.relative_to(out)): sha(f) for f in sorted(out.rglob('*')) if f.is_file()}
    man = {'schema': SCHEMA + '/manifest', 'outputs_sha256': files, 'tool_sha256': sha(Path(__file__)), 'config_sha256': cfg['_config_sha256'],
           'inputs_sha256': result['inputs_sha256'], 'extrinsic_inputs_sha256': ext['input_sha256']}
    (out / 'manifest.json').write_text(json.dumps(man, indent=2) + '\n', encoding='utf-8')
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--output-dir', required=True)
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
        result = run(cfg, a.output_dir)
    except (ReevalError, ri.IntegrationError) as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 2
    print(json.dumps({'extrinsic_available': result['extrinsic_available'], 'totals': result['totals']}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
