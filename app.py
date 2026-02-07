"""
Comprehensive Tracking Evaluation Platform
Flask application integrating OTB, ORTrack, and LaSOT evaluation tools.
"""
import os, json, shutil, zipfile, io, uuid, traceback, gc, functools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from evaluator import (
    otb_evaluate, otb_evaluate_per_attribute,
    ortrack_evaluate, ortrack_evaluate_per_attribute,
    lasot_evaluate, lasot_evaluate_per_attribute,
    compute_iou_per_frame, load_txt_rect, load_time_txt
)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024 * 1024  # 2GB

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'plots')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# Data directories
DATASETS_DIR = os.path.join(DATA_DIR, 'datasets')       # Dataset sequence lists
ATTRIBUTES_DIR = os.path.join(DATA_DIR, 'attributes')    # Attribute files
GT_DIR = os.path.join(DATA_DIR, 'groundtruth')           # Ground truth
RESULTS_DIR = os.path.join(DATA_DIR, 'tracking_results') # Tracking results
ABSENT_DIR = os.path.join(DATA_DIR, 'absent')            # Absent annotations

for d in [DATASETS_DIR, ATTRIBUTES_DIR, GT_DIR, RESULTS_DIR, ABSENT_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)


def safe_plot(f):
    """Decorator to ensure matplotlib figures are always cleaned up."""
    @functools.wraps(f)
    def wrapper(*args, **kwargs):
        plt.close('all')
        gc.collect()
        try:
            return f(*args, **kwargs)
        except Exception as e:
            traceback.print_exc()
            return jsonify({'error': f'生成失败: {str(e)}'}), 500
        finally:
            plt.close('all')
            gc.collect()
    return wrapper


# ============================================================
# Helper functions
# ============================================================

def extract_zip_to_dir(zip_file, target_dir):
    """Extract zip file, handling nested structures."""
    with zipfile.ZipFile(zip_file, 'r') as zf:
        zf.extractall(target_dir)
    # Remove __MACOSX
    macosx_dir = os.path.join(target_dir, '__MACOSX')
    if os.path.exists(macosx_dir):
        shutil.rmtree(macosx_dir)


def get_data_status():
    """Get current status of all uploaded data."""
    status = {
        'datasets': {},
        'attributes': {},
        'groundtruth': {},
        'tracking_results': {},
        'absent': {}
    }

    # Datasets
    if os.path.exists(DATASETS_DIR):
        for f in os.listdir(DATASETS_DIR):
            if f.endswith('.txt'):
                ds_name = f[:-4]
                with open(os.path.join(DATASETS_DIR, f), 'r') as fh:
                    seqs = [l.strip() for l in fh.readlines() if l.strip()]
                status['datasets'][ds_name] = {'sequences': seqs, 'count': len(seqs)}

    # Attributes
    if os.path.exists(ATTRIBUTES_DIR):
        for ds_name in os.listdir(ATTRIBUTES_DIR):
            ds_path = os.path.join(ATTRIBUTES_DIR, ds_name)
            if os.path.isdir(ds_path):
                att_info_file = os.path.join(ds_path, 'att_info.txt')
                att_names = []
                if os.path.exists(att_info_file):
                    with open(att_info_file, 'r') as fh:
                        content = fh.read().strip()
                        att_names = [a.strip() for a in content.split(',') if a.strip()]
                seq_files = [f[:-4] for f in os.listdir(ds_path) if f.endswith('.txt') and f != 'att_info.txt']
                status['attributes'][ds_name] = {
                    'att_names': att_names,
                    'sequences': seq_files,
                    'count': len(seq_files)
                }

    # Ground truth
    if os.path.exists(GT_DIR):
        for ds_name in os.listdir(GT_DIR):
            ds_path = os.path.join(GT_DIR, ds_name)
            if os.path.isdir(ds_path):
                seq_files = [f[:-4] for f in os.listdir(ds_path) if f.endswith('.txt')]
                status['groundtruth'][ds_name] = {'sequences': seq_files, 'count': len(seq_files)}

    # Tracking results
    if os.path.exists(RESULTS_DIR):
        for alg_name in os.listdir(RESULTS_DIR):
            alg_path = os.path.join(RESULTS_DIR, alg_name)
            if os.path.isdir(alg_path):
                status['tracking_results'][alg_name] = {}
                for ds_name in os.listdir(alg_path):
                    ds_path = os.path.join(alg_path, ds_name)
                    if os.path.isdir(ds_path):
                        seq_files = [f[:-4] for f in os.listdir(ds_path)
                                     if f.endswith('.txt') and not f.endswith('_time.txt')]
                        time_files = [f.replace('_time.txt', '') for f in os.listdir(ds_path)
                                      if f.endswith('_time.txt')]
                        status['tracking_results'][alg_name][ds_name] = {
                            'sequences': seq_files,
                            'time_sequences': time_files,
                            'count': len(seq_files)
                        }

    # Absent
    if os.path.exists(ABSENT_DIR):
        for ds_name in os.listdir(ABSENT_DIR):
            ds_path = os.path.join(ABSENT_DIR, ds_name)
            if os.path.isdir(ds_path):
                seq_files = [f[:-4] for f in os.listdir(ds_path) if f.endswith('.txt')]
                status['absent'][ds_name] = {'sequences': seq_files, 'count': len(seq_files)}

    return status


def validate_upload(data_type, ds_name, uploaded_seqs):
    """Validate uploaded data against dataset definition."""
    messages = []
    ds_file = os.path.join(DATASETS_DIR, f'{ds_name}.txt')
    if not os.path.exists(ds_file):
        messages.append({'type': 'warning', 'msg': f'数据集 "{ds_name}" 的定义文件未找到，无法校验完整性。'})
        return messages

    with open(ds_file, 'r') as f:
        expected_seqs = set(l.strip() for l in f.readlines() if l.strip())

    uploaded_set = set(uploaded_seqs)
    missing = expected_seqs - uploaded_set
    extra = uploaded_set - expected_seqs

    if not missing and not extra:
        messages.append({'type': 'success', 'msg': f'数据集 "{ds_name}" 的{data_type}完整，共 {len(expected_seqs)} 个视频序列。'})
    else:
        if missing:
            messages.append({'type': 'error',
                             'msg': f'数据集 "{ds_name}" 的{data_type}缺少 {len(missing)} 个视频序列: {", ".join(sorted(missing))}'})
        if extra:
            messages.append({'type': 'warning',
                             'msg': f'数据集 "{ds_name}" 的{data_type}多出 {len(extra)} 个文件: {", ".join(sorted(extra))}'})
        present = expected_seqs & uploaded_set
        messages.append({'type': 'info', 'msg': f'已上传 {len(present)}/{len(expected_seqs)} 个视频序列。'})

    return messages


def load_groundtruth(ds_name):
    """Load GT for a dataset."""
    gt = {}
    ds_path = os.path.join(GT_DIR, ds_name)
    if not os.path.exists(ds_path):
        return gt
    for f in os.listdir(ds_path):
        if f.endswith('.txt'):
            seq_name = f[:-4]
            try:
                gt[seq_name] = load_txt_rect(os.path.join(ds_path, f))
            except Exception:
                pass
    return gt


def load_tracking_data(alg_name, ds_name):
    """Load tracking results for one algorithm on one dataset."""
    data = {}
    ds_path = os.path.join(RESULTS_DIR, alg_name, ds_name)
    if not os.path.exists(ds_path):
        return data
    for f in os.listdir(ds_path):
        if f.endswith('.txt') and not f.endswith('_time.txt'):
            seq_name = f[:-4]
            try:
                data[seq_name] = load_txt_rect(os.path.join(ds_path, f))
            except Exception:
                pass
    return data


def load_time_data(alg_name, ds_name):
    """Load timing data for one algorithm on one dataset."""
    data = {}
    ds_path = os.path.join(RESULTS_DIR, alg_name, ds_name)
    if not os.path.exists(ds_path):
        return data
    for f in os.listdir(ds_path):
        if f.endswith('_time.txt'):
            seq_name = f.replace('_time.txt', '')
            try:
                data[seq_name] = load_time_txt(os.path.join(ds_path, f))
            except Exception:
                pass
    return data


def load_attributes(ds_name):
    """Load attribute data for a dataset."""
    att = {}
    att_info = []
    ds_path = os.path.join(ATTRIBUTES_DIR, ds_name)
    if not os.path.exists(ds_path):
        return att, att_info

    # Load att_info
    att_info_file = os.path.join(ds_path, 'att_info.txt')
    if os.path.exists(att_info_file):
        with open(att_info_file, 'r') as f:
            content = f.read().strip()
            att_info = [a.strip() for a in content.split(',') if a.strip()]

    for f in os.listdir(ds_path):
        if f.endswith('.txt') and f != 'att_info.txt':
            seq_name = f[:-4]
            try:
                with open(os.path.join(ds_path, f), 'r') as fh:
                    vals = [int(x.strip()) for x in fh.read().strip().split(',') if x.strip()]
                att[seq_name] = vals
            except Exception:
                pass

    return att, att_info


def load_absent_data(ds_name):
    """Load absent annotations for a dataset."""
    absent = {}
    ds_path = os.path.join(ABSENT_DIR, ds_name)
    if not os.path.exists(ds_path):
        return absent
    for f in os.listdir(ds_path):
        if f.endswith('.txt'):
            seq_name = f[:-4]
            try:
                with open(os.path.join(ds_path, f), 'r') as fh:
                    vals = []
                    for line in fh.readlines():
                        line = line.strip()
                        if line:
                            vals.append(int(float(line)))
                absent[seq_name] = np.array(vals, dtype=np.float64)
            except Exception:
                pass
    return absent


def get_dataset_seqs(ds_name):
    """Get sequence list for a dataset."""
    ds_file = os.path.join(DATASETS_DIR, f'{ds_name}.txt')
    if not os.path.exists(ds_file):
        return []
    with open(ds_file, 'r') as f:
        return [l.strip() for l in f.readlines() if l.strip()]


# ============================================================
# Routes
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/status')
def api_status():
    """Get current data status."""
    return jsonify(get_data_status())


@app.route('/api/upload/datasets', methods=['POST'])
def upload_datasets():
    """Upload dataset sequence list files (zip containing .txt files)."""
    if 'file' not in request.files:
        return jsonify({'error': '未选择文件'}), 400

    file = request.files['file']
    messages = []

    try:
        tmp_dir = os.path.join(DATA_DIR, f'tmp_{uuid.uuid4().hex}')
        os.makedirs(tmp_dir, exist_ok=True)
        extract_zip_to_dir(file, tmp_dir)

        # Find txt files (may be at root or in a subfolder)
        txt_files = []
        for root, dirs, files in os.walk(tmp_dir):
            for f in files:
                if f.endswith('.txt') and not f.startswith('.'):
                    txt_files.append(os.path.join(root, f))

        for txt_file in txt_files:
            fname = os.path.basename(txt_file)
            ds_name = fname[:-4]
            dest = os.path.join(DATASETS_DIR, fname)
            shutil.copy2(txt_file, dest)
            with open(dest, 'r') as fh:
                seqs = [l.strip() for l in fh.readlines() if l.strip()]
            messages.append({'type': 'success', 'msg': f'数据集 "{ds_name}" 已上传，包含 {len(seqs)} 个视频序列。'})

        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception as e:
        messages.append({'type': 'error', 'msg': f'上传失败: {str(e)}'})

    return jsonify({'messages': messages})


@app.route('/api/upload/attributes', methods=['POST'])
def upload_attributes():
    """Upload attribute files."""
    if 'file' not in request.files:
        return jsonify({'error': '未选择文件'}), 400

    file = request.files['file']
    messages = []

    try:
        tmp_dir = os.path.join(DATA_DIR, f'tmp_{uuid.uuid4().hex}')
        os.makedirs(tmp_dir, exist_ok=True)
        extract_zip_to_dir(file, tmp_dir)

        # Find dataset folders
        for root, dirs, files in os.walk(tmp_dir):
            if files:  # Has files -> this is a dataset folder
                # Determine dataset name from directory structure
                rel = os.path.relpath(root, tmp_dir)
                parts = rel.replace('\\', '/').split('/')
                # Skip __MACOSX and hidden folders
                if any(p.startswith('.') or p == '__MACOSX' for p in parts):
                    continue

                ds_name = parts[-1] if parts[-1] != '.' else parts[-2] if len(parts) > 1 else 'unknown'
                # If only one level deep and contains txt files + att_info, this is the dataset
                has_att_info = any(f == 'att_info.txt' for f in files)
                has_txt = any(f.endswith('.txt') for f in files)

                if has_txt:
                    dest_dir = os.path.join(ATTRIBUTES_DIR, ds_name)
                    os.makedirs(dest_dir, exist_ok=True)
                    seq_files = []
                    for f in files:
                        if f.endswith('.txt') and not f.startswith('.'):
                            shutil.copy2(os.path.join(root, f), os.path.join(dest_dir, f))
                            if f != 'att_info.txt':
                                seq_files.append(f[:-4])

                    msgs = validate_upload('属性文件', ds_name, seq_files)
                    messages.extend(msgs)
                    if has_att_info:
                        messages.append({'type': 'info', 'msg': f'数据集 "{ds_name}" 的属性信息文件已上传。'})

        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception as e:
        messages.append({'type': 'error', 'msg': f'上传失败: {str(e)}'})

    return jsonify({'messages': messages})


@app.route('/api/upload/groundtruth', methods=['POST'])
def upload_groundtruth():
    """Upload ground truth files."""
    if 'file' not in request.files:
        return jsonify({'error': '未选择文件'}), 400

    file = request.files['file']
    messages = []

    try:
        tmp_dir = os.path.join(DATA_DIR, f'tmp_{uuid.uuid4().hex}')
        os.makedirs(tmp_dir, exist_ok=True)
        extract_zip_to_dir(file, tmp_dir)

        # Find dataset folders containing txt files
        for root, dirs, files in os.walk(tmp_dir):
            txt_files = [f for f in files if f.endswith('.txt') and not f.startswith('.')]
            if txt_files:
                rel = os.path.relpath(root, tmp_dir)
                parts = rel.replace('\\', '/').split('/')
                if any(p.startswith('.') or p == '__MACOSX' for p in parts):
                    continue

                ds_name = parts[-1] if parts[-1] != '.' else parts[-2] if len(parts) > 1 else 'unknown'
                dest_dir = os.path.join(GT_DIR, ds_name)
                os.makedirs(dest_dir, exist_ok=True)

                seq_files = []
                for f in txt_files:
                    shutil.copy2(os.path.join(root, f), os.path.join(dest_dir, f))
                    seq_files.append(f[:-4])

                msgs = validate_upload('GroundTruth', ds_name, seq_files)
                messages.extend(msgs)

        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception as e:
        messages.append({'type': 'error', 'msg': f'上传失败: {str(e)}'})

    return jsonify({'messages': messages})


@app.route('/api/upload/absent', methods=['POST'])
def upload_absent():
    """Upload absent annotation files."""
    if 'file' not in request.files:
        return jsonify({'error': '未选择文件'}), 400

    file = request.files['file']
    messages = []

    try:
        tmp_dir = os.path.join(DATA_DIR, f'tmp_{uuid.uuid4().hex}')
        os.makedirs(tmp_dir, exist_ok=True)
        extract_zip_to_dir(file, tmp_dir)

        for root, dirs, files in os.walk(tmp_dir):
            txt_files = [f for f in files if f.endswith('.txt') and not f.startswith('.')]
            if txt_files:
                rel = os.path.relpath(root, tmp_dir)
                parts = rel.replace('\\', '/').split('/')
                if any(p.startswith('.') or p == '__MACOSX' for p in parts):
                    continue

                ds_name = parts[-1] if parts[-1] != '.' else parts[-2] if len(parts) > 1 else 'unknown'
                dest_dir = os.path.join(ABSENT_DIR, ds_name)
                os.makedirs(dest_dir, exist_ok=True)

                seq_files = []
                for f in txt_files:
                    shutil.copy2(os.path.join(root, f), os.path.join(dest_dir, f))
                    seq_files.append(f[:-4])

                msgs = validate_upload('缺失标注', ds_name, seq_files)
                messages.extend(msgs)

        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception as e:
        messages.append({'type': 'error', 'msg': f'上传失败: {str(e)}'})

    return jsonify({'messages': messages})


@app.route('/api/upload/results', methods=['POST'])
def upload_results():
    """Upload tracking results."""
    if 'file' not in request.files:
        return jsonify({'error': '未选择文件'}), 400

    file = request.files['file']
    messages = []

    try:
        tmp_dir = os.path.join(DATA_DIR, f'tmp_{uuid.uuid4().hex}')
        os.makedirs(tmp_dir, exist_ok=True)
        extract_zip_to_dir(file, tmp_dir)

        # Structure: algorithm_name/dataset_name/sequence.txt
        # Find the top-level directories (algorithms)
        # But the zip might have an extra wrapper folder
        top_dirs = [d for d in os.listdir(tmp_dir)
                    if os.path.isdir(os.path.join(tmp_dir, d)) and not d.startswith('.')]

        # Check if top_dirs contain dataset subdirectories directly, or algorithm subdirectories
        for alg_candidate in top_dirs:
            alg_path = os.path.join(tmp_dir, alg_candidate)
            sub_items = os.listdir(alg_path)
            sub_dirs = [d for d in sub_items if os.path.isdir(os.path.join(alg_path, d)) and not d.startswith('.')]
            sub_txts = [f for f in sub_items if f.endswith('.txt') and not f.startswith('.')]

            if sub_dirs and not sub_txts:
                # This might be algorithm folder containing dataset folders
                # Check if subdirs contain txt files
                first_sub = os.path.join(alg_path, sub_dirs[0])
                has_txt = any(f.endswith('.txt') for f in os.listdir(first_sub) if os.path.isfile(os.path.join(first_sub, f)))

                if has_txt:
                    # alg_candidate is algorithm name
                    for ds_dir in sub_dirs:
                        ds_path_src = os.path.join(alg_path, ds_dir)
                        dest_dir = os.path.join(RESULTS_DIR, alg_candidate, ds_dir)
                        os.makedirs(dest_dir, exist_ok=True)

                        seq_files = []
                        time_files = []
                        for f in os.listdir(ds_path_src):
                            if f.endswith('.txt') and not f.startswith('.'):
                                shutil.copy2(os.path.join(ds_path_src, f), os.path.join(dest_dir, f))
                                if f.endswith('_time.txt'):
                                    time_files.append(f.replace('_time.txt', ''))
                                else:
                                    seq_files.append(f[:-4])

                        msgs = validate_upload(f'跟踪结果(算法:{alg_candidate})', ds_dir, seq_files)
                        messages.extend(msgs)
                        if time_files:
                            messages.append({'type': 'info',
                                             'msg': f'算法 "{alg_candidate}" 在数据集 "{ds_dir}" 上有 {len(time_files)} 个时间文件。'})
                else:
                    # sub_dirs might be algorithms (extra wrapper)
                    for alg_name in sub_dirs:
                        alg_inner = os.path.join(alg_path, alg_name)
                        for ds_dir in os.listdir(alg_inner):
                            ds_path_src = os.path.join(alg_inner, ds_dir)
                            if not os.path.isdir(ds_path_src):
                                continue
                            dest_dir = os.path.join(RESULTS_DIR, alg_name, ds_dir)
                            os.makedirs(dest_dir, exist_ok=True)

                            seq_files = []
                            for f in os.listdir(ds_path_src):
                                if f.endswith('.txt') and not f.startswith('.'):
                                    shutil.copy2(os.path.join(ds_path_src, f), os.path.join(dest_dir, f))
                                    if not f.endswith('_time.txt'):
                                        seq_files.append(f[:-4])
                            msgs = validate_upload(f'跟踪结果(算法:{alg_name})', ds_dir, seq_files)
                            messages.extend(msgs)

            elif sub_txts:
                # This is a dataset folder directly (single algorithm structure)
                messages.append({'type': 'warning',
                                 'msg': f'目录 "{alg_candidate}" 直接包含txt文件，请确认文件结构是否正确(算法/数据集/序列.txt)。'})

        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception as e:
        messages.append({'type': 'error', 'msg': f'上传失败: {str(e)}'})
        traceback.print_exc()

    return jsonify({'messages': messages})


@app.route('/api/delete', methods=['POST'])
def delete_data():
    """Delete selected data."""
    data = request.json
    data_type = data.get('type')
    items = data.get('items', [])
    messages = []

    try:
        if data_type == 'datasets':
            for item in items:
                fp = os.path.join(DATASETS_DIR, f'{item}.txt')
                if os.path.exists(fp):
                    os.remove(fp)
                    messages.append({'type': 'success', 'msg': f'数据集 "{item}" 已删除。'})

        elif data_type == 'attributes':
            for item in items:
                fp = os.path.join(ATTRIBUTES_DIR, item)
                if os.path.exists(fp):
                    shutil.rmtree(fp)
                    messages.append({'type': 'success', 'msg': f'数据集 "{item}" 的属性数据已删除。'})

        elif data_type == 'groundtruth':
            for item in items:
                fp = os.path.join(GT_DIR, item)
                if os.path.exists(fp):
                    shutil.rmtree(fp)
                    messages.append({'type': 'success', 'msg': f'数据集 "{item}" 的GroundTruth已删除。'})

        elif data_type == 'absent':
            for item in items:
                fp = os.path.join(ABSENT_DIR, item)
                if os.path.exists(fp):
                    shutil.rmtree(fp)
                    messages.append({'type': 'success', 'msg': f'数据集 "{item}" 的缺失标注已删除。'})

        elif data_type == 'tracking_results':
            for item in items:
                # item can be "algorithm_name" or "algorithm_name/dataset_name"
                parts = item.split('/')
                if len(parts) == 1:
                    fp = os.path.join(RESULTS_DIR, parts[0])
                    if os.path.exists(fp):
                        shutil.rmtree(fp)
                        messages.append({'type': 'success', 'msg': f'算法 "{parts[0]}" 的全部结果已删除。'})
                elif len(parts) == 2:
                    fp = os.path.join(RESULTS_DIR, parts[0], parts[1])
                    if os.path.exists(fp):
                        shutil.rmtree(fp)
                        messages.append({'type': 'success', 'msg': f'算法 "{parts[0]}" 在数据集 "{parts[1]}" 上的结果已删除。'})

    except Exception as e:
        messages.append({'type': 'error', 'msg': f'删除失败: {str(e)}'})

    return jsonify({'messages': messages})


@app.route('/api/evaluate', methods=['POST'])
def evaluate():
    """Run evaluation with selected methods, datasets, and algorithms."""
    data = request.json
    datasets = data.get('datasets', [])
    algorithms = data.get('algorithms', [])
    methods = data.get('methods', ['otb', 'ortrack', 'lasot', 'lasot_nonnorm'])
    dataset_type_map = data.get('dataset_types', {})  # e.g., {'uav123': 'uav'}

    all_results = {}

    try:
        for ds_name in datasets:
            gt = load_groundtruth(ds_name)
            seqs = get_dataset_seqs(ds_name)
            absent = load_absent_data(ds_name)
            ds_type = dataset_type_map.get(ds_name, 'default')

            # Collect tracking results for selected algorithms
            tracking_results = {}
            time_data_all = {}
            for alg in algorithms:
                tr = load_tracking_data(alg, ds_name)
                if tr:
                    tracking_results[alg] = tr
                td = load_time_data(alg, ds_name)
                if td:
                    time_data_all[alg] = td

            if not tracking_results or not gt:
                continue

            ds_results = {}

            if 'otb' in methods:
                ds_results['OTB'] = otb_evaluate(tracking_results, gt, seqs)

            if 'ortrack' in methods:
                ds_results['ORTRACK'] = ortrack_evaluate(
                    tracking_results, gt, seqs, ds_type, absent, time_data_all)

            if 'lasot' in methods:
                ds_results['LASOT'] = lasot_evaluate(
                    tracking_results, gt, seqs, absent, norm_dst=True)

            if 'lasot_nonnorm' in methods:
                ds_results['LASOT_NONNORM'] = lasot_evaluate(
                    tracking_results, gt, seqs, absent, norm_dst=False)

            all_results[ds_name] = ds_results

    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

    return jsonify({'results': all_results})


@app.route('/api/evaluate_attributes', methods=['POST'])
def evaluate_attributes():
    """Run attribute-based evaluation."""
    try:
        data = request.json
        ds_name = data.get('dataset')
        algorithms = data.get('algorithms', [])
        methods = data.get('methods', ['otb', 'ortrack', 'lasot', 'lasot_nonnorm'])
        ds_type = data.get('dataset_type', 'default')

        gt = load_groundtruth(ds_name)
        seqs = get_dataset_seqs(ds_name)
        absent = load_absent_data(ds_name)
        attributes, att_info = load_attributes(ds_name)

        tracking_results = {}
        for alg in algorithms:
            tr = load_tracking_data(alg, ds_name)
            if tr:
                tracking_results[alg] = tr

        if not tracking_results or not gt or not att_info:
            return jsonify({'error': '数据不完整，请检查是否上传了GT、跟踪结果和属性文件。'}), 400

        all_results = {}

        if 'otb' in methods:
            all_results['OTB'] = otb_evaluate_per_attribute(tracking_results, gt, seqs, attributes, att_info)

        if 'ortrack' in methods:
            all_results['ORTRACK'] = ortrack_evaluate_per_attribute(
                tracking_results, gt, seqs, attributes, att_info, ds_type, absent)

        if 'lasot' in methods:
            all_results['LASOT'] = lasot_evaluate_per_attribute(
                tracking_results, gt, seqs, attributes, att_info, absent, norm_dst=True)

        if 'lasot_nonnorm' in methods:
            all_results['LASOT_NONNORM'] = lasot_evaluate_per_attribute(
                tracking_results, gt, seqs, attributes, att_info, absent, norm_dst=False)

        return jsonify({'results': all_results, 'att_info': att_info})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': f'属性评估失败: {str(e)}'}), 500


@app.route('/api/plot/curves', methods=['POST'])
@safe_plot
def plot_curves():
    """Generate success/precision/norm_precision plots in OTB style."""
    data = request.json
    plot_type = data.get('plot_type', 'success')  # success, precision, norm_precision
    metric_source = data.get('metric_source', 'OTB')  # OTB, ORTRACK, LASOT, LASOT_NONNORM
    results = data.get('results', {})  # {tracker_name: {success_curve, ...}}
    colors = data.get('colors', {})
    font_size = data.get('font_size', 16)
    legend_size = data.get('legend_size', 10)
    title = data.get('title', '')
    line_width = data.get('line_width', 4)
    # New: explicit curve/score/threshold keys from frontend metric config
    curve_key = data.get('curve_key', None)
    score_key = data.get('score_key', None)
    thresh_key = data.get('thresh_key', None)
    rank_type = data.get('rank_type', 'mean')  # 'mean' for AUC-style, 'idx' for threshold-style
    rank_idx = data.get('rank_idx', 20)
    dpi = data.get('dpi', 200)
    line_styles_map = data.get('line_styles', {})  # {tracker_name: '--'}
    line_widths_map = data.get('line_widths', {})  # {tracker_name: 2}

    default_colors = [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [1, 0, 1],
        [0, 1, 1], [0.5, 0.5, 0.5], [136/255, 0, 21/255],
        [255/255, 127/255, 39/255], [0, 162/255, 232/255],
        [163/255, 73/255, 164/255]
    ]
    line_styles = ['-', '--', '-.', ':']

    fig, ax = plt.subplots(figsize=(8, 6))

    # Determine curve and label keys based on explicit params or defaults
    if curve_key is None:
        if plot_type == 'success':
            curve_key = 'success_curve'
            thresh_key = 'threshold_overlap'
        elif plot_type == 'precision':
            curve_key = 'precision_curve'
            thresh_key = 'threshold_error'
        elif plot_type == 'norm_precision':
            curve_key = 'norm_precision_curve'
            thresh_key = 'threshold_center_norm'
        else:
            curve_key = 'success_curve'
            thresh_key = 'threshold_overlap'

    if plot_type == 'success':
        xlabel = 'Overlap threshold'
        ylabel = 'Success rate'
    else:
        # Determine based on thresh_key
        if thresh_key in ['threshold_center_norm', 'threshold_error'] and metric_source in ['LASOT']:
            xlabel = 'Location error threshold (normalized)'
            ylabel = 'Precision'
        elif thresh_key == 'threshold_center_norm':
            xlabel = 'Location error threshold (normalized)'
            ylabel = 'Distance Precision [%]'
        else:
            xlabel = 'Location error threshold [pixels]'
            ylabel = 'Precision'

    # Sort trackers by score (descending)
    tracker_scores = []
    for trk_name, trk_data in results.items():
        if curve_key not in trk_data:
            continue
        curve = np.array(trk_data[curve_key])
        # Compute ranking score
        if score_key and score_key in trk_data:
            score = trk_data[score_key]
        elif rank_type == 'mean':
            score = curve.mean()
        elif rank_type == 'idx':
            score = curve[rank_idx] if rank_idx < len(curve) else 0
        else:
            score = curve.mean()
        tracker_scores.append((trk_name, score, trk_data))
    tracker_scores.sort(key=lambda x: x[1], reverse=True)

    for i, (trk_name, score, trk_data) in enumerate(tracker_scores):
        curve = np.array(trk_data[curve_key])
        if thresh_key and thresh_key in trk_data:
            thresholds = np.array(trk_data[thresh_key])
        else:
            thresholds = np.linspace(0, 1, len(curve))

        color = colors.get(trk_name, default_colors[i % len(default_colors)])
        ls = line_styles_map.get(trk_name, line_styles[(i // len(default_colors)) % len(line_styles)])
        lw = line_widths_map.get(trk_name, line_width)

        label = f'{trk_name} [{score:.3f}]'
        ax.plot(thresholds, curve, color=color, linewidth=lw, linestyle=ls, label=label)

    ax.set_xlabel(xlabel, fontsize=font_size)
    ax.set_ylabel(ylabel, fontsize=font_size)
    disp_score = score_key or ('AUC' if rank_type == 'mean' else f'@{rank_idx}')
    ax.set_title(title or f'{plot_type.replace("_", " ").title()} Plot ({metric_source} - {disp_score})', fontsize=font_size)
    ax.grid(True, linestyle='-.')
    ax.tick_params(labelsize=font_size - 2)

    if plot_type == 'success':
        ax.set_xlim(0, 1)
    elif thresh_key == 'threshold_center_norm' or (thresh_key == 'threshold_error' and metric_source == 'LASOT'):
        ax.set_xlim(0, 0.5)
    elif plot_type in ('precision', 'norm_precision'):
        ax.set_xlim(0, 50)

    ax.legend(fontsize=legend_size, loc='best')
    fig.tight_layout()

    # Save to buffer
    plot_id = uuid.uuid4().hex
    plot_path = os.path.join(PLOTS_DIR, f'{plot_id}.png')
    fig.savefig(plot_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    return jsonify({'plot_url': f'/plots/{plot_id}.png', 'plot_id': plot_id})


@app.route('/api/plot/attribute_curves', methods=['POST'])
@safe_plot
def plot_attribute_curves():
    """Generate per-attribute success/precision plots."""
    data = request.json
    plot_type = data.get('plot_type', 'success')
    metric_source = data.get('metric_source', 'OTB')
    att_results = data.get('results', {})  # {att_name: {trackers: {trk: {curves...}}, num_seqs: N}}
    colors = data.get('colors', {})
    font_size = data.get('font_size', 16)
    legend_size = data.get('legend_size', 10)
    line_width = data.get('line_width', 4)
    selected_attributes = data.get('selected_attributes', list(att_results.keys()))
    # Explicit curve/score/threshold keys from frontend metric config
    curve_key = data.get('curve_key', None)
    score_key = data.get('score_key', None)
    thresh_key = data.get('thresh_key', None)
    rank_type = data.get('rank_type', 'mean')
    rank_idx = data.get('rank_idx', 20)
    dpi = data.get('dpi', 200)
    custom_title = data.get('title', '')
    line_styles_map = data.get('line_styles', {})
    line_widths_map = data.get('line_widths', {})

    default_colors = [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [1, 0, 1],
        [0, 1, 1], [0.5, 0.5, 0.5], [136/255, 0, 21/255],
        [255/255, 127/255, 39/255], [0, 162/255, 232/255],
        [163/255, 73/255, 164/255]
    ]
    line_styles = ['-', '--', '-.', ':']

    plot_ids = []

    for att_name in selected_attributes:
        if att_name not in att_results:
            continue
        att_data = att_results[att_name]
        trackers = att_data.get('trackers', {})
        num_seqs = att_data.get('num_seqs', 0)

        if not trackers:
            continue

        fig, ax = plt.subplots(figsize=(8, 6))

        # Determine curve and axis labels from explicit config or defaults
        ck = curve_key
        tk = thresh_key
        if ck is None:
            if plot_type == 'success':
                ck = 'success_curve'
            else:
                ck = 'precision_curve'

        if plot_type == 'success':
            if tk is None:
                tk = 'threshold_overlap'
            thresh = np.arange(0, 1.05, 0.05)
            xlabel = 'Overlap threshold'
            ylabel = 'Success rate'
        else:
            if tk == 'threshold_center_norm':
                thresh = np.arange(0, 51, dtype=np.float64) / 100.0
                xlabel = 'Location error threshold (normalized)'
                ylabel = 'Distance Precision [%]'
            elif metric_source in ['LASOT'] and tk == 'threshold_error':
                thresh = np.arange(0, 51, dtype=np.float64) / 100.0
                xlabel = 'Location error threshold (normalized)'
                ylabel = 'Precision'
            else:
                if tk is None:
                    tk = 'threshold_error'
                thresh = np.arange(0, 51, dtype=np.float64)
                xlabel = 'Location error threshold [pixels]'
                ylabel = 'Precision'

        tracker_scores = []
        for trk_name, trk_data in trackers.items():
            if ck in trk_data:
                curve = np.array(trk_data[ck])
                # Compute ranking score
                if score_key and score_key in trk_data:
                    score = trk_data[score_key]
                elif rank_type == 'mean':
                    score = curve.mean()
                elif rank_type == 'idx':
                    score = curve[rank_idx] if rank_idx < len(curve) else 0
                else:
                    score = curve.mean()
                tracker_scores.append((trk_name, score, curve))
        tracker_scores.sort(key=lambda x: x[1], reverse=True)

        for i, (trk_name, score, curve) in enumerate(tracker_scores):
            color = colors.get(trk_name, default_colors[i % len(default_colors)])
            ls = line_styles_map.get(trk_name, line_styles[(i // len(default_colors)) % len(line_styles)])
            lw = line_widths_map.get(trk_name, line_width)
            t = thresh[:len(curve)]
            label = f'{trk_name} [{score:.3f}]'
            ax.plot(t, curve, color=color, linewidth=lw, linestyle=ls, label=label)

        title_text = f'{plot_type.replace("_", " ").title()} - {att_name} ({num_seqs})'
        disp_score = score_key or ('AUC' if rank_type == 'mean' else f'@{rank_idx}')
        title_text = custom_title + ' - ' + att_name + f' ({num_seqs})' if custom_title else f'{disp_score} - {att_name} ({num_seqs})'
        ax.set_xlabel(xlabel, fontsize=font_size)
        ax.set_ylabel(ylabel, fontsize=font_size)
        ax.set_title(title_text, fontsize=font_size)
        ax.grid(True, linestyle='-.')
        ax.tick_params(labelsize=font_size - 2)

        if plot_type == 'success':
            ax.set_xlim(0, 1)
        elif tk == 'threshold_center_norm' or (tk == 'threshold_error' and metric_source == 'LASOT'):
            ax.set_xlim(0, 0.5)
        else:
            ax.set_xlim(0, 50)

        ax.legend(fontsize=legend_size, loc='best')
        fig.tight_layout()

        plot_id = uuid.uuid4().hex
        plot_path = os.path.join(PLOTS_DIR, f'{plot_id}.png')
        fig.savefig(plot_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        plot_ids.append({'att_name': att_name, 'plot_url': f'/plots/{plot_id}.png', 'plot_id': plot_id})

    return jsonify({'plots': plot_ids})


@app.route('/api/plot/radar', methods=['POST'])
@safe_plot
def plot_radar():
    """Generate radar chart for attribute-based metrics."""
    data = request.json
    metric_type = data.get('metric_type', 'AUC')  # AUC, Success@0.5, Precision@20, etc.
    att_results = data.get('results', {})
    colors = data.get('colors', {})
    font_size = data.get('font_size', 14)
    legend_size = data.get('legend_size', 10)
    selected_attributes = data.get('selected_attributes', list(att_results.keys()))
    selected_trackers = data.get('selected_trackers', [])
    dpi = data.get('dpi', 200)
    custom_title = data.get('title', '')

    default_colors = [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [1, 0, 1],
        [0, 1, 1], [0.5, 0.5, 0.5], [136/255, 0, 21/255],
    ]

    # Collect data
    attributes = [a for a in selected_attributes if a in att_results]
    if not attributes:
        return jsonify({'error': 'No attributes selected'}), 400

    # Get all trackers
    all_trackers = set()
    for att_name in attributes:
        if 'trackers' in att_results[att_name]:
            all_trackers.update(att_results[att_name]['trackers'].keys())

    if selected_trackers:
        trackers = [t for t in selected_trackers if t in all_trackers]
    else:
        trackers = sorted(all_trackers)

    if not trackers:
        return jsonify({'error': 'No trackers found'}), 400

    # Build radar data
    angles = np.linspace(0, 2 * np.pi, len(attributes), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    for i, trk_name in enumerate(trackers):
        values = []
        for att_name in attributes:
            trk_data = att_results.get(att_name, {}).get('trackers', {}).get(trk_name, {})
            val = trk_data.get(metric_type, 0)
            values.append(val)
        values += values[:1]

        color = colors.get(trk_name, default_colors[i % len(default_colors)])
        ax.plot(angles, values, 'o-', color=color, linewidth=2, label=trk_name)
        ax.fill(angles, values, color=color, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(attributes, fontsize=font_size - 2)
    title_text = custom_title if custom_title else f'Radar Chart - {metric_type}'
    ax.set_title(title_text, fontsize=font_size, pad=20)
    ax.legend(fontsize=legend_size, loc='upper right', bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()

    plot_id = uuid.uuid4().hex
    plot_path = os.path.join(PLOTS_DIR, f'{plot_id}.png')
    fig.savefig(plot_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    return jsonify({'plot_url': f'/plots/{plot_id}.png', 'plot_id': plot_id})


@app.route('/api/plot/iou', methods=['POST'])
@safe_plot
def plot_iou():
    """Generate per-frame IoU plots."""
    data = request.json
    ds_name = data.get('dataset')
    seq_name = data.get('sequence')
    algorithms = data.get('algorithms', [])
    colors = data.get('colors', {})
    font_size = data.get('font_size', 14)
    legend_size = data.get('legend_size', 10)
    dpi = data.get('dpi', 200)
    custom_title = data.get('title', '')
    line_styles_map = data.get('line_styles', {})
    line_widths_map = data.get('line_widths', {})

    default_colors = [
        [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [1, 0, 1],
        [0, 1, 1], [0.5, 0.5, 0.5], [136/255, 0, 21/255],
    ]

    gt = load_groundtruth(ds_name)
    if seq_name not in gt:
        return jsonify({'error': f'GroundTruth not found for sequence "{seq_name}"'}), 400

    anno = gt[seq_name]
    fig, ax = plt.subplots(figsize=(12, 4))

    for i, alg in enumerate(algorithms):
        tr = load_tracking_data(alg, ds_name)
        if seq_name not in tr:
            continue
        pred = tr[seq_name]
        iou = compute_iou_per_frame(pred, anno)
        color = colors.get(alg, default_colors[i % len(default_colors)])
        ls = line_styles_map.get(alg, '-')
        lw = line_widths_map.get(alg, 1.5)
        ax.plot(range(len(iou)), iou, color=color, linewidth=lw, linestyle=ls, label=f'{alg} (avg:{np.mean(iou):.3f})')

    ax.set_xlabel('Frame', fontsize=font_size)
    ax.set_ylabel('IoU', fontsize=font_size)
    title_text = custom_title if custom_title else f'IoU - {ds_name}/{seq_name}'
    ax.set_title(title_text, fontsize=font_size)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle='-.')
    ax.legend(fontsize=legend_size, loc='best')
    fig.tight_layout()

    plot_id = uuid.uuid4().hex
    plot_path = os.path.join(PLOTS_DIR, f'{plot_id}.png')
    fig.savefig(plot_path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)

    return jsonify({'plot_url': f'/plots/{plot_id}.png', 'plot_id': plot_id})


@app.route('/api/plot/visualize_frames', methods=['POST'])
@safe_plot
def visualize_frames():
    """Visualize tracking results on video frames."""
    data = request.json
    ds_name = data.get('dataset')
    seq_name = data.get('sequence')
    algorithms = data.get('algorithms', [])
    colors = data.get('colors', {})
    frame_dir = data.get('frame_dir', '')
    save_dir = data.get('save_dir', '')
    show_gt = data.get('show_gt', True)

    if not frame_dir or not save_dir:
        return jsonify({'error': '请提供帧文件目录和保存目录'}), 400

    if not os.path.exists(frame_dir):
        return jsonify({'error': f'帧文件目录不存在: {frame_dir}'}), 400

    os.makedirs(save_dir, exist_ok=True)

    gt = load_groundtruth(ds_name)
    anno = gt.get(seq_name)

    # Load frame images
    img_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    frames = sorted([f for f in os.listdir(frame_dir)
                     if os.path.splitext(f)[1].lower() in img_exts])

    if not frames:
        return jsonify({'error': '未找到帧图片文件'}), 400

    default_colors_vis = {
        'GT': (0, 255, 0),
    }
    default_color_list = [
        (255, 0, 0), (0, 0, 255), (255, 0, 255), (0, 255, 255),
        (255, 128, 0), (128, 0, 255), (255, 255, 0)
    ]

    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return jsonify({'error': 'PIL not available'}), 500

    # Load tracking results
    tracker_rects = {}
    for alg in algorithms:
        tr = load_tracking_data(alg, ds_name)
        if seq_name in tr:
            tracker_rects[alg] = tr[seq_name]

    count = 0
    for frame_idx, frame_file in enumerate(frames):
        img = Image.open(os.path.join(frame_dir, frame_file)).convert('RGB')
        draw = ImageDraw.Draw(img)

        # Draw GT
        if show_gt and anno is not None and frame_idx < len(anno):
            box = anno[frame_idx]
            if not np.any(np.isnan(box)) and box[2] > 0 and box[3] > 0:
                x, y, w, h = box
                draw.rectangle([x, y, x + w, y + h], outline=(0, 255, 0), width=2)
                draw.text((x, y - 12), 'GT', fill=(0, 255, 0))

        # Draw tracker results
        for i, (alg, rects) in enumerate(tracker_rects.items()):
            if frame_idx < len(rects):
                box = rects[frame_idx]
                if not np.any(np.isnan(box)) and box[2] > 0 and box[3] > 0:
                    color_float = colors.get(alg, [c / 255.0 for c in default_color_list[i % len(default_color_list)]])
                    if isinstance(color_float[0], float) and max(color_float) <= 1.0:
                        color = tuple(int(c * 255) for c in color_float)
                    else:
                        color = tuple(int(c) for c in color_float)
                    x, y, w, h = box
                    draw.rectangle([x, y, x + w, y + h], outline=color, width=2)
                    draw.text((x, y - 12), alg, fill=color)

        img.save(os.path.join(save_dir, frame_file))
        count += 1

    return jsonify({'message': f'已保存 {count} 帧可视化图像到 {save_dir}', 'count': count})


@app.route('/plots/<path:filename>')
def serve_plot(filename):
    return send_from_directory(PLOTS_DIR, filename)


@app.route('/api/download/plot/<plot_id>')
def download_plot(plot_id):
    """Download a generated plot."""
    plot_path = os.path.join(PLOTS_DIR, f'{plot_id}.png')
    if os.path.exists(plot_path):
        return send_file(plot_path, as_attachment=True, download_name=f'plot_{plot_id}.png')
    return jsonify({'error': 'Plot not found'}), 404


@app.route('/api/download/table', methods=['POST'])
def download_table():
    """Download evaluation results as CSV."""
    data = request.json
    results = data.get('results', {})
    filename = data.get('filename', 'results.csv')

    lines = []
    for ds_name, methods in results.items():
        for method_name, trackers in methods.items():
            for tracker_name, metrics in trackers.items():
                row = [ds_name, method_name, tracker_name]
                if not lines:
                    header = ['Dataset', 'Method', 'Tracker']
                    header.extend([k for k in metrics.keys() if not k.endswith('_curve') and not k.startswith('threshold')])
                    lines.append(','.join(header))
                row.extend([str(v) for k, v in metrics.items() if not k.endswith('_curve') and not k.startswith('threshold')])
                lines.append(','.join(row))

    csv_content = '\n'.join(lines)
    buf = io.BytesIO(csv_content.encode('utf-8-sig'))
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name=filename, mimetype='text/csv')


@app.route('/api/get_sequences', methods=['POST'])
def get_sequences():
    """Get sequences for a dataset that have both GT and tracking results."""
    data = request.json
    ds_name = data.get('dataset')
    algorithms = data.get('algorithms', [])

    seqs = get_dataset_seqs(ds_name)
    gt = load_groundtruth(ds_name)

    available_seqs = []
    for seq in seqs:
        if seq in gt:
            has_result = False
            for alg in algorithms:
                tr = load_tracking_data(alg, ds_name)
                if seq in tr:
                    has_result = True
                    break
            if has_result:
                available_seqs.append(seq)

    return jsonify({'sequences': available_seqs})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
