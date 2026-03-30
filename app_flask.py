"""
空间音频感知建模系统 - Flask Web API

RESTful API 服务，提供：
1. 音频上传和管理
2. 比较数据管理
3. 模型训练和预测
4. 结果查询和可视化
"""

from flask import Flask, render_template, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import os

# Limit thread usage to avoid OpenMP mutex init errors on macOS
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_MAX_THREADS', '1')

# Set matplotlib to use non-GUI backend BEFORE importing matplotlib/seaborn
import matplotlib
matplotlib.use('Agg')  # Use Agg backend (non-interactive, no GUI)

import json
import tempfile
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime
import uuid
import threading
import re
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge

# Import custom modules
from main_pipeline import (
    SpatialAudioPerceptualSystem,
    load_comparison_matrices,
    build_pairwise_delta_labels,
)
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLPTrainer, PerceptualMLP
from pairwise_differential_mlp import PairwiseDifferentialMLPTrainer
import torch
from visualization import AESVisualization

# Further limit torch intraop threads
torch.set_num_threads(1)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = Path('uploads')
RESULTS_FOLDER = Path('results')
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create directories
UPLOAD_FOLDER.mkdir(exist_ok=True)
RESULTS_FOLDER.mkdir(exist_ok=True)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Store active sessions
SESSIONS = {}


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    """Return JSON when uploaded file exceeds configured max size."""
    max_mb = int(MAX_FILE_SIZE / (1024 * 1024))
    return jsonify({'error': f'文件过大，单个文件最大允许 {max_mb}MB'}), 413


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


class AnalysisSession:
    """Manage analysis session"""
    
    def __init__(self, session_id):
        self.session_id = session_id
        self.created_at = datetime.now()
        self.status = 'initialized'
        self.audio_files = []
        self.comparison_data = None
        self.results = None
        self.error = None
        self.progress = 0
        self.stage = 'initialized'
        self.status_message = '准备中...'
        self.files_processed = 0
        self.files_total = 0
        self.feature_reuse_status = 'disabled'
        self.objective_features_uploaded = False
        self.objective_feature_count = 0
        
        # Create session directory
        self.work_dir = UPLOAD_FOLDER / session_id
        self.work_dir.mkdir(exist_ok=True)
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'session_id': self.session_id,
            'created_at': self.created_at.isoformat(),
            'status': self.status,
            'stage': self.stage,
            'progress': self.progress,
            'status_message': self.status_message,
            'files_processed': self.files_processed,
            'files_total': self.files_total,
            'feature_reuse_status': self.feature_reuse_status,
            'objective_features_uploaded': self.objective_features_uploaded,
            'objective_feature_count': self.objective_feature_count,
            'n_audio_files': len(self.audio_files),
            'n_comparisons': len(self.comparison_data) if self.comparison_data is not None else 0,
            'error': self.error,
            'has_results': self.results is not None
        }


def update_session_progress(session, progress=None, *, stage=None, message=None, files_processed=None, files_total=None):
    """Update session progress metadata exposed to the frontend."""
    if progress is not None:
        session.progress = int(progress)
    if stage is not None:
        session.stage = stage
    if message is not None:
        session.status_message = message
    if files_processed is not None:
        session.files_processed = int(files_processed)
    if files_total is not None:
        session.files_total = int(files_total)


# ==================== API Endpoints ====================

@app.route('/api/health', methods=['GET'])
def health():
    """Health check"""
    return jsonify({
        'status': 'ok',
        'version': '3.0.0',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/session/create', methods=['POST'])
def create_session():
    """Create new analysis session"""
    session_id = str(uuid.uuid4())[:8]
    session = AnalysisSession(session_id)
    SESSIONS[session_id] = session
    
    logger.info(f"Created session: {session_id}")
    
    return jsonify({
        'session_id': session_id,
        'status': 'created'
    })


@app.route('/api/session/<session_id>', methods=['GET'])
def get_session(session_id):
    """Get session info"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    return jsonify(session.to_dict())


@app.route('/api/session/<session_id>/upload-audio', methods=['POST'])
def upload_audio(session_id):
    """Upload audio file"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No filename'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'File type not allowed'}), 400
    
    session = SESSIONS[session_id]

    try:
        session.work_dir.mkdir(parents=True, exist_ok=True)

        desired_index = None
        match = re.search(r"sample[_-]?(\d+)", file.filename, re.IGNORECASE)
        if match:
            desired_index = int(match.group(1))

        existing_ids = {item['id'] for item in session.audio_files}
        if desired_index is not None and desired_index not in existing_ids:
            file_id = desired_index
        else:
            file_id = 0
            while file_id in existing_ids:
                file_id += 1

        raw_filename = secure_filename(file.filename)
        if not raw_filename:
            return jsonify({'error': '文件名无效，请重命名后重试'}), 400

        filename = secure_filename(f"sample_{file_id:03d}_{raw_filename}")
        filepath = session.work_dir / filename

        file.save(filepath)

        session.audio_files.append({
            'id': file_id,
            'filename': filename,
            'filepath': str(filepath),
            'size': os.path.getsize(filepath),
            'uploaded_at': datetime.now().isoformat()
        })

        session.audio_files = sorted(session.audio_files, key=lambda item: item['id'])

        logger.info(f"Uploaded audio: {session_id}/{filename}")

        return jsonify({
            'status': 'uploaded',
            'id': file_id,
            'filename': filename
        })
    except OSError as e:
        logger.exception(f"Failed to save uploaded audio for session {session_id}")
        return jsonify({'error': f'保存文件失败: {str(e)}'}), 500
    except Exception as e:
        logger.exception(f"Unexpected upload error for session {session_id}")
        return jsonify({'error': f'音频上传失败: {str(e)}'}), 500


@app.route('/api/session/<session_id>/audio-files', methods=['GET'])
def list_audio_files(session_id):
    """List uploaded audio files"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    return jsonify({
        'audio_files': session.audio_files,
        'count': len(session.audio_files)
    })


@app.route('/api/session/<session_id>/comparison-data', methods=['POST'])
def upload_comparison_data(session_id):
    """Upload comparison data CSV"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    try:
        df = pd.read_csv(file)
        
        # Validate structure
        required_cols = ['dimension', 'sample_i', 'sample_j', 'result']
        if not all(col in df.columns for col in required_cols):
            return jsonify({'error': 'Invalid CSV structure'}), 400
        
        session = SESSIONS[session_id]
        session.comparison_data = df
        
        logger.info(f"Loaded comparison data: {session_id} ({len(df)} rows)")
        
        return jsonify({
            'status': 'loaded',
            'rows': len(df),
            'dimensions': df['dimension'].unique().tolist()
        })
    
    except Exception as e:
        return jsonify({'error': f'CSV parsing error: {str(e)}'}), 400


@app.route('/api/session/<session_id>/comparison-data', methods=['GET'])
def get_comparison_data(session_id):
    """Get comparison data"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    
    if session.comparison_data is None:
        return jsonify({'error': 'No comparison data'}), 404
    
    return jsonify({
        'data': session.comparison_data.to_dict('records'),
        'summary': {
            'rows': len(session.comparison_data),
            'dimensions': session.comparison_data['dimension'].unique().tolist()
        }
    })


@app.route('/api/session/<session_id>/objective-features', methods=['POST'])
def upload_objective_features(session_id):
    """Upload objective feature CSV and cache it for reuse in training."""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404

    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No filename'}), 400

    session = SESSIONS[session_id]

    if not session.audio_files:
        return jsonify({'error': '请先上传音频文件，再上传客观特征 CSV'}), 400

    try:
        df = pd.read_csv(file)
    except Exception as e:
        return jsonify({'error': f'CSV parsing error: {str(e)}'}), 400

    if df.empty:
        return jsonify({'error': 'CSV is empty'}), 400

    expected_rows = len(session.audio_files)
    if len(df) != expected_rows:
        return jsonify({
            'error': f'CSV 行数与音频数量不一致: {len(df)} vs {expected_rows}'
        }), 400

    numeric_cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    if not numeric_cols:
        return jsonify({'error': 'CSV 中未检测到数值型特征列'}), 400

    feature_matrix = df[numeric_cols].to_numpy(dtype=float)

    results_dir = session.work_dir / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)

    # 保存原始上传文件（便于追踪）
    uploaded_csv_path = results_dir / 'uploaded_objective_features.csv'
    df.to_csv(uploaded_csv_path, index=False)

    # 保存复用缓存文件，供 run-analysis 直接读取
    np.save(results_dir / 'feature_matrix.npy', feature_matrix)
    pd.DataFrame({'feature_name': numeric_cols}).to_csv(
        results_dir / 'feature_names.csv',
        index=False
    )

    session.objective_features_uploaded = True
    session.objective_feature_count = int(len(numeric_cols))

    logger.info(
        f"Uploaded objective features for {session_id}: rows={feature_matrix.shape[0]}, cols={feature_matrix.shape[1]}"
    )

    return jsonify({
        'status': 'uploaded',
        'rows': int(feature_matrix.shape[0]),
        'feature_count': int(feature_matrix.shape[1]),
        'feature_names': numeric_cols,
        'cache_ready': True
    })


@app.route('/api/session/<session_id>/download-objective-features', methods=['GET'])
def download_objective_features(session_id):
    """Download objective features CSV uploaded in current session."""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404

    session = SESSIONS[session_id]
    results_dir = session.work_dir / 'results'

    # Prefer original uploaded CSV, fallback to exported objective matrix CSV
    uploaded_csv = results_dir / 'uploaded_objective_features.csv'
    fallback_csv = results_dir / 'objective_features_all_samples.csv'

    if uploaded_csv.exists():
        return send_file(uploaded_csv, as_attachment=True)

    if fallback_csv.exists():
        return send_file(fallback_csv, as_attachment=True)

    return jsonify({'error': 'No uploaded objective feature CSV found for this session'}), 404


@app.route('/api/session/<session_id>/add-comparison', methods=['POST'])
def add_comparison(session_id):
    """Add single comparison record"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    data = request.json
    
    session = SESSIONS[session_id]
    
    if session.comparison_data is None:
        session.comparison_data = pd.DataFrame(
            columns=['dimension', 'sample_i', 'sample_j', 'result']
        )
    
    new_row = pd.DataFrame([data])
    session.comparison_data = pd.concat(
        [session.comparison_data, new_row],
        ignore_index=True
    )
    
    return jsonify({'status': 'added', 'total': len(session.comparison_data)})


@app.route('/api/session/<session_id>/run-analysis', methods=['POST'])
def run_analysis(session_id):
    """Run analysis pipeline"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    
    # Validation
    if not session.audio_files:
        return jsonify({'error': 'No audio files'}), 400
    
    if session.comparison_data is None:
        return jsonify({'error': 'No comparison data'}), 400
    
    # Get parameters
    params = request.json or {}
    device = params.get('device', 'cpu')
    sr = params.get('sr', 44100)
    # 前端已切换到固定成对差分策略，保留参数仅为兼容历史请求体
    use_hybrid_strategy = params.get('use_hybrid_strategy', True)
    use_differential_for_all_dims = params.get('use_differential_for_all_dims', True)
    
    # 【V4.0+】特征选择策略选择 (新增参数)
    feature_selection_strategy = params.get('feature_selection_strategy', 'domain_knowledge')
    if feature_selection_strategy not in ['domain_knowledge', 'top_k']:
        feature_selection_strategy = 'domain_knowledge'
    top_k = params.get('top_k', 8)
    reuse_cached_features = bool(params.get('reuse_cached_features', False))
    should_use_cached_features = reuse_cached_features or session.objective_features_uploaded
    
    # Run analysis in background
    def run_pipeline():
        try:
            session.status = 'processing'
            session.feature_reuse_status = 'requested' if should_use_cached_features else 'disabled'
            update_session_progress(
                session,
                0,
                stage='preparing',
                message='正在准备分析任务...'
            )
            
            # Save comparison data
            comparison_file = session.work_dir / 'comparison_data.csv'
            session.comparison_data.to_csv(comparison_file, index=False)
            
            # Initialize system
            strategy_desc = "成对差分增量建模"
            logger.info(f"Initializing system for {session_id} ({strategy_desc})")
            system = SpatialAudioPerceptualSystem(
                audio_dir=str(session.work_dir),
                output_dir=str(session.work_dir / 'results'),
                sr=sr,
                device=device,
                use_hybrid_strategy=use_hybrid_strategy,
                use_differential_for_all_dims=use_differential_for_all_dims,
            )

            update_session_progress(
                session,
                10,
                stage='system_initialized',
                message='已初始化分析环境，开始读取比较数据...'
            )
            
            # Load data
            logger.info(f"Loading data for {session_id}")
            n_items = len(session.audio_files)
            if n_items % 2 != 0:
                raise ValueError(f"音频文件数量必须为偶数（Binaural/Stereo成对），当前为 {n_items}")

            n_pairs = n_items // 2
            comparison_data = load_comparison_matrices(str(comparison_file), n_items)

            update_session_progress(
                session,
                25,
                stage='comparison_loaded',
                message=f'已读取比较数据，正在构建 {n_pairs} 对样本的成对矩阵...'
            )
            
            # Build pairwise differential labels directly from comparison matrix
            logger.info(f"Building pairwise differential labels for {session_id}")
            Y_diff = build_pairwise_delta_labels(comparison_data, n_pairs=n_pairs)

            update_session_progress(
                session,
                35,
                stage='labels_built',
                message='已完成差分标签构建，准备加载训练特征...'
            )

            # Get audio file paths from session
            audio_file_paths = [Path(af['filepath']) for af in session.audio_files]
            n_audio_files = len(audio_file_paths)
            if n_audio_files == 0:
                raise ValueError("没有可提取特征的音频文件")

            X_features = None
            feature_names = None

            # 优先使用上传或缓存的客观特征，避免重复提取音频特征
            if should_use_cached_features:
                try:
                    cached_matrix_path = session.work_dir / 'results' / 'feature_matrix.npy'
                    cached_names_path = session.work_dir / 'results' / 'feature_names.csv'

                    if cached_matrix_path.exists() and cached_names_path.exists():
                        cached_matrix = np.load(cached_matrix_path)
                        cached_names_df = pd.read_csv(cached_names_path)
                        cached_feature_names = cached_names_df['feature_name'].astype(str).tolist()

                        if cached_matrix.ndim == 2 and cached_matrix.shape[0] == n_audio_files:
                            X_features = cached_matrix
                            feature_names = cached_feature_names
                            session.feature_reuse_status = 'hit'

                            source_desc = '已上传特征 CSV' if session.objective_features_uploaded else '缓存特征'

                            update_session_progress(
                                session,
                                60,
                                stage='feature_extraction',
                                message=f'已加载{source_desc}（{n_audio_files}/{n_audio_files}），跳过音频特征提取',
                                files_processed=n_audio_files,
                                files_total=n_audio_files
                            )
                            logger.info(
                                f"Loaded cached/uploaded features for {session_id}: shape={X_features.shape}"
                            )
                        else:
                            session.feature_reuse_status = 'miss_fallback_extract'
                            logger.warning(
                                "缓存特征形状与当前音频数量不匹配，回退为重新提取: %s vs %s",
                                cached_matrix.shape,
                                n_audio_files
                            )
                    else:
                        session.feature_reuse_status = 'miss_fallback_extract'
                        logger.info("未找到可复用的缓存特征文件，将重新提取")
                except Exception as reuse_error:
                    session.feature_reuse_status = 'miss_fallback_extract'
                    logger.warning(f"复用缓存特征失败，回退为重新提取: {reuse_error}")

            # 仅在没有可用上传/缓存特征时，执行完整音频特征提取
            if X_features is None or feature_names is None:
                update_session_progress(
                    session,
                    45,
                    stage='feature_extraction',
                    message='开始提取音频特征...',
                    files_processed=0,
                    files_total=n_audio_files
                )

                logger.info(f"Extracting features for {session_id}")
                update_session_progress(
                    session,
                    stage='feature_extraction',
                    message=f'开始提取音频特征（已处理 0/{n_audio_files} 个文件）',
                    files_processed=0,
                    files_total=n_audio_files
                )

                feature_rows = []
                feature_names = list(system.feature_extractor.feature_names)

                for idx, audio_path in enumerate(audio_file_paths):
                    feat_dict = system.feature_extractor.extract(str(audio_path))
                    feat_vec = np.array([feat_dict[name] for name in feature_names], dtype=float)
                    feature_rows.append(feat_vec)

                    ratio = (idx + 1) / n_audio_files
                    update_session_progress(
                        session,
                        45 + int(round(ratio * 15)),
                        stage='feature_extraction',
                        message=f'提取第 {idx + 1}/{n_audio_files} 个音频特征（已处理 {idx + 1}/{n_audio_files} 个文件）',
                        files_processed=idx + 1,
                        files_total=n_audio_files
                    )

                X_features = np.vstack(feature_rows)
            # 与主流程保持一致，写回 system.features 供后续保存和可视化
            system.features = {
                'matrix': X_features,
                'feature_names': feature_names,
                'audio_files': audio_file_paths,
                'scaler': None
            }

            # Build pairwise differential features: Delta_X = X_binaural - X_stereo
            X_diff = system.compute_pairwise_feature_deltas(X_features)

            # 对齐主流程口径：仅剔除毒性特征；特征选择在 LOOCV 折内执行
            feature_names = system.features.get('feature_names', [])
            if not feature_names or len(feature_names) != X_diff.shape[1]:
                logger.warning(
                    "feature_names 缺失或与 Delta_X 维度不一致，使用占位特征名继续流程"
                )
                feature_names = [f"feature_{i}" for i in range(X_diff.shape[1])]
            original_feature_names = list(feature_names)

            toxic_features = ['late_energy', 'early_to_late_ratio']
            valid_indices = [
                i for i, name in enumerate(feature_names)
                if name not in toxic_features
            ]

            if len(valid_indices) < len(feature_names):
                removed = [name for name in feature_names if name in toxic_features]
                X_diff = X_diff[:, valid_indices]
                feature_names = [feature_names[i] for i in valid_indices]
                logger.info(
                    f"已剔除毒性特征 {removed}，剩余特征数: {len(feature_names)}"
                )
            else:
                logger.info("未检测到需剔除的毒性特征（late_energy / early_to_late_ratio）")

            system.features['feature_names'] = original_feature_names
            system.features['selected_feature_names'] = list(feature_names)

            if X_diff.shape[0] != Y_diff.shape[0]:
                raise ValueError(
                    f"Pair数量不一致: Delta_X={X_diff.shape[0]}, Delta_Y={Y_diff.shape[0]}"
                )

            update_session_progress(
                session,
                60,
                stage='training_mlp',
                message='特征提取完成，正在训练 Attention MLP...'
            )
            
            # Train MLP
            logger.info(f"Training MLP for {session_id}")
            logger.info(f"特征选择策略: {feature_selection_strategy}")
            mlp_results = system.train_perceptual_mlp(
                X=X_diff,
                Y=Y_diff,
                hidden_dim=16,
                learning_rate=0.001,
                max_epochs=300,
                train_single_dims=True,
                feature_names=feature_names,
                feature_selection_strategy=feature_selection_strategy,
                top_k=top_k
            )

            # Comprehensive baseline comparison (same LOOCV + same feature routing as MLP)
            baseline_comparison_df = None
            baseline_comparison_json = None
            dimension_feature_importance_df = None
            try:
                dim_names = mlp_results.get('joint', {}).get('dimension_names', PerceptualMLP.PERCEPTUAL_DIM_NAMES)
                sign_accuracies = mlp_results.get('joint', {}).get('sign_accuracy', [])
                mlp_results_df = pd.DataFrame({
                    'dimension_name': dim_names,
                    'Sign_Accuracy': sign_accuracies
                })

                baseline_trainer = PairwiseDifferentialMLPTrainer(verbose=False, device='cpu')
                baseline_trainer.feature_names = list(feature_names)
                baseline_trainer.baseline_feature_selection_strategy = feature_selection_strategy
                baseline_trainer.baseline_top_k = top_k

                baseline_comparison_df = baseline_trainer.run_comprehensive_baseline_comparison(
                    X=X_diff,
                    Y=Y_diff,
                    dimension_names=dim_names,
                    mlp_results_df=mlp_results_df
                )
                baseline_comparison_json = {
                    dim: {col: float(val) for col, val in row.items()}
                    for dim, row in baseline_comparison_df.to_dict(orient='index').items()
                }
            except Exception as baseline_error:
                logger.warning(f"Failed to run comprehensive baseline comparison: {baseline_error}")

            # Fallback: from per-dimension MLP results, rebuild attention importance CSVs
            try:
                joint_results = mlp_results.get('joint', {})
                dim_names = joint_results.get('dimension_names', PerceptualMLP.PERCEPTUAL_DIM_NAMES)
                individual_results = joint_results.get('individual', {})
                if not individual_results:
                    individual_results = joint_results.get('differential_results', {}).get('individual', {})

                valid_dim_names = []
                dim_importance_rows = []
                for dim_name in dim_names:
                    dim_res = individual_results.get(dim_name)
                    if isinstance(dim_res, dict) and dim_res.get('feature_importance') is not None:
                        importance_vec = np.asarray(dim_res['feature_importance'], dtype=float).reshape(-1)
                        if importance_vec.shape[0] == len(feature_names):
                            valid_dim_names.append(dim_name)
                            dim_importance_rows.append(importance_vec)

                if dim_importance_rows:
                    dim_importance_mat = np.vstack(dim_importance_rows)
                    global_importance = dim_importance_mat.mean(axis=0)

                    results_dir = session.work_dir / 'results'
                    results_dir.mkdir(parents=True, exist_ok=True)

                    feature_importance_df = pd.DataFrame({
                        'feature_index': np.arange(len(feature_names)),
                        'feature_name': feature_names,
                        'importance': global_importance
                    }).sort_values('importance', ascending=False)
                    feature_importance_df.to_csv(results_dir / 'feature_importance.csv', index=False)

                    dimension_feature_importance_df = pd.DataFrame(
                        dim_importance_mat,
                        columns=feature_names,
                        index=valid_dim_names
                    )
                    dimension_feature_importance_df.to_csv(results_dir / 'dimension_feature_importance.csv')
                    logger.info(
                        f"Prepared fallback attention importance CSVs: {dim_importance_mat.shape[0]} dims × {dim_importance_mat.shape[1]} features"
                    )
            except Exception as attention_fallback_error:
                logger.warning(f"Failed to prepare fallback attention importance CSVs: {attention_fallback_error}")

            update_session_progress(
                session,
                90,
                stage='saving_results',
                message='Attention MLP 训练完成，正在整理结果与可视化...'
            )
            
            # Prepare JSON-serializable results
            joint = mlp_results.get('joint', {})
            correlations = joint.get('correlations', [])
            rmses = joint.get('rmse', [])
            sign_accuracies = joint.get('sign_accuracy', [])
            predictions = joint.get('predictions', [])
            actual = joint.get('actual', [])
            dim_names = joint.get('dimension_names', PerceptualMLP.PERCEPTUAL_DIM_NAMES)
            mlp_metrics = {}
            for idx, dim in enumerate(dim_names):
                corr = correlations[idx] if len(correlations) > idx else None
                rmse = rmses[idx] if len(rmses) > idx else None
                sign_acc = sign_accuracies[idx] if len(sign_accuracies) > idx else None
                # Convert numpy types to native python and handle NaN
                corr_py = None if corr is None or (hasattr(corr, 'item') and np.isnan(corr)) else float(corr)
                rmse_py = None if rmse is None or (hasattr(rmse, 'item') and np.isnan(rmse)) else float(rmse)
                sign_py = None if sign_acc is None or (hasattr(sign_acc, 'item') and np.isnan(sign_acc)) else float(sign_acc)
                mlp_metrics[dim] = {
                    'correlation': corr_py,
                    'rmse': rmse_py,
                    'sign_accuracy': sign_py,
                    'r_squared': None,
                }

            summary = joint.get('summary', {})
            session.results = {
                'strategy': 'pairwise_differential',
                'mlp_metrics': mlp_metrics,
                'mlp_rmse': float(joint.get('mean_rmse', 0)) if not np.isnan(joint.get('mean_rmse', 0)) else None,
                'mean_correlation': float(summary.get('mean_r', 0)) if summary else float(joint.get('mean_correlation', 0) or 0),
                'mean_sign_accuracy': float(summary.get('mean_sign_accuracy', 0)) if summary else None,
                'baseline_comparison': baseline_comparison_json,
                'features_shape': list(X_diff.shape) if hasattr(X_diff, 'shape') else None,
                'n_pairs': int(X_diff.shape[0]) if hasattr(X_diff, 'shape') else None,
                'output_dir': str(session.work_dir / 'results'),
            }
            
            # Generate visualizations (95% progress)
            logger.info(f"Generating visualizations for {session_id}")
            try:
                predictions_arr = np.array(predictions) if not isinstance(predictions, np.ndarray) else predictions
                actual_arr = np.array(actual) if not isinstance(actual, np.ndarray) else actual
                correlations_arr = np.array(correlations)
                rmses_arr = np.array(rmses)
                # Generate publication figures (robust to failure)
                try:
                    system.generate_publication_figures(
                        predictions=predictions_arr,
                        actuals=actual_arr,
                        correlations=correlations_arr,
                        rmse_values=rmses_arr
                    )
                except Exception as e:
                    logger.warning(f"Failed to generate publication figures: {e}")

                # 显式生成感知增量对比图，确保前端下载包中稳定可用
                try:
                    results_dir = session.work_dir / 'results'
                    figures_dir = results_dir / 'figures'
                    viz = AESVisualization(output_dir=str(figures_dir))
                    viz.plot_perceptual_gains_bar_chart(
                        actuals=actual_arr,
                        predictions=predictions_arr,
                        dimension_names=dim_names,
                        save_name='perceptual_gains_comparison.pdf'
                    )
                    logger.info("Generated perceptual gains comparison visualization")
                except Exception as e:
                    logger.warning(f"Failed to generate perceptual gains comparison visualization: {e}")

                # 显式生成综合基线对比柱状图（论文风格）
                if baseline_comparison_df is not None and not baseline_comparison_df.empty:
                    try:
                        results_dir = session.work_dir / 'results'
                        figures_dir = results_dir / 'figures'
                        viz = AESVisualization(output_dir=str(figures_dir))
                        viz.plot_baseline_comparison_bar_chart(
                            baseline_comparison_df=baseline_comparison_df,
                            save_name='baseline_comparison_bar.pdf',
                            png_name='baseline_comparison_bar.png'
                        )
                        logger.info("Generated baseline comparison bar chart visualization")
                    except Exception as e:
                        logger.warning(f"Failed to generate baseline comparison bar chart visualization: {e}")

                    try:
                        results_dir = session.work_dir / 'results'
                        figures_dir = results_dir / 'figures'
                        viz = AESVisualization(output_dir=str(figures_dir))
                        viz.plot_baseline_comparison_heatmap(
                            baseline_comparison_df=baseline_comparison_df,
                            save_name='baseline_comparison_heatmap.pdf',
                            png_name='baseline_comparison_heatmap.png'
                        )
                        logger.info("Generated baseline comparison heatmap visualization")
                    except Exception as e:
                        logger.warning(f"Failed to generate baseline comparison heatmap visualization: {e}")

                # Copy example_feature_importance files to figures folder
                # (already generated in results/ root by main_pipeline)
                try:
                    import shutil
                    results_dir = session.work_dir / 'results'
                    figures_dir = results_dir / 'figures'
                    
                    for ext in ['pdf', 'png', 'csv']:
                        src_file = results_dir / f'example_feature_importance.{ext}'
                        dst_file = figures_dir / f'feature_importance.{ext}'
                        if src_file.exists():
                            shutil.copy2(src_file, dst_file)
                            logger.info(f"✓ Copied {src_file.name} to figures/")
                except Exception as e:
                    logger.warning(f"Failed to copy feature importance files: {e}")

                # Generate feature importance visualization if CSV exists (always attempt)
                try:
                    results_dir = session.work_dir / 'results'
                    figures_dir = results_dir / 'figures'
                    fi_csv = results_dir / 'feature_importance.csv'
                    if fi_csv.exists():
                        df_fi = pd.read_csv(fi_csv)
                        # Expect columns: feature_name, importance
                        if {'feature_name', 'importance'}.issubset(df_fi.columns):
                            feature_names = df_fi['feature_name'].tolist()
                            feature_importance = df_fi['importance'].to_numpy()
                            viz = AESVisualization(output_dir=str(figures_dir))
                            # Cap viz_top_k to 30 for readability
                            viz_top_k = min(30, len(feature_names))
                            viz.plot_feature_importance_attention(
                                feature_importance=feature_importance,
                                feature_names=feature_names,
                                top_k=viz_top_k,
                                save_name='feature_importance.pdf'
                            )
                            logger.info("Generated feature importance attention visualization (pdf/png)")
                        else:
                            logger.warning("feature_importance.csv missing required columns")
                    else:
                        logger.info("feature_importance.csv not found; skipping attention visualization generation")
                except Exception as e:
                    logger.warning(f"Failed to generate feature importance visualization: {e}")

                # Generate dimension-wise attention heatmap visualization if matrix CSV exists
                try:
                    results_dir = session.work_dir / 'results'
                    figures_dir = results_dir / 'figures'
                    dim_fi_csv = results_dir / 'dimension_feature_importance.csv'
                    if dim_fi_csv.exists():
                        dim_df = pd.read_csv(dim_fi_csv, index_col=0)
                        if dim_df.shape[0] > 0 and dim_df.shape[1] > 0:
                            viz = AESVisualization(output_dir=str(figures_dir))
                            viz.plot_dimension_feature_heatmap(
                                dimension_feature_importance=dim_df.to_numpy(dtype=float),
                                feature_names=dim_df.columns.astype(str).tolist(),
                                dimension_names=dim_df.index.astype(str).tolist(),
                                top_k_features=min(20, dim_df.shape[1]),
                                save_name='dimension_wise_importance_heatmap.pdf',
                                png_name='dimension_wise_importance_heatmap.png'
                            )
                            logger.info("Generated dimension-wise attention heatmap visualization")
                except Exception as e:
                    logger.warning(f"Failed to generate dimension-wise attention heatmap: {e}")

                logger.info(f"Visualizations generated for {session_id}")
            except Exception as e:
                logger.warning(f"Failed to generate visualizations (outer): {e}")
            
            update_session_progress(
                session,
                95,
                stage='generating_visualizations',
                message='正在生成可视化并保存结果文件...'
            )
            
            # Save results to disk
            system.save_results()

            # Persist baseline comparison CSV for download package
            if baseline_comparison_df is not None:
                try:
                    results_dir = session.work_dir / 'results'
                    results_dir.mkdir(parents=True, exist_ok=True)
                    baseline_csv_path = results_dir / 'baseline_comparison.csv'
                    baseline_comparison_df.to_csv(baseline_csv_path, encoding='utf-8-sig')
                    logger.info(f"Saved baseline comparison to {baseline_csv_path}")
                except Exception as baseline_save_error:
                    logger.warning(f"Failed to save baseline comparison CSV: {baseline_save_error}")

            # Post-save: ensure attention visualization generated from saved CSV
            try:
                results_dir = session.work_dir / 'results'
                figures_dir = results_dir / 'figures'
                fi_csv = results_dir / 'feature_importance.csv'
                if fi_csv.exists():
                    df_fi = pd.read_csv(fi_csv)
                    if {'feature_name', 'importance'}.issubset(df_fi.columns):
                        feature_names = df_fi['feature_name'].tolist()
                        feature_importance = df_fi['importance'].to_numpy()
                        viz = AESVisualization(output_dir=str(figures_dir))
                        viz_top_k = min(30, len(feature_names))
                        viz.plot_feature_importance_attention(
                            feature_importance=feature_importance,
                            feature_names=feature_names,
                            top_k=viz_top_k,
                            save_name='feature_importance.pdf'
                        )
                        logger.info("Post-save: generated feature importance attention visualization")
                else:
                    logger.info("Post-save: feature_importance.csv not found")
            except Exception as e:
                logger.warning(f"Post-save attention viz generation failed: {e}")

            # Post-save: ensure dimension-wise heatmap exists when dimension importance CSV exists
            try:
                results_dir = session.work_dir / 'results'
                figures_dir = results_dir / 'figures'
                dim_fi_csv = results_dir / 'dimension_feature_importance.csv'
                dim_heatmap_png = figures_dir / 'dimension_wise_importance_heatmap.png'
                if dim_fi_csv.exists() and not dim_heatmap_png.exists():
                    dim_df = pd.read_csv(dim_fi_csv, index_col=0)
                    if dim_df.shape[0] > 0 and dim_df.shape[1] > 0:
                        viz = AESVisualization(output_dir=str(figures_dir))
                        viz.plot_dimension_feature_heatmap(
                            dimension_feature_importance=dim_df.to_numpy(dtype=float),
                            feature_names=dim_df.columns.astype(str).tolist(),
                            dimension_names=dim_df.index.astype(str).tolist(),
                            top_k_features=min(20, dim_df.shape[1]),
                            save_name='dimension_wise_importance_heatmap.pdf',
                            png_name='dimension_wise_importance_heatmap.png'
                        )
                        logger.info("Post-save: generated dimension-wise attention heatmap")
            except Exception as e:
                logger.warning(f"Post-save dimension-wise heatmap generation failed: {e}")

            # Post-save: ensure perceptual gains figure exists for figure downloads
            try:
                results_dir = session.work_dir / 'results'
                figures_dir = results_dir / 'figures'
                gains_pdf = figures_dir / 'perceptual_gains_comparison.pdf'
                if not gains_pdf.exists():
                    predictions_arr = np.array(predictions) if not isinstance(predictions, np.ndarray) else predictions
                    actual_arr = np.array(actual) if not isinstance(actual, np.ndarray) else actual
                    viz = AESVisualization(output_dir=str(figures_dir))
                    viz.plot_perceptual_gains_bar_chart(
                        actuals=actual_arr,
                        predictions=predictions_arr,
                        dimension_names=dim_names,
                        save_name='perceptual_gains_comparison.pdf'
                    )
                    logger.info("Post-save: generated perceptual gains comparison visualization")
            except Exception as e:
                logger.warning(f"Post-save perceptual gains visualization generation failed: {e}")

            # Post-save: ensure baseline comparison chart exists for web preview/download
            try:
                if baseline_comparison_df is not None and not baseline_comparison_df.empty:
                    results_dir = session.work_dir / 'results'
                    figures_dir = results_dir / 'figures'
                    baseline_png = figures_dir / 'baseline_comparison_bar.png'
                    if not baseline_png.exists():
                        viz = AESVisualization(output_dir=str(figures_dir))
                        viz.plot_baseline_comparison_bar_chart(
                            baseline_comparison_df=baseline_comparison_df,
                            save_name='baseline_comparison_bar.pdf',
                            png_name='baseline_comparison_bar.png'
                        )
                        logger.info("Post-save: generated baseline comparison bar chart visualization")

                    baseline_heatmap_png = figures_dir / 'baseline_comparison_heatmap.png'
                    if not baseline_heatmap_png.exists():
                        viz = AESVisualization(output_dir=str(figures_dir))
                        viz.plot_baseline_comparison_heatmap(
                            baseline_comparison_df=baseline_comparison_df,
                            save_name='baseline_comparison_heatmap.pdf',
                            png_name='baseline_comparison_heatmap.png'
                        )
                        logger.info("Post-save: generated baseline comparison heatmap visualization")
            except Exception as e:
                logger.warning(f"Post-save baseline comparison chart generation failed: {e}")
            
            session.status = 'completed'
            update_session_progress(
                session,
                100,
                stage='completed',
                message='分析完成'
            )
            
            logger.info(f"Analysis completed for {session_id}")
            
        except Exception as e:
            session.status = 'failed'
            session.error = str(e)
            update_session_progress(
                session,
                stage='failed',
                message=f'分析失败：{str(e)}'
            )
            logger.exception(f"Analysis failed for {session_id}")
    
    # Start background thread
    thread = threading.Thread(target=run_pipeline)
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'status': 'started',
        'session_id': session_id
    })


@app.route('/api/session/<session_id>/results', methods=['GET'])
def get_results(session_id):
    """Get analysis results"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    
    if session.results is None:
        return jsonify({
            'status': session.status,
            'progress': session.progress,
            'stage': session.stage,
            'status_message': session.status_message,
            'files_processed': session.files_processed,
            'files_total': session.files_total,
            'error': session.error
        })
    
    return jsonify({
        'status': 'completed',
        'results': session.results
    })


@app.route('/api/session/<session_id>/download-results', methods=['GET'])
def download_results(session_id):
    """Download results as archive (zip or tar.gz)"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    
    if session.results is None:
        return jsonify({'error': 'Results not available'}), 400
    
    # Create archive
    import shutil
    import subprocess
    results_dir = session.work_dir / 'results'
    if not results_dir.exists():
        return jsonify({'error': 'Results directory not found'}), 404

    fmt = request.args.get('format', 'zip').lower()
    if fmt not in ['zip', 'tar', 'gztar', 'rar']:
        return jsonify({'error': 'Unsupported format. Use zip, tar, or rar.'}), 400

    # Handle RAR format separately (requires rar command)
    if fmt == 'rar':
        archive_path = session.work_dir / f'results_{session_id}.rar'
        try:
            # Check if rar command exists
            subprocess.run(['which', 'rar'], check=True, capture_output=True)
            # Create RAR archive
            subprocess.run(
                ['rar', 'a', '-r', '-ep1', str(archive_path), str(results_dir)],
                check=True,
                capture_output=True
            )
            return send_file(archive_path, as_attachment=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            return jsonify({'error': 'RAR command not found. Please install unrar/rar or use zip/tar.gz format.'}), 400
    
    # Handle standard formats
    suffix = '.zip' if fmt == 'zip' else '.tar.gz'
    archive_path = session.work_dir / f'results_{session_id}{suffix}'
    base_name = str(archive_path.with_suffix('')) if fmt == 'zip' else str(archive_path).replace(suffix, '')
    shutil.make_archive(base_name, fmt if fmt != 'gztar' else 'gztar', results_dir)
    
    return send_file(archive_path, as_attachment=True)


@app.route('/api/session/<session_id>/download-figures', methods=['GET'])
def download_figures(session_id):
    """Download all figures including example_feature_importance files"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    results_dir = session.work_dir / 'results'
    figures_dir = results_dir / 'figures'
    
    if not figures_dir.exists():
        return jsonify({'error': 'Figures directory not found'}), 404
    
    # Create temporary directory for packaging
    import shutil
    import tempfile
    
    fmt = request.args.get('format', 'zip').lower()
    if fmt not in ['zip', 'tar', 'gztar']:
        fmt = 'zip'
    
    # Create temp dir to collect all files
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        pkg_dir = tmpdir_path / 'figures'
        pkg_dir.mkdir()
        
        # Copy figures/ folder contents
        for file in figures_dir.glob('*'):
            if file.is_file():
                shutil.copy2(file, pkg_dir / file.name)
        
        # Copy example_feature_importance files from results/ root
        for ext in ['pdf', 'png', 'csv']:
            src_file = results_dir / f'example_feature_importance.{ext}'
            if src_file.exists():
                shutil.copy2(src_file, pkg_dir / src_file.name)
        
        # Create archive
        suffix = '.zip' if fmt == 'zip' else '.tar.gz'
        archive_path = session.work_dir / f'figures_{session_id}{suffix}'
        base_name = str(archive_path.with_suffix('')) if fmt == 'zip' else str(archive_path).replace(suffix, '')
        shutil.make_archive(base_name, fmt if fmt != 'gztar' else 'gztar', tmpdir_path, 'figures')
    
    return send_file(archive_path, as_attachment=True)


@app.route('/api/session/<session_id>/figures-list', methods=['GET'])
def list_figures(session_id):
    """List all available figures in the session"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    figures_dir = session.work_dir / 'results' / 'figures'
    
    if not figures_dir.exists():
        return jsonify({'figures': [], 'message': 'No figures generated yet'})
    
    # List all files in figures directory
    figures = []
    for file_path in sorted(figures_dir.glob('*')):
        if file_path.is_file():
            figures.append({
                'name': file_path.name,
                'size': file_path.stat().st_size,
                'download_url': f'/api/session/{session_id}/download-figure/{file_path.name}'
            })
    
    return jsonify({'figures': figures})


@app.route('/api/session/<session_id>/download-figure/<filename>', methods=['GET'])
def download_figure(session_id, filename):
    """Download a single figure file"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    figures_dir = session.work_dir / 'results' / 'figures'
    file_path = figures_dir / filename
    
    # Security check: ensure file is within figures directory
    if not file_path.exists() or not str(file_path).startswith(str(figures_dir)):
        return jsonify({'error': 'File not found'}), 404
    
    return send_file(file_path, as_attachment=True)


@app.route('/api/session/<session_id>/attention-viz', methods=['GET'])
def get_attention_visualization(session_id):
    """Get attention visualization info (feature importance)"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    results_dir = session.work_dir / 'results'
    figures_dir = results_dir / 'figures'
    
    # Check both locations for files (figures/ first, then results/)
    pdf_file = figures_dir / 'feature_importance.pdf'
    if not pdf_file.exists():
        pdf_file = results_dir / 'example_feature_importance.pdf'
    
    png_file = figures_dir / 'feature_importance.png'
    if not png_file.exists():
        png_file = results_dir / 'example_feature_importance.png'
    
    csv_file = results_dir / 'example_feature_importance.csv'
    
    # 【V3.2.0】检查维度级特征重要性文件
    dim_csv_file = results_dir / 'dimension_feature_importance.csv'
    dim_heatmap_pdf = figures_dir / 'dimension_wise_importance_heatmap.pdf'
    dim_heatmap_png = figures_dir / 'dimension_wise_importance_heatmap.png'

    # 综合基线对比柱状图
    baseline_pdf_file = figures_dir / 'baseline_comparison_bar.pdf'
    baseline_gray_pdf_file = figures_dir / 'baseline_comparison_bar_gray.pdf'
    baseline_png_file = figures_dir / 'baseline_comparison_bar.png'
    baseline_heatmap_pdf_file = figures_dir / 'baseline_comparison_heatmap.pdf'
    baseline_heatmap_gray_pdf_file = figures_dir / 'baseline_comparison_heatmap_gray.pdf'
    baseline_heatmap_png_file = figures_dir / 'baseline_comparison_heatmap.png'
    
    files = {}
    if pdf_file.exists():
        files['pdf'] = {
            'name': pdf_file.name,
            'size': pdf_file.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-feature-importance/pdf'
        }
    if png_file.exists():
        files['png'] = {
            'name': png_file.name,
            'size': png_file.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-feature-importance/png',
            'preview_url': f'/api/session/{session_id}/attention-preview'
        }
    if csv_file.exists():
        files['csv'] = {
            'name': 'example_feature_importance.csv',
            'size': csv_file.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-results?format=zip'
        }
    
    # 【V3.2.0】添加维度级特征重要性文件
    dimension_files = {}
    if dim_csv_file.exists():
        dimension_files['csv'] = {
            'name': 'dimension_feature_importance.csv',
            'size': dim_csv_file.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-dimension-importance/csv',
            'description': '维度级特征重要性矩阵 (11维度 × 63特征)'
        }
    if dim_heatmap_pdf.exists():
        dimension_files['heatmap_pdf'] = {
            'name': 'dimension_wise_importance_heatmap.pdf',
            'size': dim_heatmap_pdf.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-dimension-importance/heatmap_pdf'
        }
    if dim_heatmap_png.exists():
        dimension_files['heatmap_png'] = {
            'name': 'dimension_wise_importance_heatmap.png',
            'size': dim_heatmap_png.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-dimension-importance/heatmap_png',
            'preview_url': f'/api/session/{session_id}/dimension-heatmap-preview'
        }
    
    # 【V3.2.0】统计各维度的独立特征图数量
    dim_figure_count = 0
    for dim_idx in range(11):
        dim_pdf = figures_dir / f'dimension_wise_importance_dim{dim_idx:02d}_*.pdf'
        import glob
        if list(figures_dir.glob(f'dimension_wise_importance_dim{dim_idx:02d}_*.pdf')):
            dim_figure_count += 1
    
    if dimension_files:
        dimension_files['per_dimension_count'] = dim_figure_count
        dimension_files['description'] = f'维度级注意力机制 (V3.2.0): {dim_figure_count}个独立维度特征图 + 热图矩阵'

    baseline_files = {}
    if baseline_pdf_file.exists():
        baseline_files['pdf'] = {
            'name': baseline_pdf_file.name,
            'size': baseline_pdf_file.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-baseline-comparison-chart/pdf'
        }
    if baseline_gray_pdf_file.exists():
        baseline_files['gray_pdf'] = {
            'name': baseline_gray_pdf_file.name,
            'size': baseline_gray_pdf_file.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-baseline-comparison-chart/gray_pdf'
        }
    if baseline_png_file.exists():
        baseline_files['png'] = {
            'name': baseline_png_file.name,
            'size': baseline_png_file.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-baseline-comparison-chart/png',
            'preview_url': f'/api/session/{session_id}/baseline-comparison-preview'
        }
    if baseline_heatmap_pdf_file.exists():
        baseline_files['heatmap_pdf'] = {
            'name': baseline_heatmap_pdf_file.name,
            'size': baseline_heatmap_pdf_file.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-baseline-comparison-chart/heatmap_pdf'
        }
    if baseline_heatmap_gray_pdf_file.exists():
        baseline_files['heatmap_gray_pdf'] = {
            'name': baseline_heatmap_gray_pdf_file.name,
            'size': baseline_heatmap_gray_pdf_file.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-baseline-comparison-chart/heatmap_gray_pdf'
        }
    if baseline_heatmap_png_file.exists():
        baseline_files['heatmap_png'] = {
            'name': baseline_heatmap_png_file.name,
            'size': baseline_heatmap_png_file.stat().st_size,
            'download_url': f'/api/session/{session_id}/download-baseline-comparison-chart/heatmap_png',
            'preview_url': f'/api/session/{session_id}/baseline-comparison-heatmap-preview'
        }
    
    if not files and not dimension_files and not baseline_files:
        return jsonify({'available': False, 'message': 'Attention visualization not generated yet'})
    
    return jsonify({
        'available': True,
        'files': files,
        'dimension_files': dimension_files,  # 【V3.2.0】新增
        'baseline_files': baseline_files,
        'description': 'Feature importance based on attention weights from Dimension-wise Attention MLP (V3.2.0)',
        'version': 'V3.2.0'
    })


@app.route('/api/session/<session_id>/attention-preview', methods=['GET'])
def get_attention_preview(session_id):
    """Get attention visualization PNG for preview"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    results_dir = session.work_dir / 'results'
    
    # Check both locations
    png_file = results_dir / 'figures' / 'feature_importance.png'
    if not png_file.exists():
        png_file = results_dir / 'example_feature_importance.png'
    
    if not png_file.exists():
        return jsonify({'error': 'Preview image not found'}), 404
    
    return send_file(png_file, mimetype='image/png')


@app.route('/api/session/<session_id>/download-dimension-importance/<file_type>', methods=['GET'])
def download_dimension_importance(session_id, file_type):
    """【V3.2.0】Download dimension-wise feature importance files"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    results_dir = session.work_dir / 'results'
    figures_dir = results_dir / 'figures'
    
    file_map = {
        'csv': results_dir / 'dimension_feature_importance.csv',
        'heatmap_pdf': figures_dir / 'dimension_wise_importance_heatmap.pdf',
        'heatmap_png': figures_dir / 'dimension_wise_importance_heatmap.png'
    }
    
    if file_type not in file_map:
        return jsonify({'error': 'Invalid file type'}), 400
    
    file_path = file_map[file_type]
    if not file_path.exists():
        return jsonify({'error': f'File not found: {file_path.name}'}), 404
    
    return send_file(file_path, as_attachment=True)


@app.route('/api/session/<session_id>/dimension-heatmap-preview', methods=['GET'])
def get_dimension_heatmap_preview(session_id):
    """【V3.2.0】Get dimension-wise heatmap PNG for preview"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    figures_dir = session.work_dir / 'results' / 'figures'
    png_file = figures_dir / 'dimension_wise_importance_heatmap.png'
    
    if not png_file.exists():
        return jsonify({'error': 'Heatmap preview not found'}), 404
    
    return send_file(png_file, mimetype='image/png')


@app.route('/api/session/<session_id>/download-feature-importance/<file_type>', methods=['GET'])
def download_feature_importance(session_id, file_type):
    """Download feature importance file (pdf, png, or csv)"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404
    
    session = SESSIONS[session_id]
    results_dir = session.work_dir / 'results'
    figures_dir = results_dir / 'figures'
    
    # Map file type to extension
    ext_map = {'pdf': 'pdf', 'png': 'png', 'csv': 'csv'}
    if file_type not in ext_map:
        return jsonify({'error': 'Invalid file type'}), 400
    
    ext = ext_map[file_type]
    
    # Check both locations
    file_path = figures_dir / f'feature_importance.{ext}'
    if not file_path.exists():
        file_path = results_dir / f'example_feature_importance.{ext}'
    
    if not file_path.exists():
        return jsonify({'error': f'File not found: {file_type}'}), 404
    
    return send_file(file_path, as_attachment=True)


@app.route('/api/session/<session_id>/download-baseline-comparison-chart/<file_type>', methods=['GET'])
def download_baseline_comparison_chart(session_id, file_type):
    """Download baseline comparison chart file (pdf, gray_pdf, or png)"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404

    session = SESSIONS[session_id]
    figures_dir = session.work_dir / 'results' / 'figures'

    file_map = {
        'pdf': figures_dir / 'baseline_comparison_bar.pdf',
        'gray_pdf': figures_dir / 'baseline_comparison_bar_gray.pdf',
        'png': figures_dir / 'baseline_comparison_bar.png',
        'heatmap_pdf': figures_dir / 'baseline_comparison_heatmap.pdf',
        'heatmap_gray_pdf': figures_dir / 'baseline_comparison_heatmap_gray.pdf',
        'heatmap_png': figures_dir / 'baseline_comparison_heatmap.png'
    }

    if file_type not in file_map:
        return jsonify({'error': 'Invalid file type'}), 400

    file_path = file_map[file_type]
    if not file_path.exists():
        return jsonify({'error': f'File not found: {file_path.name}'}), 404

    return send_file(file_path, as_attachment=True)


@app.route('/api/session/<session_id>/baseline-comparison-preview', methods=['GET'])
def get_baseline_comparison_preview(session_id):
    """Get baseline comparison PNG for preview"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404

    session = SESSIONS[session_id]
    png_file = session.work_dir / 'results' / 'figures' / 'baseline_comparison_bar.png'

    if not png_file.exists():
        return jsonify({'error': 'Baseline comparison preview not found'}), 404

    return send_file(png_file, mimetype='image/png')


@app.route('/api/session/<session_id>/baseline-comparison-heatmap-preview', methods=['GET'])
def get_baseline_comparison_heatmap_preview(session_id):
    """Get baseline comparison heatmap PNG for preview"""
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 404

    session = SESSIONS[session_id]
    png_file = session.work_dir / 'results' / 'figures' / 'baseline_comparison_heatmap.png'

    if not png_file.exists():
        return jsonify({'error': 'Baseline comparison heatmap preview not found'}), 404

    return send_file(png_file, mimetype='image/png')


# ==================== Web Interface ====================

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')


@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files"""
    return send_from_directory('static', filename)


# ==================== Error Handlers ====================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def server_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Server error'}), 500


if __name__ == '__main__':
    # Support custom port via environment variable or default to 5001
    port = int(os.environ.get('FLASK_PORT', 5001))
    app.run(debug=False, host='0.0.0.0', port=port)
