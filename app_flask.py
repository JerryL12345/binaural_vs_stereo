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
from werkzeug.utils import secure_filename

# Import custom modules
from main_pipeline import SpatialAudioPerceptualSystem, load_comparison_matrices
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLPTrainer, PerceptualMLP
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
        
        # Create session directory
        self.work_dir = UPLOAD_FOLDER / session_id
        self.work_dir.mkdir(exist_ok=True)
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            'session_id': self.session_id,
            'created_at': self.created_at.isoformat(),
            'status': self.status,
            'progress': self.progress,
            'n_audio_files': len(self.audio_files),
            'n_comparisons': len(self.comparison_data) if self.comparison_data is not None else 0,
            'error': self.error,
            'has_results': self.results is not None
        }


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
    filename = secure_filename(f"sample_{len(session.audio_files):03d}_{file.filename}")
    filepath = session.work_dir / filename
    
    file.save(filepath)
    
    session.audio_files.append({
        'id': len(session.audio_files),
        'filename': filename,
        'filepath': str(filepath),
        'size': os.path.getsize(filepath),
        'uploaded_at': datetime.now().isoformat()
    })
    
    logger.info(f"Uploaded audio: {session_id}/{filename}")
    
    return jsonify({
        'status': 'uploaded',
        'id': len(session.audio_files) - 1,
        'filename': filename
    })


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
    
    # Run analysis in background
    def run_pipeline():
        try:
            session.status = 'processing'
            session.progress = 0
            
            # Save comparison data
            comparison_file = session.work_dir / 'comparison_data.csv'
            session.comparison_data.to_csv(comparison_file, index=False)
            
            # Initialize system
            logger.info(f"Initializing system for {session_id}")
            system = SpatialAudioPerceptualSystem(
                audio_dir=str(session.work_dir),
                output_dir=str(session.work_dir / 'results'),
                sr=sr,
                device=device
            )
            
            session.progress = 10
            
            # Load data
            logger.info(f"Loading data for {session_id}")
            n_items = len(session.audio_files)
            comparison_data = load_comparison_matrices(str(comparison_file), n_items)
            
            session.progress = 25
            
            # Fit BT models
            logger.info(f"Fitting BT models for {session_id}")
            bt_results = system.fit_bt_models(comparison_data)
            
            session.progress = 35
            
            # Extract BT score matrix
            Y_bt = np.array([
                bt_results[dim_name]['beta_scores']
                for dim_name in PerceptualMLP.PERCEPTUAL_DIM_NAMES
            ]).T
            
            session.progress = 45
            
            # Extract features
            logger.info(f"Extracting features for {session_id}")
            # Get audio file paths from session
            audio_file_paths = [
                Path(af['filepath']) 
                for af in session.audio_files
            ]
            X_features = system.extract_audio_features(
                audio_file_paths,
                is_binaural=True
            )
            
            session.progress = 60
            
            # Train MLP
            logger.info(f"Training MLP for {session_id}")
            mlp_results = system.train_perceptual_mlp(
                X=X_features,
                Y=Y_bt,
                hidden_dim=16,
                learning_rate=0.001,
                max_epochs=500,
                train_single_dims=False
            )
            
            session.progress = 90
            
            # Prepare JSON-serializable results
            joint = mlp_results.get('joint', {})
            correlations = joint.get('correlations', [])
            rmses = joint.get('rmse', [])
            predictions = joint.get('predictions', [])
            actual = joint.get('actual', [])
            dim_names = joint.get('dimension_names', PerceptualMLP.PERCEPTUAL_DIM_NAMES)
            mlp_metrics = {}
            for idx, dim in enumerate(dim_names):
                corr = correlations[idx] if len(correlations) > idx else None
                rmse = rmses[idx] if len(rmses) > idx else None
                # Convert numpy types to native python and handle NaN
                corr_py = None if corr is None or (hasattr(corr, 'item') and np.isnan(corr)) else float(corr)
                rmse_py = None if rmse is None or (hasattr(rmse, 'item') and np.isnan(rmse)) else float(rmse)
                mlp_metrics[dim] = {
                    'correlation': corr_py,
                    'rmse': rmse_py,
                    'r_squared': None
                }
            session.results = {
                'bt_scores': {
                    k: v['beta_scores'].tolist() if hasattr(v['beta_scores'], 'tolist') else v['beta_scores']
                    for k, v in bt_results.items()
                },
                'mlp_metrics': mlp_metrics,
                'mlp_rmse': float(joint.get('mean_rmse', 0)) if not np.isnan(joint.get('mean_rmse', 0)) else None,
                'features_shape': list(X_features.shape) if hasattr(X_features, 'shape') else None,
                'output_dir': str(session.work_dir / 'results')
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
                            # Cap top_k to 30 for readability
                            top_k = min(30, len(feature_names))
                            viz.plot_feature_importance_attention(
                                feature_importance=feature_importance,
                                feature_names=feature_names,
                                top_k=top_k,
                                save_name='feature_importance.pdf'
                            )
                            logger.info("Generated feature importance attention visualization (pdf/png)")
                        else:
                            logger.warning("feature_importance.csv missing required columns")
                    else:
                        logger.info("feature_importance.csv not found; skipping attention visualization generation")
                except Exception as e:
                    logger.warning(f"Failed to generate feature importance visualization: {e}")

                logger.info(f"Visualizations generated for {session_id}")
            except Exception as e:
                logger.warning(f"Failed to generate visualizations (outer): {e}")
            
            session.progress = 95
            
            # Save results to disk
            system.save_results()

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
                        top_k = min(30, len(feature_names))
                        viz.plot_feature_importance_attention(
                            feature_importance=feature_importance,
                            feature_names=feature_names,
                            top_k=top_k,
                            save_name='feature_importance.pdf'
                        )
                        logger.info("Post-save: generated feature importance attention visualization")
                else:
                    logger.info("Post-save: feature_importance.csv not found")
            except Exception as e:
                logger.warning(f"Post-save attention viz generation failed: {e}")
            
            session.progress = 100
            session.status = 'completed'
            
            logger.info(f"Analysis completed for {session_id}")
            
        except Exception as e:
            session.status = 'failed'
            session.error = str(e)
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
                ['rar', 'a', '-r', '-ep1', str(archive_path), str(results_dir / '*')],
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
    
    if not files and not dimension_files:
        return jsonify({'available': False, 'message': 'Attention visualization not generated yet'})
    
    return jsonify({
        'available': True,
        'files': files,
        'dimension_files': dimension_files,  # 【V3.2.0】新增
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
