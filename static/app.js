/**
 * 空间音频感知建模系统 - 前端 JavaScript
 */

// Global state
let sessionId = null;
let audioFiles = [];
let comparisonData = [];

// API Base URL
const API_BASE = '/api';

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    initializeSession();
    setupEventListeners();
});

/**
 * Initialize new session
 */
async function initializeSession() {
    try {
        const response = await axios.post(`${API_BASE}/session/create`);
        sessionId = response.data.session_id;
        document.getElementById('session-id').textContent = sessionId;
        console.log('Session created:', sessionId);
        updateSessionInfo();
    } catch (error) {
        console.error('Failed to create session:', error);
        showAlert('无法创建会话', 'danger');
    }
}

/**
 * Setup event listeners
 */
function setupEventListeners() {
    // Audio upload
    document.getElementById('btn-upload-audio').addEventListener('click', uploadAudio);
    
    // Comparison upload
    document.getElementById('btn-upload-comparison').addEventListener('click', uploadComparison);
    
    // Add comparison manually
    document.getElementById('btn-add-comparison').addEventListener('click', addComparisonManual);
    
    // Start analysis
    document.getElementById('btn-start-analysis').addEventListener('click', startAnalysis);
}

/**
 * Upload audio files
 */
async function uploadAudio() {
    const fileInput = document.getElementById('audio-input');
    const files = fileInput.files;
    
    if (files.length === 0) {
        showAlert('请选择至少一个文件', 'warning');
        return;
    }
    
    try {
        for (let file of files) {
            const formData = new FormData();
            formData.append('file', file);
            
            const response = await axios.post(
                `${API_BASE}/session/${sessionId}/upload-audio`,
                formData,
                { headers: { 'Content-Type': 'multipart/form-data' } }
            );
            
            audioFiles.push({
                id: response.data.id,
                filename: response.data.filename
            });
            
            showAlert(`上传成功: ${response.data.filename}`, 'success');
        }
        
        updateAudioFileList();
        updateSessionInfo();
        fileInput.value = '';
    } catch (error) {
        console.error('Upload error:', error);
        showAlert('上传失败: ' + error.message, 'danger');
    }
}

/**
 * Update audio file list display
 */
async function updateAudioFileList() {
    try {
        const response = await axios.get(
            `${API_BASE}/session/${sessionId}/audio-files`
        );
        
        const audioList = response.data.audio_files;
        const container = document.getElementById('audio-file-list');
        
        if (audioList.length === 0) {
            container.innerHTML = '<p class="text-muted">还没有上传任何音频文件</p>';
            return;
        }
        
        let html = '<strong>已上传的文件:</strong><div class="list-group mt-2">';
        audioList.forEach((file, idx) => {
            html += `
                <div class="list-group-item">
                    <small class="text-muted">样本 ${idx}</small>
                    <p class="mb-1"><i class="fas fa-music"></i> ${file.filename}</p>
                    <small class="text-muted">${formatFileSize(file.size)}</small>
                </div>
            `;
        });
        html += '</div>';
        
        container.innerHTML = html;
    } catch (error) {
        console.error('Error fetching audio files:', error);
    }
}

/**
 * Upload comparison data CSV
 */
async function uploadComparison() {
    const fileInput = document.getElementById('comparison-file');
    const file = fileInput.files[0];
    
    if (!file) {
        showAlert('请选择 CSV 文件', 'warning');
        return;
    }
    
    try {
        const formData = new FormData();
        formData.append('file', file);
        
        const response = await axios.post(
            `${API_BASE}/session/${sessionId}/comparison-data`,
            formData,
            { headers: { 'Content-Type': 'multipart/form-data' } }
        );
        
        showAlert(`加载成功: ${response.data.rows} 条记录`, 'success');
        updateComparisonDataDisplay();
        updateSessionInfo();
        fileInput.value = '';
    } catch (error) {
        console.error('Upload error:', error);
        showAlert('上传失败: ' + error.response?.data?.error || error.message, 'danger');
    }
}

/**
 * Add comparison manually
 */
async function addComparisonManual() {
    const dimension = document.getElementById('dimension-select').value;
    const sampleI = parseInt(document.getElementById('sample-i').value);
    const sampleJ = parseInt(document.getElementById('sample-j').value);
    const result = document.getElementById('result-select').value;
    
    if (!dimension) {
        showAlert('请选择维度', 'warning');
        return;
    }
    
    try {
        const response = await axios.post(
            `${API_BASE}/session/${sessionId}/add-comparison`,
            { dimension, sample_i: sampleI, sample_j: sampleJ, result }
        );
        
        comparisonData.push({ dimension, sample_i: sampleI, sample_j: sampleJ, result });
        updateComparisonDataDisplay();
        updateSessionInfo();
        showAlert('已添加', 'success');
    } catch (error) {
        console.error('Error adding comparison:', error);
        showAlert('添加失败: ' + error.message, 'danger');
    }
}

/**
 * Update comparison data display
 */
async function updateComparisonDataDisplay() {
    try {
        const response = await axios.get(
            `${API_BASE}/session/${sessionId}/comparison-data`
        );
        
        const data = response.data.data || [];
        const container = document.getElementById('comparison-data-display');
        
        if (data.length === 0) {
            container.innerHTML = '<p class="text-muted">还没有添加任何比较数据</p>';
            return;
        }
        
        let html = `<strong>比较数据摘要 (共 ${data.length} 条):</strong>`;
        html += '<div class="table-responsive mt-3">';
        html += '<table class="table table-sm">';
        html += '<thead><tr><th>维度</th><th>样本 I</th><th>样本 J</th><th>结果</th></tr></thead><tbody>';
        
        data.slice(0, 10).forEach(row => {
            html += `<tr>
                <td>${row.dimension}</td>
                <td>${row.sample_i}</td>
                <td>${row.sample_j}</td>
                <td><span class="badge bg-info">${row.result}</span></td>
            </tr>`;
        });
        
        if (data.length > 10) {
            html += `<tr><td colspan="4" class="text-center text-muted">... 还有 ${data.length - 10} 条记录</td></tr>`;
        }
        
        html += '</tbody></table></div>';
        container.innerHTML = html;
    } catch (error) {
        console.error('Error fetching comparison data:', error);
    }
}

/**
 * Start analysis
 */
async function startAnalysis() {
    if (!sessionId) {
        showAlert('会话未初始化', 'danger');
        return;
    }
    
    if (audioFiles.length === 0) {
        showAlert('请先上传音频文件', 'warning');
        return;
    }
    
    // Check if comparison data exists (either locally or from server)
    try {
        const sessionInfo = await axios.get(
            `${API_BASE}/session/${sessionId}`
        );
        
        if (sessionInfo.data.n_comparisons === 0) {
            showAlert('请先添加比较数据', 'warning');
            return;
        }
    } catch (error) {
        showAlert('无法验证比较数据', 'danger');
        return;
    }
    
    try {
        const device = document.getElementById('device-select').value;
        const sr = parseInt(document.getElementById('sr-select').value);
        
        // Show progress container and give immediate visual feedback
        const progressBar = document.getElementById('progress-bar');
        const progressText = document.getElementById('progress-text');
        const statusText = document.getElementById('status-text');
        document.getElementById('analysis-progress-container').style.display = 'block';
        progressBar.style.width = '5%';
        progressText.textContent = '5%';
        statusText.textContent = 'processing';
        
        // Start analysis
        const response = await axios.post(
            `${API_BASE}/session/${sessionId}/run-analysis`,
            { device, sr }
        );
        
        showAlert('分析已开始', 'info');
        
        // Poll for progress
        let checkCount = 0;
        const pollIntervalMs = 2000; // tighter polling for smoother UI
        const maxChecks = Math.ceil((30 * 60 * 1000) / pollIntervalMs); // 30 minutes
        
        const progressInterval = setInterval(async () => {
            checkCount++;
            
            try {
                const statusResponse = await axios.get(
                    `${API_BASE}/session/${sessionId}`
                );
                
                const progress = statusResponse.data.progress;
                progressBar.style.width = progress + '%';
                progressText.textContent = progress + '%';
                
                if (statusResponse.data.status === 'completed') {
                    clearInterval(progressInterval);
                    statusText.textContent = '✅ 分析完成！';
                    showAlert('分析完成', 'success');
                    displayResults();
                } else if (statusResponse.data.status === 'failed') {
                    clearInterval(progressInterval);
                    statusText.textContent = '❌ 分析失败: ' + statusResponse.data.error;
                    showAlert('分析失败: ' + statusResponse.data.error, 'danger');
                } else {
                    statusText.textContent = statusResponse.data.status;
                }
            } catch (error) {
                console.error('Error checking progress:', error);
            }
            
            if (checkCount > maxChecks) {
                clearInterval(progressInterval);
                showAlert('分析超时', 'warning');
            }
        }, pollIntervalMs);
        
        updateSessionInfo();
    } catch (error) {
        console.error('Error starting analysis:', error);
        showAlert('启动分析失败: ' + error.message, 'danger');
        document.getElementById('analysis-progress-container').style.display = 'none';
    }
}

/**
 * Display analysis results
 */
async function displayResults() {
    try {
        const response = await axios.get(
            `${API_BASE}/session/${sessionId}/results`
        );
        
        if (response.data.status !== 'completed') {
            document.getElementById('results-container').innerHTML = 
                '<p class="text-muted">结果还未准备好</p>';
            return;
        }
        
        const results = response.data.results;
        let html = '<div class="alert alert-success">✅ 分析完成</div>';
        
        // Features info
        html += '<h6>📊 特征提取信息</h6>';
        if (results.features_shape) {
            html += `
                <div class="row">
                    <div class="col-md-4">
                        <div class="metric-card">
                            <h6>样本数</h6>
                            <h3>${results.features_shape[0]}</h3>
                        </div>
                    </div>
                    <div class="col-md-4">
                        <div class="metric-card" style="background: linear-gradient(135deg, #f093fb, #f5576c);">
                            <h6>特征维度</h6>
                            <h3>${results.features_shape[1]}</h3>
                        </div>
                    </div>
                    <div class="col-md-4">
                        <div class="metric-card" style="background: linear-gradient(135deg, #4facfe, #00f2fe);">
                            <h6>总特征值</h6>
                            <h3>${results.features_shape[0] * results.features_shape[1]}</h3>
                        </div>
                    </div>
                </div>
            `;
        }
        
        // MLP metrics
        html += '<h6 class="mt-4">🧠 MLP 模型性能</h6>';
        if (results.mlp_metrics) {
            html += '<div class="table-responsive"><table class="table table-sm">';
            html += '<thead><tr><th>维度</th><th>相关系数</th><th>RMSE</th><th>R²</th></tr></thead><tbody>';
            
            for (let dimension in results.mlp_metrics) {
                const metrics = results.mlp_metrics[dimension];
                const corr = metrics && Number.isFinite(metrics.correlation) ? metrics.correlation : null;
                const rmse = metrics && Number.isFinite(metrics.rmse) ? metrics.rmse : null;
                const r2 = metrics && Number.isFinite(metrics.r_squared) ? metrics.r_squared : null;
                html += `<tr>
                    <td>${dimension}</td>
                    <td>${corr === null ? '—' : corr.toFixed(3)}</td>
                    <td>${rmse === null ? '—' : rmse.toFixed(4)}</td>
                    <td>${r2 === null ? '—' : r2.toFixed(3)}</td>
                </tr>`;
            }
            
            html += '</tbody></table></div>';
        }
        
        // Download buttons (zip / tar.gz / rar)
        html += `
            <div class="mt-4 d-flex gap-2 flex-wrap">
                <button class="btn btn-primary btn-custom" onclick="downloadResults('zip')">
                    <i class="fas fa-download"></i> 下载 ZIP
                </button>
                <button class="btn btn-outline-primary btn-custom" onclick="downloadResults('gztar')">
                    <i class="fas fa-file-archive"></i> 下载 tar.gz
                </button>
                <button class="btn btn-outline-secondary btn-custom" onclick="downloadResults('rar')">
                    <i class="fas fa-file-archive"></i> 下载 RAR
                </button>
            </div>
        `;
        
        document.getElementById('results-container').innerHTML = html;
        
        // Load and display attention visualization
        await displayAttentionVisualization();
        
        // Switch to results tab (check if tab exists first)
        const resultsTab = document.querySelector('[data-bs-target="#tab-results"]');
        if (resultsTab) {
            resultsTab.click();
        }
    } catch (error) {
        console.error('Error displaying results:', error);
        showAlert('无法加载结果: ' + error.message, 'danger');
    }
}

/**
 * Download results
 */
async function downloadResults(format = 'zip') {
    try {
        const response = await axios.get(
            `${API_BASE}/session/${sessionId}/download-results?format=${format}`,
            { responseType: 'blob' }
        );
        
        const url = window.URL.createObjectURL(new Blob([response.data]));
        const link = document.createElement('a');
        link.href = url;
        let suffix;
        if (format === 'zip') suffix = 'zip';
        else if (format === 'rar') suffix = 'rar';
        else suffix = 'tar.gz';
        link.setAttribute('download', `results_${sessionId}.${suffix}`);
        document.body.appendChild(link);
        link.click();
        link.parentElement.removeChild(link);
    } catch (error) {
        console.error('Error downloading results:', error);
        showAlert('下载失败: ' + error.message, 'danger');
    }
}

/**
 * Update session info
 */
async function updateSessionInfo() {
    try {
        const response = await axios.get(
            `${API_BASE}/session/${sessionId}`
        );
        
        const data = response.data;
        
        document.getElementById('file-count').textContent = data.n_audio_files;
        document.getElementById('comparison-count').textContent = data.n_comparisons;
        
        // Update status badge
        const statusBadge = document.getElementById('status-badge');
        if (data.status === 'processing') {
            statusBadge.textContent = '处理中...';
            statusBadge.className = 'status-badge status-processing';
        } else if (data.status === 'completed') {
            statusBadge.textContent = '已完成';
            statusBadge.className = 'status-badge status-completed';
        } else if (data.status === 'failed') {
            statusBadge.textContent = '失败';
            statusBadge.className = 'status-badge status-failed';
        } else {
            statusBadge.textContent = '就绪';
            statusBadge.className = 'status-badge';
        }
    } catch (error) {
        console.error('Error updating session info:', error);
    }
}

/**
 * Show alert message
 */
function showAlert(message, type = 'info') {
    // Create alert element
    const alertHtml = `
        <div class="alert alert-${type} alert-dismissible fade show" role="alert" style="position: fixed; top: 20px; right: 20px; z-index: 9999; min-width: 300px;">
            ${message}
            <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
        </div>
    `;
    
    const alertDiv = document.createElement('div');
    alertDiv.innerHTML = alertHtml;
    document.body.appendChild(alertDiv.firstElementChild);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        const alert = document.body.lastElementChild;
        if (alert.classList.contains('alert')) {
            alert.remove();
        }
    }, 5000);
}

/**
 * Display attention visualization (feature importance)
 */
async function displayAttentionVisualization() {
    try {
        const response = await axios.get(
            `${API_BASE}/session/${sessionId}/attention-viz`
        );
        
        if (!response.data.available) {
            return; // No attention visualization available
        }
        
        const files = response.data.files;
        const dimensionFiles = response.data.dimension_files || {};  // 【V3.2.0】
        const version = response.data.version || 'V3.0.0';
        
        // === 全局特征重要性显示 ===
        let html = `
            <div class="mt-4">
                <h6>🎯 全局特征重要性</h6>
                <p class="text-muted small">${response.data.description}</p>
        `;
        
        // Show preview if PNG exists
        if (files.png) {
            html += `
                <div class="card mb-3">
                    <div class="card-body">
                        <img src="${files.png.preview_url}" 
                             class="img-fluid" 
                             alt="Feature Importance Visualization"
                             style="max-width: 100%; height: auto; border: 1px solid #dee2e6; border-radius: 4px;">
                    </div>
                </div>
            `;
        }
        
        // Download buttons
        html += '<div class="d-flex gap-2 flex-wrap">';
        if (files.pdf) {
            html += `
                <a href="${files.pdf.download_url}" 
                   class="btn btn-sm btn-outline-primary" 
                   download>
                    <i class="fas fa-file-pdf"></i> 下载 PDF (${formatFileSize(files.pdf.size)})
                </a>
            `;
        }
        if (files.png) {
            html += `
                <a href="${files.png.download_url}" 
                   class="btn btn-sm btn-outline-info" 
                   download>
                    <i class="fas fa-file-image"></i> 下载 PNG (${formatFileSize(files.png.size)})
                </a>
            `;
        }
        if (files.csv) {
            html += `
                <button class="btn btn-sm btn-outline-secondary" 
                        onclick="downloadResults('zip')">
                    <i class="fas fa-file-csv"></i> 下载 CSV (在完整结果包中)
                </button>
            `;
        }
        html += '</div></div>';
        
        // Append to results container
        document.getElementById('attention-viz-content').innerHTML = html;
        
        // === 【V3.2.0】维度级特征重要性显示 ===
        if (Object.keys(dimensionFiles).length > 0) {
            displayDimensionWiseFeatureImportance(dimensionFiles);
        }
        
    } catch (error) {
        console.error('Error loading attention visualization:', error);
        // Don't show alert, just silently fail
    }
}

/**
 * 【V3.2.0】Display dimension-wise feature importance
 */
function displayDimensionWiseFeatureImportance(dimensionFiles) {
    const card = document.getElementById('dimension-viz-card');
    const content = document.getElementById('dimension-viz-content');
    
    card.style.display = 'block';
    
    let html = '';
    
    // 显示描述信息
    if (dimensionFiles.description) {
        html += `
            <div class="alert alert-info">
                <i class="fas fa-info-circle"></i> ${dimensionFiles.description}
            </div>
        `;
    }
    
    // 显示热图预览
    if (dimensionFiles.heatmap_png) {
        html += `
            <div class="card mb-3">
                <div class="card-header">
                    <strong>维度×特征热图矩阵</strong>
                    <small class="text-muted">(11个主观维度 × TOP-20客观特征)</small>
                </div>
                <div class="card-body">
                    <img src="${dimensionFiles.heatmap_png.preview_url}" 
                         class="img-fluid" 
                         alt="Dimension-wise Feature Importance Heatmap"
                         style="max-width: 100%; height: auto; border: 1px solid #dee2e6; border-radius: 4px;">
                </div>
            </div>
        `;
    }
    
    // 下载按钮组
    html += '<div class="mt-3"><h6>📥 下载维度级数据</h6>';
    html += '<div class="d-flex gap-2 flex-wrap">';
    
    if (dimensionFiles.csv) {
        html += `
            <a href="${dimensionFiles.csv.download_url}" 
               class="btn btn-sm btn-success" 
               download>
                <i class="fas fa-table"></i> 下载矩阵CSV (${formatFileSize(dimensionFiles.csv.size)})
            </a>
        `;
    }
    
    if (dimensionFiles.heatmap_pdf) {
        html += `
            <a href="${dimensionFiles.heatmap_pdf.download_url}" 
               class="btn btn-sm btn-primary" 
               download>
                <i class="fas fa-file-pdf"></i> 下载热图PDF (${formatFileSize(dimensionFiles.heatmap_pdf.size)})
            </a>
        `;
    }
    
    if (dimensionFiles.heatmap_png) {
        html += `
            <a href="${dimensionFiles.heatmap_png.download_url}" 
               class="btn btn-sm btn-info" 
               download>
                <i class="fas fa-file-image"></i> 下载热图PNG (${formatFileSize(dimensionFiles.heatmap_png.size)})
            </a>
        `;
    }
    
    html += '</div>';
    
    // 显示各维度独立特征图信息
    if (dimensionFiles.per_dimension_count > 0) {
        html += `
            <div class="alert alert-success mt-3">
                <i class="fas fa-chart-bar"></i> 
                <strong>已生成 ${dimensionFiles.per_dimension_count} 个独立维度特征排序图</strong>
                <br>
                <small class="text-muted">
                    每个主观维度的TOP-15重要特征可视化（包含在完整结果包中）
                </small>
            </div>
        `;
    }
    
    html += '</div>';
    
    content.innerHTML = html;
}

/**
 * Format file size
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

// Periodically update session info
setInterval(updateSessionInfo, 30000); // Update every 30 seconds
