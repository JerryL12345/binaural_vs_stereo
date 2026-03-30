/**
 * 空间音频感知建模系统 - 前端 JavaScript
 */

// Global state
let sessionId = null;
let audioFiles = [];
let comparisonData = [];
let progressPollTimer = null;
let progressAnimationFrame = null;
let renderedProgress = 0;

// API Base URL
const API_BASE = '/api';

function stopProgressAnimation() {
    if (progressAnimationFrame !== null) {
        cancelAnimationFrame(progressAnimationFrame);
        progressAnimationFrame = null;
    }
}

function smoothProgressTo(targetProgress) {
    const progressBar = document.getElementById('progress-bar');
    const progressText = document.getElementById('progress-text');

    if (!progressBar || !progressText) {
        return;
    }

    const boundedTarget = Math.max(0, Math.min(100, Number(targetProgress) || 0));
    stopProgressAnimation();

    const startProgress = renderedProgress;
    const delta = boundedTarget - startProgress;
    const duration = Math.min(1200, Math.max(420, Math.abs(delta) * 22));
    const startTime = performance.now();

    const animate = (timestamp) => {
        const elapsed = timestamp - startTime;
        const ratio = duration === 0 ? 1 : Math.min(elapsed / duration, 1);
        const easedRatio = 1 - Math.pow(1 - ratio, 3);
        renderedProgress = startProgress + delta * easedRatio;

        progressBar.style.width = `${renderedProgress.toFixed(1)}%`;
        progressBar.setAttribute('aria-valuenow', Math.round(renderedProgress));
        progressText.textContent = `${Math.round(renderedProgress)}%`;

        if (ratio < 1) {
            progressAnimationFrame = requestAnimationFrame(animate);
        } else {
            renderedProgress = boundedTarget;
            progressBar.style.width = `${boundedTarget}%`;
            progressBar.setAttribute('aria-valuenow', Math.round(boundedTarget));
            progressText.textContent = `${Math.round(boundedTarget)}%`;
            progressAnimationFrame = null;
        }
    };

    progressAnimationFrame = requestAnimationFrame(animate);
}

function setProgressVisualState(state, message = '') {
    const progressBar = document.getElementById('progress-bar');
    const statusText = document.getElementById('status-text');

    if (!progressBar || !statusText) {
        return;
    }

    progressBar.classList.remove(
        'progress-running',
        'progress-complete',
        'progress-failed',
        'progress-bar-striped',
        'progress-bar-animated'
    );
    statusText.classList.remove('progress-status-running');

    if (state === 'processing') {
        progressBar.classList.add('progress-running');
        progressBar.classList.add('progress-bar-striped', 'progress-bar-animated');
        statusText.classList.add('progress-status-running');
        statusText.textContent = message || '处理中...';
        return;
    }

    stopProgressAnimation();

    if (state === 'completed') {
        progressBar.classList.add('progress-complete');
        statusText.textContent = message || '✅ 分析完成！';
        return;
    }

    if (state === 'failed') {
        progressBar.classList.add('progress-failed');
        statusText.textContent = message || '❌ 分析失败';
        return;
    }

    statusText.textContent = message || '准备中...';
}

function resetProgressUI(initialProgress = 0) {
    renderedProgress = Math.max(0, Math.min(100, Number(initialProgress) || 0));
    smoothProgressTo(renderedProgress);
}

function buildProgressStatusMessage(sessionData) {
    if (!sessionData) {
        return '处理中...';
    }

    if (sessionData.status_message) {
        return sessionData.status_message;
    }

    if (sessionData.stage === 'feature_extraction' && Number.isFinite(sessionData.files_total) && sessionData.files_total > 0) {
        const processed = Number.isFinite(sessionData.files_processed) ? sessionData.files_processed : 0;
        return `提取音频特征中（已处理 ${processed}/${sessionData.files_total} 个文件）`;
    }

    const stageMessages = {
        preparing: '正在准备分析任务...',
        system_initialized: '已初始化分析环境，开始读取比较数据...',
        comparison_loaded: '正在读取比较数据...',
        labels_built: '正在构建差分标签...',
        training_mlp: '正在训练 Attention MLP...',
        saving_results: '正在整理结果...',
        generating_visualizations: '正在生成可视化...',
        completed: '分析完成',
        failed: '分析失败'
    };

    return stageMessages[sessionData.stage] || '处理中...';
}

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

function isSessionNotFoundError(error) {
    return error?.response?.status === 404 && error?.response?.data?.error === 'Session not found';
}

function resetUiForNewSession() {
    audioFiles = [];
    comparisonData = [];

    const audioContainer = document.getElementById('audio-file-list');
    if (audioContainer) {
        audioContainer.innerHTML = '<p class="text-muted">还没有上传任何音频文件</p>';
    }

    const comparisonContainer = document.getElementById('comparison-data-display');
    if (comparisonContainer) {
        comparisonContainer.innerHTML = '<p class="text-muted">当前会话还没有比较数据</p>';
    }

    const objectiveStatus = document.getElementById('objective-features-status');
    if (objectiveStatus) {
        objectiveStatus.textContent = '未上传';
        objectiveStatus.className = 'text-muted';
    }

    const reuseStatus = document.getElementById('feature-reuse-status-text');
    if (reuseStatus) {
        reuseStatus.textContent = '';
    }

    const reuseCheckbox = document.getElementById('reuse-features-check');
    if (reuseCheckbox) {
        reuseCheckbox.checked = false;
    }
}

async function recoverExpiredSession(actionLabel = '当前操作') {
    resetUiForNewSession();
    await initializeSession();
    showAlert(`原会话已失效，系统已自动创建新会话。请重新上传所需数据后再执行${actionLabel}。`, 'warning');
}

/**
 * Setup event listeners
 */
function setupEventListeners() {
    // Audio upload
    document.getElementById('btn-upload-audio').addEventListener('click', uploadAudio);

    const goFeatureUploadBtn = document.getElementById('btn-go-feature-upload');
    if (goFeatureUploadBtn) {
        goFeatureUploadBtn.addEventListener('click', gotoObjectiveFeatureUpload);
    }
    
    // Comparison upload
    document.getElementById('btn-upload-comparison').addEventListener('click', uploadComparison);

    // Objective features upload (optional)
    const uploadFeaturesBtn = document.getElementById('btn-upload-objective-features');
    if (uploadFeaturesBtn) {
        uploadFeaturesBtn.addEventListener('click', uploadObjectiveFeatures);
    }

    const downloadFeaturesBtn = document.getElementById('btn-download-objective-features');
    if (downloadFeaturesBtn) {
        downloadFeaturesBtn.addEventListener('click', downloadObjectiveFeatures);
    }
    
    // Add comparison manually
    document.getElementById('btn-add-comparison').addEventListener('click', addComparisonManual);
    
    // 【V4.0+】特征选择策略单选按钮 (新增)
    const strategyRadios = document.querySelectorAll('input[name="feature-selection-strategy"]');
    strategyRadios.forEach(radio => {
        radio.addEventListener('change', function() {
            const topKSlider = document.getElementById('top-k-slider');
            if (this.value === 'top_k') {
                topKSlider.disabled = false;
            } else {
                topKSlider.disabled = true;
            }
        });
    });
    
    // Top-K 滑块值显示 (新增)
    const topKSlider = document.getElementById('top-k-slider');
    if (topKSlider) {
        topKSlider.addEventListener('input', function() {
            document.getElementById('top-k-value').textContent = this.value;
        });
    }
    
    // Start analysis
    document.getElementById('btn-start-analysis').addEventListener('click', startAnalysis);
    
    // 成对差分策略为固定方案，界面保留只读提示
}

function gotoObjectiveFeatureUpload() {
    const analysisTabLink = document.querySelector('a.nav-link[href="#tab-analysis"]');
    if (analysisTabLink) {
        if (window.bootstrap && bootstrap.Tab) {
            const tab = new bootstrap.Tab(analysisTabLink);
            tab.show();
        } else {
            analysisTabLink.click();
        }
    }

    // Delay to ensure tab content becomes visible before scrolling/focus.
    setTimeout(() => {
        const uploaderCard = document.getElementById('objective-feature-uploader-card');
        if (uploaderCard) {
            uploaderCard.scrollIntoView({ behavior: 'smooth', block: 'center' });
            uploaderCard.classList.add('border', 'border-primary', 'rounded', 'p-2');
            setTimeout(() => uploaderCard.classList.remove('border', 'border-primary', 'rounded', 'p-2'), 1600);
        }

        const input = document.getElementById('objective-features-file');
        if (input) {
            input.focus();
        }
    }, 120);
}

/**
 * Upload objective features CSV (optional)
 */
async function uploadObjectiveFeatures() {
    const fileInput = document.getElementById('objective-features-file');
    const file = fileInput ? fileInput.files[0] : null;

    if (!file) {
        showAlert('请选择客观特征 CSV 文件', 'warning');
        return;
    }

    try {
        const formData = new FormData();
        formData.append('file', file);

        const response = await axios.post(
            `${API_BASE}/session/${sessionId}/objective-features`,
            formData,
            { headers: { 'Content-Type': 'multipart/form-data' } }
        );

        const rows = response.data.rows;
        const featureCount = response.data.feature_count;
        const statusEl = document.getElementById('objective-features-status');
        const reuseCheckbox = document.getElementById('reuse-features-check');
        if (statusEl) {
            statusEl.textContent = `已上传: ${rows} 行 × ${featureCount} 个特征（分析时将直接使用）`;
            statusEl.className = 'text-success small';
        }
        if (reuseCheckbox) {
            reuseCheckbox.checked = true;
        }

        showAlert(`客观特征上传成功: ${rows} 行 × ${featureCount} 列，后续分析将直接使用上传特征`, 'success');
        fileInput.value = '';
        updateSessionInfo();
    } catch (error) {
        if (isSessionNotFoundError(error)) {
            await recoverExpiredSession('客观特征上传');
            return;
        }
        const msg = error?.response?.data?.error || error.message;
        console.error('Objective feature upload error:', error);
        showAlert('客观特征上传失败: ' + msg, 'danger');
    }
}

/**
 * Download uploaded objective features CSV for current session
 */
async function downloadObjectiveFeatures() {
    if (!sessionId) {
        showAlert('会话未初始化', 'danger');
        return;
    }

    try {
        const response = await axios.get(
            `${API_BASE}/session/${sessionId}/download-objective-features`,
            { responseType: 'blob' }
        );

        const url = window.URL.createObjectURL(new Blob([response.data]));
        const link = document.createElement('a');
        link.href = url;
        link.setAttribute('download', `uploaded_objective_features_${sessionId}.csv`);
        document.body.appendChild(link);
        link.click();
        link.parentElement.removeChild(link);
    } catch (error) {
        if (isSessionNotFoundError(error)) {
            await recoverExpiredSession('特征下载');
            return;
        }
        const msg = error?.response?.data?.error || error.message;
        showAlert('下载特征 CSV 失败: ' + msg, 'danger');
    }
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
        if (isSessionNotFoundError(error)) {
            await recoverExpiredSession('音频上传');
            return;
        }
        const msg = error?.response?.data?.error || error.message;
        showAlert('上传失败: ' + msg, 'danger');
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
        if (isSessionNotFoundError(error)) {
            await recoverExpiredSession('比较数据上传');
            return;
        }
        const msg = error?.response?.data?.error || error.message;
        showAlert('上传失败: ' + msg, 'danger');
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
        if (isSessionNotFoundError(error)) {
            await recoverExpiredSession('手动添加比较数据');
            return;
        }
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

    let sessionInfo;
    
    // Check if comparison data exists (either locally or from server)
    try {
        sessionInfo = await axios.get(
            `${API_BASE}/session/${sessionId}`
        );
        
        if (sessionInfo.data.n_comparisons === 0) {
            showAlert('请先添加比较数据', 'warning');
            return;
        }
    } catch (error) {
        if (isSessionNotFoundError(error)) {
            await recoverExpiredSession('分析启动');
            return;
        }
        showAlert('无法验证比较数据', 'danger');
        return;
    }
    
    try {
        if (progressPollTimer) {
            clearInterval(progressPollTimer);
            progressPollTimer = null;
        }

        const device = document.getElementById('device-select').value;
        const sr = parseInt(document.getElementById('sr-select').value);
        const strategy = document.getElementById('strategy-select').value;
        const use_hybrid_strategy = true;
        const use_differential_for_all_dims = true;
        
        // 【V4.0+】特征选择策略和 Top-K 参数 (新增)
        const featureSelectionStrategy = document.querySelector('input[name="feature-selection-strategy"]:checked').value;
        const topK = parseInt(document.getElementById('top-k-slider').value);
        const manualReuseChecked = document.getElementById('reuse-features-check').checked;
        const objectiveFeaturesUploaded = Boolean(sessionInfo.data.objective_features_uploaded);
        const reuseCachedFeatures = manualReuseChecked || objectiveFeaturesUploaded;
        const reuseStatusEl = document.getElementById('feature-reuse-status-text');
        if (reuseStatusEl) {
            reuseStatusEl.textContent = objectiveFeaturesUploaded
                ? '特征复用状态: 已检测到上传特征，分析时将直接使用'
                : (reuseCachedFeatures
                    ? '特征复用状态: 已开启，等待检查缓存...'
                    : '特征复用状态: 已关闭，将重新提取特征');
        }
        
        // Show progress container and give immediate visual feedback
        const progressBar = document.getElementById('progress-bar');
        document.getElementById('analysis-progress-container').style.display = 'block';
        progressBar.style.width = '0%';
        progressBar.setAttribute('aria-valuenow', '0');
        resetProgressUI(5);
        setProgressVisualState('processing', '处理中...');
        
        // Start analysis
        await axios.post(
            `${API_BASE}/session/${sessionId}/run-analysis`,
            {
                device,
                sr,
                use_hybrid_strategy,
                use_differential_for_all_dims,
                feature_selection_strategy: featureSelectionStrategy,
                top_k: topK,
                reuse_cached_features: reuseCachedFeatures
            }
        );
        
        let strategyText = (strategy === 'pairwise_differential')
            ? '成对差分增量建模'
            : '成对差分增量建模';
        showAlert(`分析已开始（${strategyText}）`, 'info');
        
        // Poll for progress
        let checkCount = 0;
        const pollIntervalMs = 2000; // tighter polling for smoother UI
        const maxChecks = Math.ceil((30 * 60 * 1000) / pollIntervalMs); // 30 minutes
        
        progressPollTimer = setInterval(async () => {
            checkCount++;
            
            try {
                const statusResponse = await axios.get(
                    `${API_BASE}/session/${sessionId}`
                );
                
                const progress = statusResponse.data.progress;
                smoothProgressTo(progress);

                const reuseStatus = statusResponse.data.feature_reuse_status;
                if (reuseStatusEl) {
                    if (reuseStatus === 'hit') {
                        reuseStatusEl.textContent = '特征复用状态: 已命中缓存，跳过特征提取';
                    } else if (reuseStatus === 'miss_fallback_extract') {
                        reuseStatusEl.textContent = '特征复用状态: 未命中缓存，已回退为重新提取';
                    } else if (reuseStatus === 'requested') {
                        reuseStatusEl.textContent = '特征复用状态: 已开启，正在检查缓存...';
                    } else {
                        reuseStatusEl.textContent = '特征复用状态: 已关闭，将重新提取特征';
                    }
                }
                
                const statusMessage = buildProgressStatusMessage(statusResponse.data);

                if (statusResponse.data.status === 'completed') {
                    clearInterval(progressPollTimer);
                    progressPollTimer = null;
                    smoothProgressTo(100);
                    setProgressVisualState('completed', `✅ ${statusMessage}`);
                    showAlert('分析完成', 'success');
                    displayResults();
                } else if (statusResponse.data.status === 'failed') {
                    clearInterval(progressPollTimer);
                    progressPollTimer = null;
                    setProgressVisualState('failed', `❌ ${statusMessage}`);
                    showAlert('分析失败: ' + statusResponse.data.error, 'danger');
                } else {
                    setProgressVisualState('processing', statusMessage);
                }
            } catch (error) {
                if (isSessionNotFoundError(error)) {
                    clearInterval(progressPollTimer);
                    progressPollTimer = null;
                    await recoverExpiredSession('分析进度查询');
                    return;
                }
                console.error('Error checking progress:', error);
            }
            
            if (checkCount > maxChecks) {
                clearInterval(progressPollTimer);
                progressPollTimer = null;
                setProgressVisualState('failed', '⚠️ 分析超时');
                showAlert('分析超时', 'warning');
            }
        }, pollIntervalMs);
        
        updateSessionInfo();
    } catch (error) {
        if (isSessionNotFoundError(error)) {
            await recoverExpiredSession('分析启动');
            return;
        }
        console.error('Error starting analysis:', error);
        showAlert('启动分析失败: ' + (error.response?.data?.error || error.message), 'danger');
        setProgressVisualState('failed', '❌ 启动分析失败');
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
        
        // Summary metrics (pairwise differential)
        if (Number.isFinite(results.n_pairs) || Number.isFinite(results.mean_correlation) || Number.isFinite(results.mean_sign_accuracy)) {
            html += '<h6 class="mt-4">📌 增量建模摘要</h6>';
            html += '<div class="row">';
            html += `
                <div class="col-md-4">
                    <div class="metric-card" style="background: linear-gradient(135deg, #43cea2, #185a9d);">
                        <h6>Pair 数量</h6>
                        <h3>${Number.isFinite(results.n_pairs) ? results.n_pairs : '—'}</h3>
                    </div>
                </div>
                <div class="col-md-4">
                    <div class="metric-card" style="background: linear-gradient(135deg, #ff9966, #ff5e62);">
                        <h6>平均相关系数 r</h6>
                        <h3>${Number.isFinite(results.mean_correlation) ? results.mean_correlation.toFixed(3) : '—'}</h3>
                    </div>
                </div>
                <div class="col-md-4">
                    <div class="metric-card" style="background: linear-gradient(135deg, #7f7fd5, #86a8e7);">
                        <h6>平均符号一致率</h6>
                        <h3>${Number.isFinite(results.mean_sign_accuracy) ? results.mean_sign_accuracy.toFixed(3) : '—'}</h3>
                    </div>
                </div>
            `;
            html += '</div>';
        }

        // MLP metrics
        html += '<h6 class="mt-4">🧠 MLP 模型性能</h6>';
        if (results.mlp_metrics) {
            html += '<div class="table-responsive"><table class="table table-sm">';
            html += '<thead><tr><th>维度</th><th>相关系数</th><th>RMSE</th><th>Sign_Accuracy</th><th>R²</th></tr></thead><tbody>';
            
            for (let dimension in results.mlp_metrics) {
                const metrics = results.mlp_metrics[dimension];
                const corr = metrics && Number.isFinite(metrics.correlation) ? metrics.correlation : null;
                const rmse = metrics && Number.isFinite(metrics.rmse) ? metrics.rmse : null;
                const signAcc = metrics && Number.isFinite(metrics.sign_accuracy) ? metrics.sign_accuracy : null;
                const r2 = metrics && Number.isFinite(metrics.r_squared) ? metrics.r_squared : null;
                html += `<tr>
                    <td>${dimension}</td>
                    <td>${corr === null ? '—' : corr.toFixed(3)}</td>
                    <td>${rmse === null ? '—' : rmse.toFixed(4)}</td>
                    <td>${signAcc === null ? '—' : signAcc.toFixed(3)}</td>
                    <td>${r2 === null ? '—' : r2.toFixed(3)}</td>
                </tr>`;
            }
            
            html += '</tbody></table></div>';
        }

        // Comprehensive baseline comparison
        if (results.baseline_comparison) {
            const baselineRows = Object.entries(results.baseline_comparison);
            if (baselineRows.length > 0) {
                const firstRow = baselineRows[0][1] || {};
                const modelColumns = Object.keys(firstRow);

                html += '<h6 class="mt-4">⚖️ 综合基线对比（Sign Accuracy）</h6>';
                html += '<div class="table-responsive"><table class="table table-sm table-striped">';
                html += '<thead><tr><th>维度</th>';
                modelColumns.forEach((columnName) => {
                    html += `<th>${columnName}</th>`;
                });
                html += '</tr></thead><tbody>';

                baselineRows.forEach(([dimension, metrics]) => {
                    const isAverage = dimension === 'Average';
                    html += `<tr${isAverage ? ' class="table-primary fw-bold"' : ''}><td>${dimension}</td>`;
                    modelColumns.forEach((columnName) => {
                        const value = metrics[columnName];
                        html += `<td>${Number.isFinite(value) ? Number(value).toFixed(3) : '—'}</td>`;
                    });
                    html += '</tr>';
                });

                html += '</tbody></table></div>';
            }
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

        const objectiveFeatureStatusEl = document.getElementById('objective-features-status');
        const reuseCheckbox = document.getElementById('reuse-features-check');
        
        document.getElementById('file-count').textContent = data.n_audio_files;
        document.getElementById('comparison-count').textContent = data.n_comparisons;

        if (objectiveFeatureStatusEl) {
            if (data.objective_features_uploaded) {
                objectiveFeatureStatusEl.textContent = `已上传，可直接复用（${data.objective_feature_count || 0} 个特征）`;
                objectiveFeatureStatusEl.className = 'text-success small';
            } else {
                objectiveFeatureStatusEl.textContent = '未上传';
                objectiveFeatureStatusEl.className = 'text-muted';
            }
        }

        if (reuseCheckbox && data.objective_features_uploaded) {
            reuseCheckbox.checked = true;
        }
        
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
        if (isSessionNotFoundError(error)) {
            await recoverExpiredSession('当前会话操作');
            return;
        }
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
        const baselineFiles = response.data.baseline_files || {};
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
        
        // === 综合基线对比柱状图显示 ===
        if (Object.keys(baselineFiles).length > 0) {
            html += `
                <div class="mt-4">
                    <h6>📈 综合基线对比柱状图（论文风格）</h6>
                    <p class="text-muted small">显示各模型在 11 个维度上的平均 Sign Accuracy 与标准差误差线。</p>
            `;

            if (baselineFiles.png) {
                html += `
                    <div class="card mb-3">
                        <div class="card-body">
                            <img src="${baselineFiles.png.preview_url}" 
                                 class="img-fluid" 
                                 alt="Comprehensive Baseline Comparison Bar Chart"
                                 style="max-width: 100%; height: auto; border: 1px solid #dee2e6; border-radius: 4px;">
                        </div>
                    </div>
                `;
            }

            html += '<div class="d-flex gap-2 flex-wrap">';
            if (baselineFiles.pdf) {
                html += `
                    <a href="${baselineFiles.pdf.download_url}" 
                       class="btn btn-sm btn-outline-primary" 
                       download>
                        <i class="fas fa-file-pdf"></i> 下载彩色 PDF (${formatFileSize(baselineFiles.pdf.size)})
                    </a>
                `;
            }
            if (baselineFiles.gray_pdf) {
                html += `
                    <a href="${baselineFiles.gray_pdf.download_url}" 
                       class="btn btn-sm btn-outline-dark" 
                       download>
                        <i class="fas fa-file-pdf"></i> 下载灰度 PDF (${formatFileSize(baselineFiles.gray_pdf.size)})
                    </a>
                `;
            }
            if (baselineFiles.png) {
                html += `
                    <a href="${baselineFiles.png.download_url}" 
                       class="btn btn-sm btn-outline-info" 
                       download>
                        <i class="fas fa-file-image"></i> 下载 PNG (${formatFileSize(baselineFiles.png.size)})
                    </a>
                `;
            }
            html += '</div></div>';

            if (baselineFiles.heatmap_png || baselineFiles.heatmap_pdf || baselineFiles.heatmap_gray_pdf) {
                html += `
                    <div class="mt-4">
                        <h6>🧩 维度 × 模型 Sign Accuracy 热力图</h6>
                        <p class="text-muted small">行为维度名称为行，模型名称为列，颜色（或灰度）表示符号正确率。</p>
                `;

                if (baselineFiles.heatmap_png) {
                    html += `
                        <div class="card mb-3">
                            <div class="card-body">
                                <img src="${baselineFiles.heatmap_png.preview_url}" 
                                     class="img-fluid" 
                                     alt="Baseline Comparison Heatmap"
                                     style="max-width: 100%; height: auto; border: 1px solid #dee2e6; border-radius: 4px;">
                            </div>
                        </div>
                    `;
                }

                html += '<div class="d-flex gap-2 flex-wrap">';
                if (baselineFiles.heatmap_pdf) {
                    html += `
                        <a href="${baselineFiles.heatmap_pdf.download_url}" 
                           class="btn btn-sm btn-outline-primary" 
                           download>
                            <i class="fas fa-file-pdf"></i> 下载热力图彩色 PDF (${formatFileSize(baselineFiles.heatmap_pdf.size)})
                        </a>
                    `;
                }
                if (baselineFiles.heatmap_gray_pdf) {
                    html += `
                        <a href="${baselineFiles.heatmap_gray_pdf.download_url}" 
                           class="btn btn-sm btn-outline-dark" 
                           download>
                            <i class="fas fa-file-pdf"></i> 下载热力图灰度 PDF (${formatFileSize(baselineFiles.heatmap_gray_pdf.size)})
                        </a>
                    `;
                }
                if (baselineFiles.heatmap_png) {
                    html += `
                        <a href="${baselineFiles.heatmap_png.download_url}" 
                           class="btn btn-sm btn-outline-info" 
                           download>
                            <i class="fas fa-file-image"></i> 下载热力图 PNG (${formatFileSize(baselineFiles.heatmap_png.size)})
                        </a>
                    `;
                }
                html += '</div></div>';
            }
        }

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
