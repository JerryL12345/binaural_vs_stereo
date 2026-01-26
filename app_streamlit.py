"""
空间音频感知建模系统 - Streamlit Web UI

交互式界面用于：
1. 上传和管理音频文件
2. 输入配对比较数据
3. 运行完整分析管道
4. 可视化结果和特征重要性
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import io
import tempfile
import logging
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import soundfile as sf

# Import custom modules
from main_pipeline import SpatialAudioPerceptualSystem
from audio_features import AudioFeatureExtractor
from perceptual_mlp import PerceptualMLPTrainer, PerceptualMLP
from davidson_bt_model import DavidsonBTExtended

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="空间音频感知建模系统",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
    }
    .header-title {
        color: #1f77b4;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .section-header {
        color: #2c3e50;
        font-size: 1.5rem;
        font-weight: bold;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #1f77b4;
        padding-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'system' not in st.session_state:
    st.session_state.system = None
if 'audio_files' not in st.session_state:
    st.session_state.audio_files = []
if 'comparison_data' not in st.session_state:
    st.session_state.comparison_data = None
if 'pipeline_results' not in st.session_state:
    st.session_state.pipeline_results = None
if 'feature_importance' not in st.session_state:
    st.session_state.feature_importance = None


def main():
    """Main application"""
    
    # Header
    st.markdown('<div class="header-title">🎵 空间音频感知建模系统</div>', 
                unsafe_allow_html=True)
    st.markdown("""
    这是一个集成的音频感知分析系统，用于比较双声道和双耳音频的感知特性。
    系统使用 Bradley-Terry 模型、音频特征提取和 Attention MLP 神经网络。
    """)
    
    # Sidebar for navigation
    st.sidebar.title("🔧 导航")
    page = st.sidebar.radio(
        "选择功能模块",
        ["📊 首页", "🎙️ 音频管理", "📝 比较数据", "▶️ 运行分析", "📈 结果查看", "❓ 帮助文档"]
    )
    
    if page == "📊 首页":
        show_home()
    elif page == "🎙️ 音频管理":
        show_audio_management()
    elif page == "📝 比较数据":
        show_comparison_data()
    elif page == "▶️ 运行分析":
        show_pipeline()
    elif page == "📈 结果查看":
        show_results()
    elif page == "❓ 帮助文档":
        show_help()


def show_home():
    """Show home page"""
    st.markdown('<div class="section-header">📊 系统概览</div>', 
                unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            label="🎙️ 已加载音频文件",
            value=len(st.session_state.audio_files)
        )
    
    with col2:
        if st.session_state.comparison_data is not None:
            n_comparisons = len(st.session_state.comparison_data)
        else:
            n_comparisons = 0
        st.metric(
            label="📝 比较数据记录数",
            value=n_comparisons
        )
    
    with col3:
        if st.session_state.pipeline_results is not None:
            st.metric(
                label="✅ 分析状态",
                value="已完成"
            )
        else:
            st.metric(
                label="⏳ 分析状态",
                value="未开始"
            )
    
    st.markdown("""
    ### 系统工作流程
    
    1. **🎙️ 音频管理** - 上传或导入音频文件
    2. **📝 比较数据** - 输入成对比较结果（胜/负/平）
    3. **▶️ 运行分析** - 执行完整的分析管道
    4. **📈 结果查看** - 查看模型结果和特征重要性
    
    ### 主要功能
    
    - **Bradley-Terry 模型**: 从配对比较计算主观分值
    - **音频特征提取**: 提取 60+ 维客观特征（IACC、ILD、频谱等）
    - **Attention MLP**: 非线性感知模型，具有特征注意力机制
    - **特征重要性分析**: 识别影响感知的关键特征
    - **交叉验证**: 使用 LOOCV 评估模型性能
    """)
    
    st.markdown('<div class="section-header">📌 快速开始</div>', 
                unsafe_allow_html=True)
    
    st.info("""
    **第一步：** 在左侧导航栏选择"🎙️ 音频管理"上传音频文件
    
    **第二步：** 选择"📝 比较数据"输入或上传比较结果
    
    **第三步：** 选择"▶️ 运行分析"执行完整分析
    
    **第四步：** 在"📈 结果查看"中查看详细结果
    """)


def show_audio_management():
    """Show audio management interface"""
    st.markdown('<div class="section-header">🎙️ 音频管理</div>', 
                unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["上传音频文件", "查看已加载文件"])
    
    with tab1:
        st.markdown("### 上传音频文件")
        st.info("支持格式: WAV, MP3, FLAC。推荐采样率 44.1 kHz 或 48 kHz，时长 2-10 秒")
        
        uploaded_files = st.file_uploader(
            "选择音频文件 (支持多选)",
            type=["wav", "mp3", "flac"],
            accept_multiple_files=True
        )
        
        if uploaded_files:
            with st.spinner("正在处理音频文件..."):
                temp_dir = tempfile.mkdtemp()
                
                for uploaded_file in uploaded_files:
                    file_path = Path(temp_dir) / uploaded_file.name
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    st.session_state.audio_files.append({
                        'name': uploaded_file.name,
                        'path': str(file_path),
                        'size': uploaded_file.size
                    })
                    
                    st.success(f"✅ 已上传: {uploaded_file.name}")
    
    with tab2:
        st.markdown("### 已加载的音频文件")
        
        if st.session_state.audio_files:
            df_files = pd.DataFrame(st.session_state.audio_files)
            df_files.index = range(1, len(df_files) + 1)
            df_files.index.name = "样本ID"
            
            st.dataframe(
                df_files,
                use_container_width=True,
                column_config={
                    'name': '文件名',
                    'path': '路径',
                    'size': st.column_config.NumberColumn('大小 (字节)', format='%d')
                }
            )
            
            st.markdown(f"**总计**: {len(st.session_state.audio_files)} 个文件")
            
            if st.button("🗑️ 清空所有文件"):
                st.session_state.audio_files = []
                st.rerun()
        else:
            st.warning("还没有上传任何音频文件")


def show_comparison_data():
    """Show comparison data interface"""
    st.markdown('<div class="section-header">📝 比较数据管理</div>', 
                unsafe_allow_html=True)
    
    # PERCEPTUAL DIMENSIONS
    DIMENSIONS = [
        "Brightness (亮度)",
        "Fullness/Thickness (饱满度)",
        "Clarity (清晰度)",
        "Spectral Balance (频谱平衡)",
        "Localization Precision (定位精度)",
        "Movement Continuity (运动连续性)",
        "Source Width (声源宽度)",
        "Source Depth (声源深度)",
        "Envelopment/Immersion (包围感)",
        "Externalization (外化感)",
        "Reverberation Quality (混响质量)",
        "Spatial Depth (空间深度)"
    ]
    
    tab1, tab2 = st.tabs(["上传 CSV", "手动输入"])
    
    with tab1:
        st.markdown("### 上传比较数据 CSV 文件")
        
        st.markdown("""
        **CSV 格式要求**:
        ```
        dimension,sample_i,sample_j,result
        Brightness,0,1,win
        Brightness,0,2,lose
        Brightness,1,2,tie
        ...
        ```
        """)
        
        uploaded_file = st.file_uploader("选择 CSV 文件", type=["csv"])
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.session_state.comparison_data = df
            
            st.success("✅ 数据已加载")
            st.dataframe(df.head(10), use_container_width=True)
            st.markdown(f"**总计**: {len(df)} 条记录")
    
    with tab2:
        st.markdown("### 手动输入比较数据")
        
        if not st.session_state.audio_files:
            st.warning("⚠️ 请先上传音频文件")
            return
        
        n_samples = len(st.session_state.audio_files)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            dimension = st.selectbox("维度", DIMENSIONS, key="dimension_select")
        
        with col2:
            sample_i = st.number_input("样本 I", min_value=0, max_value=n_samples-1)
        
        with col3:
            sample_j = st.number_input("样本 J", min_value=0, max_value=n_samples-1)
        
        with col4:
            result = st.selectbox("结果", ["win", "lose", "tie"])
        
        if st.button("➕ 添加比较记录"):
            if st.session_state.comparison_data is None:
                st.session_state.comparison_data = pd.DataFrame(
                    columns=['dimension', 'sample_i', 'sample_j', 'result']
                )
            
            new_row = pd.DataFrame({
                'dimension': [dimension],
                'sample_i': [sample_i],
                'sample_j': [sample_j],
                'result': [result]
            })
            
            st.session_state.comparison_data = pd.concat(
                [st.session_state.comparison_data, new_row],
                ignore_index=True
            )
            st.success("✅ 已添加")
    
    # Display current data
    if st.session_state.comparison_data is not None:
        st.markdown("### 当前比较数据")
        st.dataframe(
            st.session_state.comparison_data,
            use_container_width=True
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Download data
            csv = st.session_state.comparison_data.to_csv(index=False)
            st.download_button(
                label="📥 下载 CSV",
                data=csv,
                file_name="comparison_data.csv",
                mime="text/csv"
            )
        
        with col2:
            if st.button("🗑️ 清空数据"):
                st.session_state.comparison_data = None
                st.rerun()


def show_pipeline():
    """Show pipeline execution interface"""
    st.markdown('<div class="section-header">▶️ 运行分析管道</div>', 
                unsafe_allow_html=True)
    
    # Check prerequisites
    if not st.session_state.audio_files:
        st.error("❌ 请先上传音频文件")
        return
    
    if st.session_state.comparison_data is None:
        st.error("❌ 请先输入比较数据")
        return
    
    st.info(f"""
    ✅ 已准备: 
    - {len(st.session_state.audio_files)} 个音频文件
    - {len(st.session_state.comparison_data)} 条比较记录
    """)
    
    # Pipeline parameters
    st.markdown("### 管道参数")
    
    col1, col2 = st.columns(2)
    
    with col1:
        device = st.selectbox("计算设备", ["cpu", "cuda"], key="device_select")
        sr = st.selectbox("采样率", [44100, 48000], key="sr_select")
    
    with col2:
        st.markdown("**系统配置**")
        st.text("- 特征维度: 60+ 维")
        st.text("- 模型: Attention MLP")
        st.text("- 评估方法: Leave-One-Out Cross-Validation")
    
    # Run pipeline button
    if st.button("🚀 开始分析 (预计耗时 2-5 分钟)", use_container_width=True):
        with st.spinner("正在执行分析管道..."):
            try:
                # Create temporary directories
                temp_dir = tempfile.mkdtemp()
                audio_dir = Path(temp_dir) / "audio"
                audio_dir.mkdir(parents=True, exist_ok=True)
                output_dir = Path(temp_dir) / "results"
                output_dir.mkdir(parents=True, exist_ok=True)
                
                # Copy audio files
                for i, audio_file in enumerate(st.session_state.audio_files):
                    src = Path(audio_file['path'])
                    dst = audio_dir / f"sample_{i:03d}.wav"
                    if src.exists():
                        import shutil
                        shutil.copy(src, dst)
                
                # Save comparison data
                comparison_file = Path(temp_dir) / "comparison_data.csv"
                st.session_state.comparison_data.to_csv(comparison_file, index=False)
                
                # Initialize and run system
                system = SpatialAudioPerceptualSystem(
                    audio_dir=str(audio_dir),
                    output_dir=str(output_dir),
                    sr=sr,
                    device=device
                )
                
                # Create progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Step 1: Load data
                status_text.text("步骤 1/4: 加载数据...")
                progress_bar.progress(20)
                
                system.load_comparison_data(str(comparison_file))
                
                # Step 2: Extract BT scores
                status_text.text("步骤 2/4: 计算 BT 分值...")
                progress_bar.progress(40)
                
                system.fit_all_bt_models()
                
                # Step 3: Extract features
                status_text.text("步骤 3/4: 提取音频特征...")
                progress_bar.progress(60)
                
                system.extract_all_features()
                
                # Step 4: Train and evaluate MLP
                status_text.text("步骤 4/4: 训练 Attention MLP 模型...")
                progress_bar.progress(80)
                
                system.train_mlp_models()
                
                progress_bar.progress(100)
                status_text.text("✅ 分析完成！")
                
                # Store results
                st.session_state.pipeline_results = {
                    'system': system,
                    'output_dir': str(output_dir)
                }
                
                st.success("✅ 分析管道执行成功！")
                st.info("请到'📈 结果查看'查看详细结果")
                
            except Exception as e:
                st.error(f"❌ 错误: {str(e)}")
                logger.exception("Pipeline execution failed")


def show_results():
    """Show results visualization"""
    st.markdown('<div class="section-header">📈 结果查看</div>', 
                unsafe_allow_html=True)
    
    if st.session_state.pipeline_results is None:
        st.warning("⚠️ 还没有运行分析管道")
        return
    
    system = st.session_state.pipeline_results['system']
    
    tab1, tab2, tab3, tab4 = st.tabs(["模型性能", "BT 分值", "特征提取", "特征重要性"])
    
    with tab1:
        st.markdown("### MLP 模型性能")
        
        if hasattr(system, 'mlp_results') and system.mlp_results:
            for dimension, results in system.mlp_results.items():
                if 'metrics' in results:
                    metrics = results['metrics']
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric(
                            f"相关系数 ({dimension})",
                            f"{metrics.get('correlation', 0):.3f}"
                        )
                    
                    with col2:
                        st.metric(
                            f"RMSE ({dimension})",
                            f"{metrics.get('rmse', 0):.3f}"
                        )
                    
                    with col3:
                        st.metric(
                            f"R² ({dimension})",
                            f"{metrics.get('r_squared', 0):.3f}"
                        )
        else:
            st.info("模型性能数据不可用")
    
    with tab2:
        st.markdown("### Bradley-Terry 分值")
        
        if hasattr(system, 'bt_scores') and system.bt_scores:
            for dimension, scores in system.bt_scores.items():
                if 'bt_values' in scores:
                    bt_vals = scores['bt_values']
                    
                    fig = px.bar(
                        x=range(len(bt_vals)),
                        y=bt_vals,
                        labels={'x': '样本 ID', 'y': 'BT 分值'},
                        title=f"BT 分值 - {dimension}"
                    )
                    st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("### 提取的音频特征")
        
        if hasattr(system, 'features') and system.features:
            feature_matrix = system.features.get('feature_matrix')
            feature_names = system.features.get('feature_names')
            
            if feature_matrix is not None and feature_names is not None:
                st.info(f"特征维度: {feature_matrix.shape}")
                
                # Display feature matrix stats
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("样本数", feature_matrix.shape[0])
                
                with col2:
                    st.metric("特征数", feature_matrix.shape[1])
                
                with col3:
                    st.metric("总特征维度", feature_matrix.shape[0] * feature_matrix.shape[1])
                
                # Show feature names
                st.markdown("**特征列表**")
                st.text_area(
                    "提取的特征",
                    "\n".join(feature_names),
                    height=200,
                    disabled=True
                )
    
    with tab4:
        st.markdown("### 特征重要性分析")
        
        if hasattr(system, 'feature_importance') and system.feature_importance:
            for dimension, importance in system.feature_importance.items():
                if 'attention_weights' in importance:
                    weights = importance['attention_weights']
                    
                    fig = px.bar(
                        x=range(len(weights)),
                        y=weights,
                        labels={'x': '特征 ID', 'y': '注意力权重'},
                        title=f"特征重要性 - {dimension}",
                        color=weights,
                        color_continuous_scale='Viridis'
                    )
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("特征重要性数据不可用")


def show_help():
    """Show help documentation"""
    st.markdown('<div class="section-header">❓ 帮助文档</div>', 
                unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["快速开始", "数据格式", "技术细节", "常见问题"])
    
    with tab1:
        st.markdown("""
        ### 快速开始指南
        
        #### 步骤 1: 准备音频文件
        - 支持格式: WAV, MP3, FLAC
        - 推荐采样率: 44.1 kHz 或 48 kHz
        - 推荐时长: 2-10 秒
        - 声道: 双声道或双耳
        
        #### 步骤 2: 收集配对比较数据
        - 选择两个音频样本进行比较
        - 对感知维度进行评判（赢/输/平）
        - 收集尽可能多的比较（推荐每维度 20+ 条）
        
        #### 步骤 3: 运行分析
        - 上传音频文件和比较数据
        - 选择计算设备（CPU 或 GPU）
        - 点击"开始分析"执行管道
        
        #### 步骤 4: 查看结果
        - 在"结果查看"标签页查看模型性能
        - 分析特征重要性
        - 下载结果报告
        """)
    
    with tab2:
        st.markdown("""
        ### 数据格式要求
        
        #### 音频文件格式
        ```
        audio_samples/
        ├── sample_001.wav
        ├── sample_002.wav
        └── sample_003.wav
        ```
        
        #### 比较数据 CSV 格式
        ```csv
        dimension,sample_i,sample_j,result
        Brightness,0,1,win
        Brightness,0,2,lose
        Brightness,1,2,tie
        Fullness/Thickness,0,1,win
        ```
        
        **维度列表 (12 个感知维度)**:
        - Brightness (亮度)
        - Fullness/Thickness (饱满度)
        - Clarity (清晰度)
        - Spectral Balance (频谱平衡)
        - Localization Precision (定位精度)
        - Movement Continuity (运动连续性)
        - Source Width (声源宽度)
        - Source Depth (声源深度)
        - Envelopment/Immersion (包围感)
        - Externalization (外化感)
        - Reverberation Quality (混响质量)
        - Spatial Depth (空间深度)
        """)
    
    with tab3:
        st.markdown("""
        ### 系统技术架构
        
        #### 1. Bradley-Terry (BT) 模型
        从配对比较计算每个维度的主观分值
        
        #### 2. 音频特征提取
        - **IACC** (Interaural Cross-Correlation): 8 个特征
        - **ILD** (Interaural Level Difference): 8 个特征  
        - **频谱特征**: 30+ 维 (Mel-spectrogram, MFCC 等)
        - **感知特征**: 14 维 (Loudness, Sharpness, Roughness 等)
        
        **总计: 60+ 维统一特征向量**
        
        #### 3. Attention MLP 模型
        - 特征注意力层: 学习特征重要性权重 [0, 1]
        - 编码器 (3 层):
          - 128 维 → BatchNorm → ReLU → Dropout
          - 64 维 → BatchNorm → ReLU → Dropout
          - 32 维 → BatchNorm → ReLU → Dropout
        - 输出层: 12 维 (12 个感知维度预测)
        - 总参数: 23,656
        
        #### 4. 评估方法
        - **Leave-One-Out Cross-Validation (LOOCV)**
        - 逐个样本验证，计算相关系数和 RMSE
        """)
    
    with tab4:
        st.markdown("""
        ### 常见问题
        
        **Q1: 需要多少样本和比较数据?**
        
        A: 推荐：
        - 样本数: 15-30 个
        - 每维度比较数: 20-50 条
        - 总比较数: 240+ 条
        
        **Q2: 分析需要多长时间?**
        
        A: 通常 2-5 分钟，取决于：
        - 样本数和长度
        - 计算设备 (GPU 更快)
        - 系统负载
        
        **Q3: 可以使用 GPU 加速吗?**
        
        A: 是的！在参数中选择"cuda"设备。
        需要 CUDA 11.8+ 和相应的 PyTorch 版本。
        
        **Q4: 特征重要性是什么意思?**
        
        A: 模型的注意力权重显示了每个特征对预测的贡献程度。
        权重越高，特征越重要。
        
        **Q5: 结果的相关系数低于预期?**
        
        A: 尝试：
        - 增加比较数据数量
        - 验证数据质量
        - 检查音频文件格式和质量
        """)


if __name__ == "__main__":
    main()
