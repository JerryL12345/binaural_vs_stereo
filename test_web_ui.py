#!/usr/bin/env python3
"""
Web UI 系统测试报告生成脚本
"""

import os
import sys
from pathlib import Path
from datetime import datetime

def generate_test_report():
    """生成详细的测试报告"""
    
    report = []
    report.append("=" * 70)
    report.append("🧪 Web UI 系统测试报告")
    report.append("=" * 70)
    report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # 1. Python 版本检查
    report.append("📌 1. 系统环境")
    report.append("-" * 70)
    import sys
    report.append(f"Python 版本: {sys.version.split()[0]}")
    report.append(f"平台: {sys.platform}")
    report.append("")
    
    # 2. 依赖检查
    report.append("📌 2. 依赖库检查")
    report.append("-" * 70)
    
    dependencies = [
        ('streamlit', '>=1.28.0'),
        ('flask', '>=2.3.0'),
        ('pandas', '>=2.0.0'),
        ('numpy', '>=1.24.0'),
        ('plotly', '>=5.17.0'),
        ('torch', '>=2.0.0'),
        ('librosa', '>=0.10.0'),
    ]
    
    all_deps_ok = True
    for dep, version in dependencies:
        try:
            mod = __import__(dep)
            v = getattr(mod, '__version__', 'unknown')
            report.append(f"✅ {dep:<20} v{v}")
        except ImportError as e:
            report.append(f"❌ {dep:<20} 未安装")
            all_deps_ok = False
    report.append("")
    
    # 3. 核心模块检查
    report.append("📌 3. 核心模块检查")
    report.append("-" * 70)
    
    modules = [
        ('davidson_bt_model', 'DavidsonBTExtended'),
        ('audio_features', 'AudioFeatureExtractor'),
        ('perceptual_mlp', 'PerceptualMLP'),
        ('visualization', 'AESVisualization'),
    ]
    
    all_modules_ok = True
    for module_name, class_name in modules:
        try:
            mod = __import__(module_name, fromlist=[class_name])
            cls = getattr(mod, class_name)
            report.append(f"✅ {module_name:30} {class_name}")
        except Exception as e:
            report.append(f"❌ {module_name:30} 导入失败")
            all_modules_ok = False
    report.append("")
    
    # 4. Web UI 文件检查
    report.append("📌 4. Web UI 文件检查")
    report.append("-" * 70)
    
    ui_files = {
        'Web UI': [
            'app_streamlit.py',
            'app_flask.py',
        ],
        'Frontend': [
            'templates/index.html',
            'static/app.js',
        ],
        'Docker': [
            'docker-compose.yml',
            'Dockerfile.streamlit',
            'Dockerfile.flask',
        ],
        'Scripts': [
            'run_web_ui.sh',
            'run_web_ui.bat',
        ],
    }
    
    all_files_ok = True
    for category, files in ui_files.items():
        report.append(f"\n  {category}:")
        for f in files:
            exists = Path(f).exists()
            status = "✅" if exists else "❌"
            report.append(f"    {status} {f}")
            all_files_ok = all_files_ok and exists
    report.append("")
    
    # 5. 数据目录检查
    report.append("\n📌 5. 数据目录检查")
    report.append("-" * 70)
    
    dirs = ['audio_samples', 'data', 'results']
    for d in dirs:
        p = Path(d)
        if p.is_dir():
            count = len(list(p.glob('*')))
            report.append(f"✅ {d:20} ({count} 项)")
        else:
            report.append(f"❌ {d:20} 目录不存在")
            all_files_ok = False
    report.append("")
    
    # 6. 文档检查
    report.append("📌 6. 文档文件检查")
    report.append("-" * 70)
    
    docs = [
        'QUICK_START_WEB_UI.md',
        'WEB_UI_GUIDE.md',
        'WEB_UI_SUMMARY.md',
        'WEB_UI_COMPLETE.md',
    ]
    
    for doc in docs:
        p = Path(doc)
        if p.exists():
            size = p.stat().st_size
            report.append(f"✅ {doc:30} ({size // 1024:.1f} KB)")
        else:
            report.append(f"❌ {doc:30} 不存在")
    report.append("")
    
    # 7. 测试结论
    report.append("📌 7. 测试结论")
    report.append("-" * 70)
    
    if all_deps_ok and all_modules_ok and all_files_ok:
        report.append("✅ 所有测试通过!")
        report.append("")
        report.append("🚀 下一步:")
        report.append("  1. Streamlit: streamlit run app_streamlit.py")
        report.append("  2. Flask:     python app_flask.py")
        report.append("  3. Docker:    docker-compose --profile streamlit up")
        report.append("")
        return_code = 0
    else:
        report.append("❌ 存在测试失败")
        report.append("")
        report.append("⚠️  请检查上述错误并运行:")
        report.append("  pip install -r requirements.txt")
        report.append("")
        return_code = 1
    
    report.append("=" * 70)
    
    # Print report
    report_text = "\n".join(report)
    print(report_text)
    
    # Save report
    report_file = Path("test_report.txt")
    report_file.write_text(report_text)
    print(f"\n💾 报告已保存到: {report_file}")
    
    return return_code

if __name__ == '__main__':
    sys.exit(generate_test_report())
