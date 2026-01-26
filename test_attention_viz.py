#!/usr/bin/env python3
"""
测试注意力可视化功能的完整脚本
"""

import requests
import json
import time
from pathlib import Path

BASE_URL = "http://localhost:5001"

def test_attention_visualization_api():
    """测试注意力可视化API"""
    
    print("=" * 70)
    print("🧪 注意力可视化功能测试")
    print("=" * 70)
    
    # 1. 创建会话
    print("\n1️⃣ 创建测试会话...")
    response = requests.post(f"{BASE_URL}/api/session/create")
    session_id = response.json()['session_id']
    print(f"   ✓ 会话ID: {session_id}")
    
    # 2. 上传测试数据
    print("\n2️⃣ 上传测试数据...")
    
    # 上传音频文件
    test_audio_dir = Path('./test_audio')
    if test_audio_dir.exists():
        audio_files = list(test_audio_dir.glob('*.wav'))[:10]  # 使用前10个
        
        files = [('files', (f.name, open(f, 'rb'), 'audio/wav')) for f in audio_files]
        response = requests.post(
            f"{BASE_URL}/api/session/{session_id}/upload/audio",
            files=files
        )
        
        for f in audio_files:
            open(f, 'rb').close()  # 关闭文件
        
        print(f"   ✓ 已上传 {len(audio_files)} 个音频文件")
    else:
        print("   ⚠️ 测试音频目录不存在，跳过音频上传")
    
    # 上传比较数据
    comparison_file = Path('./test_data/comparison_data.csv')
    if comparison_file.exists():
        with open(comparison_file, 'rb') as f:
            response = requests.post(
                f"{BASE_URL}/api/session/{session_id}/upload/comparison",
                files={'file': ('comparison_data.csv', f, 'text/csv')}
            )
        print(f"   ✓ 已上传比较数据")
    else:
        print("   ⚠️ 测试比较数据不存在")
        print("   💡 请先运行: python generate_example_data.py --n-samples 10")
        return
    
    # 3. 启动分析
    print("\n3️⃣ 启动分析...")
    response = requests.post(f"{BASE_URL}/api/session/{session_id}/start")
    print(f"   ✓ 分析已启动")
    
    # 4. 等待分析完成
    print("\n4️⃣ 等待分析完成...")
    max_wait = 300  # 最多等待5分钟
    elapsed = 0
    
    while elapsed < max_wait:
        response = requests.get(f"{BASE_URL}/api/session/{session_id}/status")
        data = response.json()
        status = data['status']
        progress = data.get('progress', 0)
        
        print(f"   进度: {progress}% - {status}", end='\r')
        
        if status == 'completed':
            print(f"\n   ✓ 分析完成！")
            break
        elif status == 'failed':
            print(f"\n   ✗ 分析失败: {data.get('error', '未知错误')}")
            return
        
        time.sleep(5)
        elapsed += 5
    
    if elapsed >= max_wait:
        print("\n   ✗ 超时")
        return
    
    # 5. 测试注意力可视化API
    print("\n5️⃣ 测试注意力可视化API...")
    response = requests.get(f"{BASE_URL}/api/session/{session_id}/attention-viz")
    data = response.json()
    
    if data['available']:
        print(f"   ✓ 注意力可视化可用")
        print(f"   描述: {data['description']}")
        print(f"\n   可用文件:")
        
        for file_type, file_info in data['files'].items():
            print(f"      • {file_type.upper()}: {file_info['name']} ({file_info['size']} bytes)")
            print(f"        下载地址: {file_info['download_url']}")
            if 'preview_url' in file_info:
                print(f"        预览地址: {file_info['preview_url']}")
    else:
        print(f"   ⚠️ 注意力可视化不可用: {data.get('message', '未知原因')}")
        return
    
    # 6. 测试下载功能
    print("\n6️⃣ 测试下载功能...")
    
    # 下载PDF
    if 'pdf' in data['files']:
        pdf_url = f"{BASE_URL}{data['files']['pdf']['download_url']}"
        response = requests.get(pdf_url)
        if response.status_code == 200:
            output_file = Path(f'./test_feature_importance_{session_id}.pdf')
            output_file.write_bytes(response.content)
            print(f"   ✓ PDF已下载: {output_file} ({len(response.content)} bytes)")
        else:
            print(f"   ✗ PDF下载失败: {response.status_code}")
    
    # 下载PNG
    if 'png' in data['files']:
        png_url = f"{BASE_URL}{data['files']['png']['download_url']}"
        response = requests.get(png_url)
        if response.status_code == 200:
            output_file = Path(f'./test_feature_importance_{session_id}.png')
            output_file.write_bytes(response.content)
            print(f"   ✓ PNG已下载: {output_file} ({len(response.content)} bytes)")
        else:
            print(f"   ✗ PNG下载失败: {response.status_code}")
    
    # 测试预览
    if 'png' in data['files'] and 'preview_url' in data['files']['png']:
        preview_url = f"{BASE_URL}{data['files']['png']['preview_url']}"
        response = requests.get(preview_url)
        if response.status_code == 200:
            print(f"   ✓ 预览功能正常 ({len(response.content)} bytes)")
        else:
            print(f"   ✗ 预览失败: {response.status_code}")
    
    # 7. 验证figures文件夹
    print("\n7️⃣ 验证figures文件夹内容...")
    response = requests.get(f"{BASE_URL}/api/session/{session_id}/figures-list")
    figures_data = response.json()
    
    print(f"   发现 {len(figures_data['figures'])} 个图表文件:")
    for fig in figures_data['figures']:
        print(f"      • {fig['name']} ({fig['size']} bytes)")
    
    # 检查feature_importance是否在列表中
    importance_files = [f for f in figures_data['figures'] 
                       if 'feature_importance' in f['name']]
    if importance_files:
        print(f"\n   ✓ 特征重要性文件已包含在figures文件夹中:")
        for f in importance_files:
            print(f"      • {f['name']}")
    else:
        print(f"\n   ⚠️ 特征重要性文件未找到")
    
    print("\n" + "=" * 70)
    print("✅ 测试完成！")
    print("=" * 70)
    print(f"\n🌐 Web界面: {BASE_URL}")
    print(f"📝 会话ID: {session_id}")
    print(f"\n💡 在Web界面中应该能看到:")
    print("   1. 完整的分析结果")
    print("   2. 注意力可视化图表（特征重要性）")
    print("   3. PDF、PNG下载按钮")
    print("   4. 图表预览")


if __name__ == '__main__':
    try:
        test_attention_visualization_api()
    except KeyboardInterrupt:
        print("\n\n⚠️ 测试被中断")
    except Exception as e:
        print(f"\n\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
