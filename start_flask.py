#!/usr/bin/env python3
"""
Flask 安全启动脚本 - 跨平台版本
自动检查和处理端口占用问题
"""

import os
import sys
import socket
import subprocess
import time
from pathlib import Path

def is_port_in_use(port):
    """检查端口是否被占用"""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(('0.0.0.0', port))
        sock.close()
        return False
    except OSError:
        return True

def get_pid_on_port(port):
    """获取占用端口的进程 PID"""
    try:
        if sys.platform == 'darwin' or sys.platform == 'linux':
            result = subprocess.run(
                f'lsof -ti:{port}',
                shell=True,
                capture_output=True,
                text=True
            )
            if result.stdout.strip():
                return int(result.stdout.strip())
    except Exception:
        pass
    return None

def kill_process(pid):
    """终止进程"""
    try:
        if sys.platform == 'win32':
            os.system(f'taskkill /F /PID {pid}')
        else:
            os.kill(pid, 9)
        return True
    except Exception as e:
        print(f"❌ 无法终止进程: {e}")
        return False

def find_available_port(start_port=5001, max_attempts=10):
    """找到第一个可用的端口"""
    for i in range(max_attempts):
        port = start_port + i
        if not is_port_in_use(port):
            return port
    return None

def main():
    port = 5001
    
    print("=" * 50)
    print("Flask Web UI 安全启动脚本")
    print("=" * 50)
    print()
    
    # Check if port is in use
    if is_port_in_use(port):
        print(f"⚠️  端口 {port} 已被占用")
        
        pid = get_pid_on_port(port)
        if pid:
            print(f"   PID: {pid}")
        
        print()
        print("选择处理方式:")
        print("1) 自动终止占用进程 (推荐)")
        print("2) 使用备用端口")
        print("3) 退出")
        print()
        
        choice = input("请选择 (1-3) [默认: 1]: ").strip() or "1"
        
        if choice == "1":
            if pid and kill_process(pid):
                print(f"✓ 进程 {pid} 已终止")
                time.sleep(1)
            elif pid:
                print("❌ 无法终止进程")
                sys.exit(1)
        elif choice == "2":
            available_port = find_available_port(port)
            if available_port:
                port = available_port
                print(f"✓ 将使用端口 {port}")
            else:
                print("❌ 无可用端口")
                sys.exit(1)
        else:
            print("退出")
            sys.exit(0)
    
    # Final check
    if is_port_in_use(port):
        print(f"❌ 端口 {port} 仍被占用，启动失败")
        sys.exit(1)
    
    print(f"✓ 端口 {port} 可用")
    print()
    print("启动 Flask 应用...")
    print(f"访问: http://localhost:{port}")
    print("按 Ctrl+C 停止服务")
    print()
    print("=" * 50)
    print()
    
    # Set environment variable and import Flask app
    os.environ['FLASK_PORT'] = str(port)
    
    # Change to script directory
    os.chdir(Path(__file__).parent)
    
    # Import and run Flask app
    try:
        import app_flask
        app_flask.app.run(debug=False, host='0.0.0.0', port=port)
    except KeyboardInterrupt:
        print("\n\n✓ 服务已停止")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
