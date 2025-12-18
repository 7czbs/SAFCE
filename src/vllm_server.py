"""
vLLM服务管理模块
"""


from dataclasses import dataclass
from typing import Optional
import subprocess as sp
import time
import signal
import os
import requests
import tempfile
from pathlib import Path

from loguru import logger

@dataclass
class VLLMServerConfig:
    model_name: str
    port: int
    local_media_path: str
    api_key: str
    model_type: str

    def __post_init__(self):
        if self.model_type not in ['vlm', 'llm']:
            raise ValueError("model_type must be 'vlm' or 'llm'")

class VLLMServer:
    def __init__(self, config: VLLMServerConfig, print_vllm_log: bool = True):
        self.config: VLLMServerConfig = config
        self.process: Optional[sp.Popen] = None
        self.print_vllm_log: bool = print_vllm_log
        self.log_file: Optional[Path] = None

    def start(self) -> bool:
        if self.is_running():
            logger.warning("vLLM服务已启动")
            return True

        if self.process is not None:
            self._cleanup_process()

        if self.config.model_type == 'vlm':
            cmd = self.start_vlm_server()
        else:
            cmd = self.start_llm_server()

        self.log_file = Path(tempfile.mktemp(suffix='.log', prefix='vllm_server_'))
        
        logger.info(f"启动vLLM服务子进程：{' '.join(cmd)}")
        logger.info(f"日志文件：{self.log_file}")
        try:
            with open(self.log_file, 'w') as log_f:
                self.process = sp.Popen(
                    cmd,
                    stdout=log_f,
                    stderr=sp.STDOUT,
                    text=True,
                    start_new_session=True
                )
            logger.info(f"vLLM服务子进程已启动，PID：{self.process.pid}")
        except (OSError, ValueError) as e:
            logger.error(f"启动vLLM服务子进程失败：{e}")
            self.process = None
            self._cleanup_log_file()
            return False
        except Exception as e:
            logger.error(f"启动vLLM服务子进程时发生未知错误：{e}")
            self.process = None
            self._cleanup_log_file()
            return False
        try:
            if not self._wait_for_server_ready_http(timeout=300):
                logger.error("vLLM服务启动超时或失败")
                self._cleanup_process()
                return False
        except Exception as e:
            logger.error(f"等待vLLM服务启动时发生错误：{e}")
            self._cleanup_process()
            return False

        logger.success("vLLM服务启动成功")
        return True

    def start_vlm_server(self) -> list[str]:
        return [
            "/home/zbs/LabelTagging/.venv/bin/vllm", "serve",
            self.config.model_name,
            "--port", str(self.config.port),
            "--trust-remote-code",
            "--allowed-local-media-path", self.config.local_media_path,
            "--dtype", "auto",
            "--gpu-memory-utilization", "0.95",
            "--api-key", self.config.api_key,
        ]

    def start_llm_server(self) -> list[str]:
        return [
            "/home/zbs/LabelTagging/.venv/bin/vllm", "serve",
            self.config.model_name,
            "--port", str(self.config.port),
            "--trust-remote-code",
            "--dtype", "auto",
            "--gpu-memory-utilization", "0.95",
            "--api-key", self.config.api_key,
        ]

    def stop(self) -> bool:
        if not self.is_running():
            logger.warning("vLLM服务未启动")
            return True

        return self._cleanup_process()

    def _wait_for_server_ready_http(self, timeout: int = 300) -> bool:
        start_time = time.time()
        base_url = f"http://localhost:{self.config.port}"
        
        while True:
            # 检查超时
            if time.time() - start_time > timeout:
                logger.error(f"等待vLLM服务启动超时（{timeout}秒）")
                if self.print_vllm_log and self.log_file and self.log_file.exists():
                    self._print_recent_logs()
                return False

            # 检查进程是否还在运行
            if self.process.poll() is not None:
                logger.error(f"vLLM服务进程意外退出，退出码：{self.process.returncode}")
                if self.log_file and self.log_file.exists():
                    self._print_recent_logs()
                return False

            try:
                # 尝试访问健康检查端点
                response = requests.get(f"{base_url}/health", timeout=5)
                if response.status_code == 200:
                    logger.info("vLLM服务HTTP健康检查通过")
                    return True
            except requests.exceptions.RequestException:
                # 服务还未启动，继续等待
                pass
            
            # 每10秒打印一次日志（如果启用）
            if self.print_vllm_log and int(time.time() - start_time) % 10 == 0:
                self._print_recent_logs()
            
            time.sleep(1)

        return False

    def _print_recent_logs(self, lines: int = 10):
        if not self.log_file or not self.log_file.exists():
            return
            
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                all_lines = f.readlines()
                recent_lines = all_lines[-lines:] if len(all_lines) > lines else all_lines
                if recent_lines:
                    logger.info("vLLM服务最近日志:")
                    for line in recent_lines:
                        logger.info(f"  {line.strip()}")
        except Exception as e:
            logger.warning(f"读取日志文件失败: {e}")

    def _cleanup_log_file(self):
        if self.log_file and self.log_file.exists():
            try:
                self.log_file.unlink()
                logger.debug(f"已删除日志文件: {self.log_file}")
            except Exception as e:
                logger.warning(f"删除日志文件失败: {e}")
            finally:
                self.log_file = None

    def is_running(self) -> bool:
        if self.process is None:
            return False

        return self.process.poll() is None

    def _cleanup_process(self) -> bool:
        success = True
        
        if self.process is not None:
            try:
                pid = self.process.pid
                logger.info(f"正在停止vLLM服务进程，PID：{pid}")

                # 首先尝试优雅关闭
                if self.process.poll() is None:
                    self.process.terminate()

                    # 等待进程优雅退出
                    try:
                        self.process.wait(timeout=10)
                        logger.info("vLLM服务进程已优雅退出")
                    except sp.TimeoutExpired:
                        logger.warning("vLLM服务进程未在10秒内退出，强制终止")

                        # 强制终止进程组
                        try:
                            os.killpg(os.getpgid(pid), signal.SIGKILL)
                            self.process.wait(timeout=5)
                            logger.info("vLLM服务进程已强制终止")
                        except (OSError, sp.TimeoutExpired) as e:
                            logger.error(f"强制终止vLLM服务进程失败：{e}")
                            success = False

                self.process = None
                logger.success("vLLM服务已停止")

            except Exception as e:
                logger.error(f"清理vLLM服务进程时发生错误：{e}")
                self.process = None
                success = False
        
        # 清理日志文件
        self._cleanup_log_file()
        
        return success

    def __del__(self):
        if hasattr(self, 'process') and self.process is not None:
            self._cleanup_process()
