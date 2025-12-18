"""工具函数"""

import re
import random
import numpy as np
from loguru import logger
from openai.types.chat.chat_completion import ChatCompletion
from .config import ConfigLoader

def parse_one_response(
    response: ChatCompletion,
    labels_num: int,
    default_logprob: float=-50.0
) -> tuple[np.ndarray, int]:
    # 默认的概率值
    label_logprobs = np.full(labels_num, default_logprob)
    # 1. 获取模型回答
    answer = response.choices[0].message.content
    if answer is None:
        return label_logprobs, random.choice(range(labels_num))
    
    match = re.search(r'\d', answer)
    if match:
        answer = int(match.group(0))
        answer_idx = match.start()
    else:
        return label_logprobs, random.choice(range(labels_num))

    options_logprob = response.choices[0].logprobs.content[answer_idx].top_logprobs # pyright: ignore[reportOptionalMemberAccess, reportOptionalSubscript]
    for option in options_logprob:
        label = option.token
        logprob = option.logprob
        try:
            if 0 <= int(label) < labels_num:
                label_logprobs[int(label)] = logprob
        except ValueError:
            continue

    label_logprobs_np = np.array(label_logprobs)
    shifted = label_logprobs_np - label_logprobs_np.max()
    label_probs_np = np.exp(shifted)
    label_probs = label_probs_np / label_probs_np.sum()

    return label_probs, answer


def setup_logging(config: ConfigLoader):
    logger.remove()
    
    logger.add(
        sink=lambda msg: print(msg, end=""),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO"
    )
    
    log_file_path = config.exp_out_dir / "experiment.log"
    logger.add(
        sink=str(log_file_path),
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        rotation="100 MB",
        retention="7 days",
        encoding="utf-8"
    )
    
    error_log_path = config.exp_out_dir / "error.log"
    logger.add(
        sink=str(error_log_path),
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="ERROR",
        encoding="utf-8"
    )
    
    logger.success("日志系统初始化完成")
    logger.info(f"详细日志保存至: {log_file_path}")
    logger.info(f"错误日志保存至: {error_log_path}")


def generate_experiment_report(experiment_results: list, config: ConfigLoader):
    import json
    from datetime import datetime
    
    report = {
        'experiment_info': {
            'exp_name': config.exp_name,
            'dataset_name': config.dataset.dataset_name,
            'timestamp': datetime.now().isoformat(),
            'total_images': len(config.dataset.image_names),
            'total_groups': len(config.dataset.group_names)
        },
        'model_configs': [
            {
                'model_name': vlm_config.model_name,
                'port': vlm_config.port,
                'type': vlm_config.model_type
            }
            for vlm_config in config.vlm_server_configs
        ],
        'results': []
    }
    
    all_model_names = set()
    for group_result in experiment_results:
        for model_info in group_result['models']:
            all_model_names.add(model_info['model_name'])
    
    for group_result in experiment_results:
        group_name = group_result['group_name']
        group_info = group_result['group_info']
        
        group_report = {
            'group_name': group_name,
            'topic': group_info['topic'],
            'candidates': group_info['candidates'],
            'model_accuracies': {}
        }
        
        for model_info in group_result['models']:
            model_name = model_info['model_name']
            accuracy = model_info['accuracy']
            group_report['model_accuracies'][model_name] = accuracy
        
        report['results'].append(group_report)
    
    model_avg_accuracies = {}
    for model_name in all_model_names:
        accuracies = []
        for group_result in experiment_results:
            for model_info in group_result['models']:
                if model_info['model_name'] == model_name:
                    accuracies.append(model_info['accuracy'])
        model_avg_accuracies[model_name] = np.mean(accuracies) if accuracies else 0.0
    
    report['summary'] = {
        'model_average_accuracies': model_avg_accuracies,
        'best_model': max(model_avg_accuracies.items(), key=lambda x: x[1])[0],
        'best_accuracy': max(model_avg_accuracies.values())
    }
    
    report_path = config.exp_out_dir / "experiment_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    generate_markdown_report(report, config)
    
    logger.info(f"实验报告已保存至: {report_path}")


def generate_markdown_report(report: dict, config: ConfigLoader):
    md_content = []
    
    md_content.append(f"# 实验报告: {report['experiment_info']['exp_name']}\n")
    md_content.append(f"**数据集**: {report['experiment_info']['dataset_name']}\n")
    md_content.append(f"**实验时间**: {report['experiment_info']['timestamp']}\n")
    md_content.append(f"**图片总数**: {report['experiment_info']['total_images']}\n")
    md_content.append(f"**标签组总数**: {report['experiment_info']['total_groups']}\n\n")
    
    md_content.append("## 模型配置\n\n")
    md_content.append("| 模型名称 | 端口 | 类型 |\n")
    md_content.append("|----------|------|------|\n")
    for model_config in report['model_configs']:
        md_content.append(f"| {model_config['model_name']} | {model_config['port']} | {model_config['type']} |\n")
    md_content.append("\n")
    
    md_content.append("## 总体结果\n\n")
    md_content.append(f"**最佳模型**: {report['summary']['best_model']}\n")
    md_content.append(f"**最佳准确率**: {report['summary']['best_accuracy']:.4f}\n\n")
    
    md_content.append("### 各模型平均准确率\n\n")
    md_content.append("| 模型名称 | 平均准确率 |\n")
    md_content.append("|----------|------------|\n")
    for model_name, avg_acc in sorted(report['summary']['model_average_accuracies'].items(), 
                                     key=lambda x: x[1], reverse=True):
        md_content.append(f"| {model_name} | {avg_acc:.4f} |\n")
    md_content.append("\n")
    
    md_content.append("## 各标签组详细结果\n\n")
    for group_result in report['results']:
        group_name = group_result['group_name']
        topic = group_result['topic']
        candidates = group_result['candidates']
        
        md_content.append(f"### {group_name}\n\n")
        md_content.append(f"**主题**: {topic}\n")
        md_content.append(f"**候选标签**: {', '.join(candidates)}\n\n")
        
        md_content.append("| 模型名称 | 准确率 |\n")
        md_content.append("|----------|--------|\n")
        for model_name, accuracy in sorted(group_result['model_accuracies'].items(), 
                                          key=lambda x: x[1], reverse=True):
            md_content.append(f"| {model_name} | {accuracy:.4f} |\n")
        md_content.append("\n")
    
    md_path = config.exp_out_dir / "experiment_report.md"
    with open(md_path, 'w', encoding='utf-8') as f:
        f.writelines(md_content)
    
    logger.info(f"Markdown报告已保存至: {md_path}")

def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours}h {minutes}m {secs:.0f}s"

def softmax(x: np.ndarray, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    x_scaled = x / temperature
    x_max = np.max(x_scaled, axis=axis, keepdims=True)
    x_shifted = x_scaled - x_max
    
    exp_x = np.exp(x_shifted)
    sum_exp_x = np.sum(exp_x, axis=axis, keepdims=True)
    
    return exp_x / sum_exp_x

def check_convergence(current_loss: float, 
                     previous_loss: float, 
                     tolerance: float = 1e-6,
                     relative: bool = True) -> bool:
    if relative:
        if abs(previous_loss) < 1e-12:
            return abs(current_loss - previous_loss) < tolerance
        else:
            return abs(current_loss - previous_loss) / abs(previous_loss) < tolerance
    else:
        return abs(current_loss - previous_loss) < tolerance
