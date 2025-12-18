import numpy as np
from openai import OpenAI
from loguru import logger
from tqdm import tqdm
import time
import json
from pathlib import Path
from itertools import product
from src.vllm_server import VLLMServer, VLLMServerConfig
from src.config import ConfigLoader
from src.utils import parse_one_response, generate_experiment_report, setup_logging, format_seconds


def generate_vlm_descriptions(
        group_info: dict,
        vlm_configs: list[VLLMServerConfig],
        images: list[str],
        image_src: str,
        vlm_system_prompt: str,
        vlm_user_prompt: str,
        cache_dir: Path
) -> dict[str, dict]:
    logger.info(f"开始为标签组 '{group_info['name']}' 生成VLM描述")
    logger.info(f"标签组主题: {group_info['topic']}")
    logger.info(f"图片数量: {len(images)}")
    logger.info(f"VLM模型数量: {len(vlm_configs)}")
    
    vlm_results = {}
    
    # 构建VLM提示词
    _vlm_system_prompt = vlm_system_prompt.format(
        topic=group_info["topic"],
        group_name=group_info["name"]
    )
    _vlm_user_prompt = vlm_user_prompt.format(
        topic=group_info["topic"],
        group_name=group_info["name"]
    )
    
    logger.debug(f"VLM系统提示词：\n{_vlm_system_prompt}")
    logger.debug(f"VLM用户提示词：\n{_vlm_user_prompt}")
    
    for vlm_idx, vlm_config in enumerate(vlm_configs):
        vlm_start_time = time.time()
        logger.info(f"[{vlm_idx+1}/{len(vlm_configs)}] 开始处理VLM模型: {vlm_config.model_name}")
        
        # 检查缓存
        cache_file = cache_dir / f"{vlm_config.model_name.replace('/', '_')}_descriptions.json"
        if cache_file.exists():
            logger.info(f"发现缓存文件，加载VLM描述: {cache_file}")
            with open(cache_file, 'r', encoding='utf-8') as f:
                cached_data = json.load(f)
                vlm_results[vlm_config.model_name] = cached_data
                continue
        
        # 启动VLM服务器
        logger.info(f"启动 vLLM 服务器，端口: {vlm_config.port}")
        server = VLLMServer(vlm_config, print_vllm_log=False)
        start_status = server.start()
        if not start_status:
            logger.error("vLLM 服务器启动失败，跳过当前模型执行")
            continue
        
        logger.success("vLLM 服务器启动成功")
        
        # 创建OpenAI客户端
        client = OpenAI(
            base_url=f"http://localhost:{vlm_config.port}/v1",
            api_key=vlm_config.api_key,
        )
        
        descriptions = []
        failed_images = []
        
        # 为每张图片生成描述
        logger.info(f"开始为 {len(images)} 张图片生成描述")
        for img_idx, image_name in enumerate(tqdm(images, desc=f"生成描述 ({vlm_config.model_name})")):
            try:
                image_path = f"file://{image_src}/{image_name}"
                
                response = client.chat.completions.create(
                    model=vlm_config.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": _vlm_system_prompt
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url", 
                                    "image_url": {"url": image_path}
                                },
                                {
                                    "type": "text", 
                                    "text": _vlm_user_prompt
                                }
                            ]
                        }
                    ],
                    temperature=0.0,
                    max_tokens=512
                )
                
                description = response.choices[0].message.content
                if description is None:
                    description = ""
                descriptions.append(description)
                
                # 每处理1000张图片记录一次进度
                if (img_idx + 1) % 1000 == 0:
                    logger.info(f"已处理 {img_idx + 1}/{len(images)} 张图片")
                    
            except Exception as e:
                logger.error(f"处理图片 {image_name} 时发生错误: {str(e)}")
                failed_images.append(image_name)
                descriptions.append("")  # 添加空描述保持数组长度一致
        
        vlm_end_time = time.time()
        vlm_duration = vlm_end_time - vlm_start_time
        
        result_data = {
            "descriptions": descriptions,
            "failed_images": failed_images,
            "processing_time": vlm_duration
        }
        
        vlm_results[vlm_config.model_name] = result_data
        
        # 保存到缓存
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"VLM模型 {vlm_config.model_name} 处理完成")
        logger.info(f"处理时间: {format_seconds(vlm_duration)}")
        logger.info(f"成功处理: {len(images) - len(failed_images)}/{len(images)} 张图片")
        logger.info(f"描述已缓存: {cache_file}")
        
        # 停止VLM服务器
        logger.info("正在停止 vLLM 服务器")
        server.stop()
        logger.success("vLLM 服务器已停止")
    
    logger.success(f"标签组 '{group_info['name']}' 的所有VLM描述生成完成")
    return vlm_results


def generate_llm_predictions(
        group_info: dict,
        llm_configs: list[VLLMServerConfig],
        vlm_descriptions: dict[str, list[str]],
        llm_system_prompt: str,
        llm_user_prompt: str
) -> dict[str, dict]:
    logger.info(f"开始为标签组 '{group_info['name']}' 进行LLM预测")
    logger.info(f"LLM模型数量: {len(llm_configs)}")
    
    llm_results = {}
    
    # 构建带编号的标签列表
    labels = []
    for idx, label in enumerate(group_info['candidates']):
        labels.append(f"{idx} {label}")
    
    # 构建LLM提示词
    _llm_system_prompt = llm_system_prompt.format(
        topic=group_info["topic"],
        labels_and_explanations="\n".join(group_info["explanations"])
    )
    _llm_user_prompt = llm_user_prompt.format(
        group_name=group_info['name'],
        labels=",".join(labels)
    )
    
    logger.debug(f"LLM系统提示词：\n{_llm_system_prompt}")
    logger.debug(f"LLM用户提示词模板：\n{_llm_user_prompt}")
    
    for llm_idx, llm_config in enumerate(llm_configs):
        llm_start_time = time.time()
        logger.info(f"[{llm_idx+1}/{len(llm_configs)}] 开始处理LLM模型: {llm_config.model_name}")
        
        # 启动LLM服务器
        logger.info(f"启动 vLLM 服务器，端口: {llm_config.port}")
        server = VLLMServer(llm_config, print_vllm_log=False)
        start_status = server.start()
        if not start_status:
            logger.error("vLLM 服务器启动失败，跳过当前模型执行")
            continue
        
        logger.success("vLLM 服务器启动成功")
        
        # 创建OpenAI客户端
        client = OpenAI(
            base_url=f"http://localhost:{llm_config.port}/v1",
            api_key=llm_config.api_key,
        )
        
        # 对每个VLM的描述进行预测
        vlm_predictions = {}
        
        for vlm_name, descriptions in vlm_descriptions.items():
            logger.info(f"使用LLM {llm_config.model_name} 处理VLM {vlm_name} 的描述")
            
            matrix = []
            answers = []
            failed_count = 0
            
            for desc_idx, description in enumerate(tqdm(descriptions, desc=f"LLM预测 ({llm_config.model_name}-{vlm_name})")):
                try:
                    if not description.strip():
                        # 空描述，使用随机预测
                        matrix.append(np.zeros(len(group_info['candidates'])))
                        answers.append(-1)
                        failed_count += 1
                        continue
                    
                    # 构建完整的用户提示词
                    full_user_prompt = f"{_llm_user_prompt}\n\nImage description: {description}"
                    
                    response = client.chat.completions.create(
                        model=llm_config.model_name,
                        messages=[
                            {
                                "role": "system",
                                "content": _llm_system_prompt
                            },
                            {
                                "role": "user",
                                "content": full_user_prompt
                            }
                        ],
                        logprobs=True,
                        top_logprobs=len(group_info['candidates']),
                        temperature=0.0,
                    )
                    
                    # 解析LLM回答
                    label_probs, answer = parse_one_response(
                        response,
                        len(group_info['candidates'])
                    )
                    matrix.append(label_probs)
                    answers.append(answer)
                    
                except Exception as e:
                    logger.error(f"LLM处理第 {desc_idx} 个描述时发生错误: {str(e)}")
                    matrix.append(np.zeros(len(group_info['candidates'])))
                    answers.append(-1)
                    failed_count += 1
            
            vlm_predictions[vlm_name] = {
                "answers": np.array(answers),
                "matrix": np.array(matrix),
                "failed_count": failed_count
            }
        
        llm_end_time = time.time()
        llm_duration = llm_end_time - llm_start_time
        
        llm_results[llm_config.model_name] = {
            "vlm_predictions": vlm_predictions,
            "processing_time": llm_duration
        }
        
        logger.info(f"LLM模型 {llm_config.model_name} 处理完成")
        logger.info(f"处理时间: {format_seconds(llm_duration)}")
        
        # 停止LLM服务器
        logger.info("正在停止 vLLM 服务器")
        server.stop()
        logger.success("vLLM 服务器已停止")
    
    logger.success(f"标签组 '{group_info['name']}' 的所有LLM预测完成")
    return llm_results


def measure_group_prob_matrix_accuracy(
        ground_truth: np.ndarray,
        predicted_answers: np.ndarray
) -> float:
    
    accuracy = np.mean(predicted_answers == ground_truth)
    return accuracy


def main():
    logger.info("=" * 80)
    logger.info("开始执行 VLM+LLM 标签预测实验")
    logger.info("=" * 80)
    
    # 加载配置
    logger.info("加载实验配置...")
    config = ConfigLoader("/home/zbs/LabelTagging/configs/vlm_llm.yaml")
    logger.info(f"实验名称: {config.exp_name}")
    logger.info(f"数据集: {config.dataset.dataset_name}")
    logger.info(f"输出目录: {config.exp_out_dir}")
    
    # 设置日志
    setup_logging(config)
    
    dataset = config.dataset
    scale = 10000
    images = dataset.image_names[:scale]
    group_number = len(dataset.group_names)
    logger.info(f"标签组数量: {group_number}")
    logger.info(f"图片总数: {len(images)}")
    
    # 分离VLM和LLM配置
    vlm_configs = [cfg for cfg in config.vlm_server_configs if cfg.model_type == 'vlm']
    llm_configs = [cfg for cfg in config.vlm_server_configs if cfg.model_type == 'llm']
    
    logger.info(f"VLM 模型数量: {len(vlm_configs)}")
    logger.info(f"LLM 模型数量: {len(llm_configs)}")
    
    # 记录模型配置信息
    logger.info("VLM 模型配置:")
    for i, vlm_config in enumerate(vlm_configs):
        logger.info(f"  [{i+1}] {vlm_config.model_name} (端口: {vlm_config.port})")
    
    logger.info("LLM 模型配置:")
    for i, llm_config in enumerate(llm_configs):
        logger.info(f"  [{i+1}] {llm_config.model_name} (端口: {llm_config.port})")
    
    # 存储所有实验结果
    experiment_results = []
    total_start_time = time.time()

    # 遍历所有的标签组
    for group_idx, group_name in enumerate(dataset.group_names):
        group_start_time = time.time()
        logger.info("=" * 60)
        logger.info(f"处理标签组 [{group_idx+1}/{group_number}]: {group_name}")
        logger.info("=" * 60)
        
        group_info = dataset.group_infos(group_name)
        group_info.update({'name': group_name})
        
        # 创建缓存目录
        cache_dir = config.exp_out_dir / group_name / "vlm_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        # 阶段1：使用VLM生成描述
        logger.info(f"阶段1：为标签组 '{group_name}' 生成VLM描述")
        vlm_results = generate_vlm_descriptions(
            group_info=group_info,
            vlm_configs=vlm_configs,
            images=images,
            image_src=dataset.image_src,
            vlm_system_prompt=config.vlm_system_prompt,
            vlm_user_prompt=config.vlm_user_prompt,
            cache_dir=cache_dir
        )
        
        # 提取VLM描述
        vlm_descriptions = {vlm_name: result["descriptions"] for vlm_name, result in vlm_results.items()}
        
        # 阶段2：使用LLM进行预测
        logger.info(f"阶段2：为标签组 '{group_name}' 进行LLM预测")
        llm_results = generate_llm_predictions(
            group_info=group_info,
            llm_configs=llm_configs,
            vlm_descriptions=vlm_descriptions,
            llm_system_prompt=config.llm_system_prompt,
            llm_user_prompt=config.llm_user_prompt
        )
        
        # 获取真实标签
        logger.info(f"加载标签组 '{group_name}' 的真实标签")
        ground_truth = dataset.get_ground_truth(group_name)[:scale]
        logger.info(f"真实标签统计: {np.bincount(ground_truth)}")
        
        # 计算准确率并保存结果
        group_results = {
            'group_name': group_name,
            'group_info': group_info,
            'combinations': []
        }
        
        logger.info("开始计算准确率并保存结果")
        
        # 遍历所有VLM-LLM组合
        for vlm_name, vlm_result in vlm_results.items():
            for llm_name, llm_result in llm_results.items():
                vlm_predictions = llm_result["vlm_predictions"][vlm_name]
                
                answers = vlm_predictions["answers"]
                prob_matrix = vlm_predictions["matrix"]
                failed_count = vlm_predictions["failed_count"]
                
                # 计算准确率
                accuracy = measure_group_prob_matrix_accuracy(ground_truth, answers)
                
                combination_name = f"{vlm_name}+{llm_name}"
                combination_info = {
                    'combination_name': combination_name,
                    'vlm_model': vlm_name,
                    'llm_model': llm_name,
                    'accuracy': accuracy,
                    'prob_matrix': prob_matrix,
                    'answers': answers,
                    'failed_count': failed_count,
                    'vlm_processing_time': vlm_result["processing_time"],
                    'llm_processing_time': llm_result["processing_time"]
                }
                group_results['combinations'].append(combination_info)
                
                logger.info(f"组合 {combination_name}:")
                logger.info(f"  - 准确率: {accuracy:.4f}")
                logger.info(f"  - 失败数量: {failed_count}")
                
                # 保存概率矩阵
                matrix_save_path = config.exp_out_dir / group_name / f"{combination_name.replace('/', '_').replace('+', '_')}_prob_matrix.npy"
                np.save(matrix_save_path, prob_matrix)
                logger.debug(f"概率矩阵已保存: {matrix_save_path}")
                
                # 保存模型回答
                answers_save_path = config.exp_out_dir / group_name / f"{combination_name.replace('/', '_').replace('+', '_')}_answers.npy"
                np.save(answers_save_path, answers)
                logger.debug(f"模型回答已保存: {answers_save_path}")
        
        # 保存VLM描述
        for vlm_name, vlm_result in vlm_results.items():
            descriptions_save_path = config.exp_out_dir / group_name / f"{vlm_name.replace('/', '_')}_descriptions.json"
            with open(descriptions_save_path, 'w', encoding='utf-8') as f:
                json.dump({
                    "descriptions": vlm_result["descriptions"],
                    "failed_images": vlm_result["failed_images"],
                    "processing_time": vlm_result["processing_time"]
                }, f, ensure_ascii=False, indent=2)
            logger.debug(f"VLM描述已保存: {descriptions_save_path}")
        
        experiment_results.append(group_results)
        
        # 保存真实标签
        gt_save_path = config.exp_out_dir / group_name / "ground_truth.npy"
        np.save(gt_save_path, ground_truth)
        logger.debug(f"真实标签已保存: {gt_save_path}")
        
        group_end_time = time.time()
        group_duration = group_end_time - group_start_time
        logger.info(f"标签组 '{group_name}' 处理完成，耗时: {format_seconds(group_duration)}")
        
        # 记录当前进度
        remaining_groups = group_number - (group_idx + 1)
        if remaining_groups > 0:
            estimated_remaining_time = group_duration * remaining_groups
            logger.info(f"剩余 {remaining_groups} 个标签组，预计还需: {format_seconds(estimated_remaining_time)}")
    
    # 生成实验报告
    logger.info("" + "=" * 60)
    logger.info("开始生成实验报告")
    logger.info("" + "=" * 60)
    # generate_experiment_report(experiment_results, config)  # 需要适配VLM+LLM格式
    
    # 实验总结
    total_end_time = time.time()
    total_duration = total_end_time - total_start_time
    
    logger.info("=" * 80)
    logger.info("实验完成总结")
    logger.info("=" * 80)
    logger.info(f"总耗时: {format_seconds(total_duration)}")
    logger.info(f"处理标签组数: {group_number}")
    logger.info(f"处理图片总数: {len(images) * group_number}")
    logger.info(f"VLM模型数: {len(vlm_configs)}")
    logger.info(f"LLM模型数: {len(llm_configs)}")
    logger.info(f"组合总数: {len(vlm_configs) * len(llm_configs)}")
    logger.info(f"实验结果保存在: {config.exp_out_dir}")
    
    # 记录最佳组合
    best_combinations = {}
    for group_result in experiment_results:
        group_name = group_result['group_name']
        best_acc = 0
        best_combination = ""
        for combination_info in group_result['combinations']:
            if combination_info['accuracy'] > best_acc:
                best_acc = combination_info['accuracy']
                best_combination = combination_info['combination_name']
        best_combinations[group_name] = (best_combination, best_acc)
        logger.info(f"标签组 '{group_name}' 最佳组合: {best_combination} (准确率: {best_acc:.4f})")
    
    logger.success("实验执行完成！")


if __name__ == "__main__":
    main()