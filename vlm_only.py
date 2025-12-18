"""
启动文件
"""
import numpy as np
from openai import OpenAI
from loguru import logger
from tqdm import tqdm
import time
from src.vllm_server import VLLMServer, VLLMServerConfig
from src.config import ConfigLoader
from src.utils import parse_one_response, generate_experiment_report, setup_logging, format_seconds

def generate_group_probs_matrix_vlm(
        group_info: dict,
        model_poll: list[VLLMServerConfig],
        images: list[str],
        image_src: str,
        system_prompt: str,
        user_prompt: str
) -> list[dict]:
    logger.info(f"开始为标签组 '{group_info['name']}' 生成概率矩阵")
    logger.info(f"标签组主题: {group_info['topic']}")
    logger.info(f"候选标签: {group_info['candidates']}")
    logger.info(f"图片数量: {len(images)}")
    logger.info(f"模型数量: {len(model_poll)}")
    
    res = []
    total_models = len(model_poll)

    labels = []
    # 给labels前面加数字
    for idx, label in enumerate(group_info['candidates']):
        labels.append(f"{idx} {label}")

    _system_prompt = system_prompt.format(
        topic=group_info["topic"],
        labels_and_explanations="\n".join(group_info["explanations"])
    )
    _user_prompt = user_prompt.format(
        group_name=group_info['name'],
        labels=",".join(labels)
    )
    logger.debug(f"系统提示此模板为：\n{_system_prompt}")
    logger.debug(f"用户提示词模板为：\n{_user_prompt}")
    
    for model_idx, model_config in enumerate(model_poll):
        model_start_time = time.time()
        logger.info(f"[{model_idx+1}/{total_models}] 开始处理模型: {model_config.model_name}")
        
        # 创建VLLMServer
        logger.info(f"启动 vLLM 服务器，端口: {model_config.port}")
        server = VLLMServer(model_config, print_vllm_log=False)
        start_status = server.start()
        if start_status:
            logger.success("vLLM 服务器启动成功")
        else:
            logger.error("vLLM 服务器启动失败，跳过当前模型执行")
            continue
        
        # 创建OpenAI客户端
        client = OpenAI(
            base_url=f"http://localhost:{model_config.port}/v1",
            api_key=model_config.api_key,
        )
        logger.success("OpenAI 客户端创建成功")

        # 记录大模型生成的概率矩阵和回答
        matrix = []
        answers = []
        failed_images = []

        # 获得N*K的标签logprob矩阵
        logger.info(f"开始处理 {len(images)} 张图片")
        for img_idx, image_name in enumerate(tqdm(images, desc=f"处理图片 ({model_config.model_name})")):
            try:
                image_path = f"file://{image_src}/{image_name}"

                # 与大模型对话
                response = client.chat.completions.create(
                    model=model_config.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": _system_prompt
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
                                    "text": _user_prompt
                                }
                            ]
                        }
                    ],
                    logprobs=True,
                    top_logprobs=len(group_info['candidates']),
                    temperature=0.0,
                )

                # 解析对话结果中的标签概率
                label_probs, answer = parse_one_response(
                    response,
                    len(group_info['candidates'])
                )
                matrix.append(label_probs)
                answers.append(answer)
                
                # 每处理100张图片记录一次进度
                if (img_idx + 1) % 1000 == 0:
                    logger.info(f"已处理 {img_idx + 1}/{len(images)} 张图片")
                    
            except Exception as e:
                logger.error(f"处理图片 {image_name} 时发生错误: {str(e)}")
                failed_images.append(image_name)
                # 添加默认值以保持数组长度一致
                matrix.append(np.zeros(len(group_info['candidates'])))
                answers.append(-1)  # -1 表示处理失败

        model_end_time = time.time()
        model_duration = model_end_time - model_start_time
        
        logger.info(f"模型 {model_config.model_name} 处理完成")
        logger.info(f"处理时间: {format_seconds(model_duration)} 秒")
        logger.info(f"成功处理: {len(images) - len(failed_images)}/{len(images)} 张图片")
        if failed_images:
            logger.warning(f"失败图片数量: {len(failed_images)}")
            logger.warning(f"失败图片列表: {failed_images[:10]}{'...' if len(failed_images) > 10 else ''}")

        res.append({
            'name': model_config.model_name,
            'answer': np.array(answers),
            'matrix': np.array(matrix),
            'failed_images': failed_images,
            'processing_time': model_duration
        })
        
        logger.info("正在停止 vLLM 服务器")
        server.stop()
        logger.success("vLLM 服务器已停止")
    
    logger.success(f"标签组 '{group_info['name']}' 的所有模型处理完成")
    return res

def measure_group_prob_matrix_accuracy(
        ground_truth: np.ndarray,
        predicted_answers: np.ndarray
) -> float:
    # 直接比较预测标签和真实标签
    accuracy = np.mean(predicted_answers == ground_truth)

    return accuracy


def main():
    """主函数"""
    logger.info("=" * 80)
    logger.info("开始执行 VLM 标签预测实验")
    logger.info("=" * 80)
    
    # 加载配置
    logger.info("加载实验配置...")
    config = ConfigLoader("/home/zbs/LabelTagging/configs/vlm_only.yaml")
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
    logger.info(f"VLM 模型数量: {len(config.vlm_server_configs)}")
    
    # 记录模型配置信息
    logger.info("VLM 模型配置:")
    for i, vlm_config in enumerate(config.vlm_server_configs):
        logger.info(f"  [{i+1}] {vlm_config.model_name} (端口: {vlm_config.port})")
    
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
        
        # 使用VLM生成概率矩阵
        logger.info(f"开始为标签组 '{group_name}' 生成预测结果")
        group_matrixes = generate_group_probs_matrix_vlm(
            group_info=group_info,
            model_poll=config.vlm_server_configs,
            images=images,
            image_src=dataset.image_src,
            system_prompt=config.system_prompt,
            user_prompt=config.user_prompt
        )
        
        # 获取真实标签
        logger.info(f"加载标签组 '{group_name}' 的真实标签")
        ground_truth = dataset.get_ground_truth(group_name)[:scale]
        logger.info(f"真实标签统计: {np.bincount(ground_truth)}")
        
        # 计算每个模型的准确率并保存结果
        group_results = {
            'group_name': group_name,
            'group_info': group_info,
            'models': []
        }
        
        logger.info("开始计算准确率并保存结果")
        for model_result in group_matrixes:
            model_name = model_result['name']
            prob_matrix = model_result['matrix']
            answers = model_result['answer']
            failed_images = model_result.get('failed_images', [])
            processing_time = model_result.get('processing_time', 0)
            
            # 计算准确率
            accuracy = measure_group_prob_matrix_accuracy(ground_truth, answers)
            
            model_info = {
                'model_name': model_name,
                'accuracy': accuracy,
                'prob_matrix': prob_matrix,
                'answers': answers,
                'failed_images': failed_images,
                'processing_time': processing_time
            }
            group_results['models'].append(model_info)
            
            logger.info(f"模型 {model_name}:")
            logger.info(f"  - 准确率: {accuracy:.4f}")
            logger.info(f"  - 处理时间: {format_seconds(processing_time)}")
            logger.info(f"  - 失败图片数: {len(failed_images)}")
            
            # 保存概率矩阵
            matrix_save_path = config.exp_out_dir / group_name / f"{model_name.replace('/', '_')}_prob_matrix.npy"
            np.save(matrix_save_path, prob_matrix)
            logger.debug(f"概率矩阵已保存: {matrix_save_path}")
            
            # 保存模型回答
            answers_save_path = config.exp_out_dir / group_name / f"{model_name.replace('/', '_')}_answers.npy"
            np.save(answers_save_path, answers)
            logger.debug(f"模型回答已保存: {answers_save_path}")
            
            # 保存失败图片列表
            if failed_images:
                failed_save_path = config.exp_out_dir / group_name / f"{model_name.replace('/', '_')}_failed_images.txt"
                with open(failed_save_path, 'w', encoding='utf-8') as f:
                    for img in failed_images:
                        f.write(f"{img}\n")
                logger.debug(f"失败图片列表已保存: {failed_save_path}")
        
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
    generate_experiment_report(experiment_results, config)
    
    # 实验总结
    total_end_time = time.time()
    total_duration = total_end_time - total_start_time
    
    logger.info("=" * 80)
    logger.info("实验完成总结")
    logger.info("=" * 80)
    logger.info(f"总耗时: {format_seconds(total_duration)} 分钟)")
    logger.info(f"处理标签组数: {group_number}")
    logger.info(f"处理图片总数: {len(images) * group_number}")
    logger.info(f"使用模型数: {len(config.vlm_server_configs)}")
    logger.info(f"实验结果保存在: {config.exp_out_dir}")
    
    # 记录最佳模型
    best_models = {}
    for group_result in experiment_results:
        group_name = group_result['group_name']
        best_acc = 0
        best_model = ""
        for model_info in group_result['models']:
            if model_info['accuracy'] > best_acc:
                best_acc = model_info['accuracy']
                best_model = model_info['model_name']
        best_models[group_name] = (best_model, best_acc)
        logger.info(f"标签组 '{group_name}' 最佳模型: {best_model} (准确率: {best_acc:.4f})")
    
    logger.success("实验执行完成！")


if __name__ == "__main__":
    main()
