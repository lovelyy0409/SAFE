# -*- coding: utf-8 -*-
# Author: Qinghua Liu <liu.11085@osu.edu>
# License: Apache-2.0 License

import pandas as pd
import torch
import random, argparse
from sklearn.preprocessing import MinMaxScaler
from .evaluation.metrics import get_metrics
from .utils.slidingWindows import find_length_rank
from .model_wrapper import *
from .HP_list import Optimal_Uni_algo_HP_dict
from TSB_AD.evaluation.detection_case_plot import plot_detection_case
from .evaluation.fmts_residual_plot import plot_fmts_residual_detector
from .model_wrapper import *
from .model_wrapper import get_last_detector
from.utils.fig import plotFig
# seeding
seed = 2024
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

print("CUDA Available: ", torch.cuda.is_available())
print("cuDNN Version: ", torch.backends.cudnn.version())

if __name__ == '__main__':

    ## ArgumentParser
    parser = argparse.ArgumentParser(description='Running TSB-AD')
    #parser.add_argument('--filename', type=str, default='129_OPPORTUNITY_id_1_HumanActivity_tr_1801_1st_1901.csv')
    #parser.add_argument('--filename', type=str, default='058_SMD_id_2_Facility_tr_1087_1st_1187.csv')
    parser.add_argument('--filename', type=str, default='016_MSL_id_15_Sensor_tr_500_1st_780.csv')
    parser.add_argument('--data_direc', type=str, default='Datasets/TSB-AD-M/')
    parser.add_argument('--save', type=bool, default=False)
    parser.add_argument('--AD_Name', type=str, default='IForest')
    parser.add_argument('--plot', type=bool, default=False)
    parser.add_argument('--plot_dir', type=str, default='benchmark_exp/eval/visualizations/')
    args = parser.parse_args()

    df = pd.read_csv(args.data_direc + args.filename).dropna()
    
    data = df.iloc[:, 0:-1].values.astype(float)
    data_ori = data
    #data = df.loc[0:2000,:].values.astype(float)
    print(data.shape)


    label = df['Label'].astype(int).to_numpy()

    slidingWindow = find_length_rank(data, rank=1)
    train_index = args.filename.split('.')[0].split('_')[-3]
    data_train = data[:int(train_index), :]
    print(Optimal_Uni_algo_HP_dict.keys())
    print("AD_Name =", args.AD_Name)

    Optimal_Det_HP = Optimal_Uni_algo_HP_dict[args.AD_Name]
    # if args.AD_Name == "FMTS":
    #     from TSB_AD.models.FMTS import FMTS
    #     tmp = FMTS(feature_size=data.shape[1])
    #     print("[Params] FMTS:", sum(p.numel() for p in tmp.parameters()))
    #     del tmp
    # exit()

    if args.AD_Name in Semisupervise_AD_Pool:
        print("yes")
        #output,low,high = run_Semisupervise_AD(args.AD_Name, data_train, data, **Optimal_Det_HP)
        output = run_Semisupervise_AD(args.AD_Name, data_train, data, **Optimal_Det_HP)
    elif args.AD_Name in Unsupervise_AD_Pool:
        output = run_Unsupervise_AD(args.AD_Name, data, **Optimal_Det_HP)
    else:
        raise Exception(f"{args.AD_Name} is not defined")

    if isinstance(output, np.ndarray):
        # output = MinMaxScaler(feature_range=(0,1)).fit_transform(output.reshape(-1,1)).ravel()
        # low = MinMaxScaler(feature_range=(0,1)).fit_transform(low.reshape(-1,1)).ravel()
        # high = MinMaxScaler(feature_range=(0,1)).fit_transform(high.reshape(-1,1)).ravel()
        pred = output > (np.mean(output)+3*np.std(output))
        evaluation_result = get_metrics(output, label, slidingWindow=slidingWindow, pred=output > (np.mean(output)+3*np.std(output)))
        #evaluation_result = get_metrics(output, label, slidingWindow=slidingWindow, pred=None)
        print('Evaluation Result: ', evaluation_result)
        # print(len(output))
        # print(len(label))
        # print(len(data_ori))
        #plotFig(data=data_ori,label=label, score=output,slidingWindow=100,fileName="SMD_id_17",modelName="FMTS",plotRange=None,low_score=low,high_score=high)

        # if args.plot:
        #     if args.AD_Name == 'FMTS_Residual':
        #         detector = get_last_detector()
        #         if detector is not None and detector.get_reconstruction_score() is not None:
        #             fig_paths = plot_fmts_residual_detector(
        #                 detector=detector,
        #                 data=data,
        #                 label=label,
        #                 save_dir=args.plot_dir,
        #                 file_name=args.filename,
        #                 model_name=args.AD_Name,
        #                 slidingWindow=slidingWindow,
        #                 pred=pred,
        #                 metrics=evaluation_result,
        #                 save_score_csv=False,
        #             )
        #             print('FMTSResidual visualizations saved: ', fig_paths)
        #     else:
        #         fig_path = plot_detection_case(
        #             data=data,
        #             label=label,
        #             score=output,
        #             save_dir=args.plot_dir,
        #             file_name=args.filename,
        #             model_name=args.AD_Name,
        #             slidingWindow=slidingWindow,
        #             pred=pred,
        #             metrics=evaluation_result,
        #             save_score_csv=True,
        #         )
        #         print('Detection visualization saved: ', fig_path)

    else:
        print(f'At {args.filename}: '+output)


"""
    import numpy as np
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ===================== 【你只需要修改这部分数据】 =====================
# 你的模型输出异常分数 (list 或 numpy 数组都可以)
    anomaly_scores = output  
# 真实标签：1=异常，0=正常 (必须和异常分数长度一致)
    true_labels = label
# ==================================================================

# ---------------------- 3σ 原则计算阈值 ----------------------
    mean = np.mean(anomaly_scores)   # 异常分数均值
    std = np.std(anomaly_scores)     # 异常分数标准差
    threshold = mean + 1 * std       # 3σ 阈值（大于该值视为异常）

# 根据阈值生成预测标签
    pred_labels = (anomaly_scores > threshold).astype(int)

# ---------------------- 计算评估指标 ----------------------
    accuracy = accuracy_score(true_labels, pred_labels)       # 准确率
    precision = precision_score(true_labels, pred_labels)     # 精确率
    recall = recall_score(true_labels, pred_labels)           # 召回率
    f1 = f1_score(true_labels, pred_labels)                   # F1分数

# ---------------------- 输出结果 ----------------------
    print("="*50)
    print(f"异常分数均值: {mean:.4f}")
    print(f"异常分数标准差: {std:.4f}")
    print(f"3σ 异常阈值: {threshold:.4f}")

    print("="*50)
    print(f"【异常检测准确率】: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"精确率: {precision:.4f}")
    print(f"召回率: {recall:.4f}")
    print(f"F1分数: {f1:.4f}")
"""