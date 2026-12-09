# # -*- coding: utf-8 -*-
# # Author: Qinghua Liu <liu.11085@osu.edu>
# # License: Apache-2.0 License

# import pandas as pd
# import numpy as np
# import torch
# import random, argparse, time, os, logging
# from TSB_AD.evaluation.metrics import get_metrics
# from TSB_AD.utils.slidingWindows import find_length_rank
# from TSB_AD.model_wrapper import *
# from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict

# # seeding
# seed = 2024
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.cuda.manual_seed_all(seed)
# np.random.seed(seed)
# random.seed(seed)
# torch.backends.cudnn.benchmark = False
# torch.backends.cudnn.deterministic = True

# print("CUDA available: ", torch.cuda.is_available())
# print("cuDNN version: ", torch.backends.cudnn.version())

# if __name__ == '__main__':

#     Start_T = time.time()
#     ## ArgumentParser
#     parser = argparse.ArgumentParser(description='Generating Anomaly Score')
#     parser.add_argument('--dataset_dir', type=str, default='../Datasets/TSB-AD-U/')
#     parser.add_argument('--file_lsit', type=str, default='../Datasets/File_List/TSB-AD-U-Eva.csv')
#     parser.add_argument('--score_dir', type=str, default='eval/score/uni/')
#     parser.add_argument('--save_dir', type=str, default='eval/metrics/uni/')
#     parser.add_argument('--save', type=bool, default=False)
#     parser.add_argument('--AD_Name', type=str, default='IForest')
#     args = parser.parse_args()


#     target_dir = os.path.join(args.score_dir, args.AD_Name)
#     os.makedirs(target_dir, exist_ok = True)
#     logging.basicConfig(filename=f'{target_dir}/000_run_{args.AD_Name}.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

#     file_list = pd.read_csv(args.file_lsit)['file_name'].values
#     Optimal_Det_HP = Optimal_Uni_algo_HP_dict[args.AD_Name]
#     print('Optimal_Det_HP: ', Optimal_Det_HP)

#     write_csv = []
#     for filename in file_list:
#         if os.path.exists(target_dir+'/'+filename.split('.')[0]+'.npy'): continue
#         print('Processing:{} by {}'.format(filename, args.AD_Name))

#         file_path = os.path.join(args.dataset_dir, filename)
#         df = pd.read_csv(file_path).dropna()
#         data = df.iloc[:, 0:-1].values.astype(float)
#         label = df['Label'].astype(int).to_numpy()
#         # print('data: ', data.shape)
#         # print('label: ', label.shape)

#         feats = data.shape[1]
#         slidingWindow = find_length_rank(data[:,0].reshape(-1, 1), rank=1)
#         train_index = filename.split('.')[0].split('_')[-3]
#         data_train = data[:int(train_index), :]

#         start_time = time.time()

#         if args.AD_Name in Semisupervise_AD_Pool:
#             output = run_Semisupervise_AD(args.AD_Name, data_train, data, **Optimal_Det_HP)
#         elif args.AD_Name in Unsupervise_AD_Pool:
#             output = run_Unsupervise_AD(args.AD_Name, data, **Optimal_Det_HP)
#         else:
#             raise Exception(f"{args.AD_Name} is not defined")

#         end_time = time.time()
#         run_time = end_time - start_time

#         if isinstance(output, np.ndarray):
#             logging.info(f'Success at {filename} using {args.AD_Name} | Time cost: {run_time:.3f}s at length {len(label)}')
#             np.save(target_dir+'/'+filename.split('.')[0]+'.npy', output)
#         else:
#             logging.error(f'At {filename}: '+output)

#         ### whether to save the evaluation result
#         if args.save:
#             try:
#                 evaluation_result = get_metrics(output, label, slidingWindow=slidingWindow)
#                 print('evaluation_result: ', evaluation_result)
#                 list_w = list(evaluation_result.values())
#             except:
#                 list_w = [0]*9
#             list_w.insert(0, run_time)
#             list_w.insert(0, filename)
#             write_csv.append(list_w)

#             ## Temp Save
#             col_w = list(evaluation_result.keys())
#             col_w.insert(0, 'Time')
#             col_w.insert(0, 'file')
#             w_csv = pd.DataFrame(write_csv, columns=col_w)
#             w_csv.to_csv(f'{args.save_dir}/{args.AD_Name}.csv', index=False)

# -*- coding: utf-8 -*-
# Author: Qinghua Liu <liu.11085@osu.edu>
# License: Apache-2.0 License

import argparse
import logging
import os
import random
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.model_wrapper import *
from TSB_AD.utils.fig import plotFig
from TSB_AD.utils.slidingWindows import find_length_rank


seed = 2024
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

print("CUDA available: ", torch.cuda.is_available())
print("cuDNN version: ", torch.backends.cudnn.version())


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def get_dataset_group(filename):
    stem = os.path.splitext(os.path.basename(filename))[0]
    before_id = stem.split("_id_")[0]
    parts = before_id.split("_", 1)
    return parts[1] if len(parts) > 1 else before_id


def normalize_score(score):
    score = np.asarray(score).reshape(-1, 1)
    return MinMaxScaler(feature_range=(0, 1)).fit_transform(score).ravel()


def unpack_detector_output(result):
    low_score = None
    high_score = None
    if isinstance(result, tuple):
        output = result[0]
        if len(result) >= 3:
            low_score = result[1]
            high_score = result[2]
    else:
        output = result
    return output, low_score, high_score


def save_csv_with_mean(write_csv, columns, save_path):
    w_csv = pd.DataFrame(write_csv, columns=columns)
    if len(w_csv) > 0:
        mean_row = w_csv.mean(numeric_only=True)
        mean_row["file"] = "MEAN"
        mean_row = mean_row.reindex(w_csv.columns)
        w_csv = pd.concat([w_csv, pd.DataFrame([mean_row])], ignore_index=True)
    w_csv.to_csv(save_path, index=False)


def plot_and_move(
    data,
    label,
    output,
    sliding_window,
    filename,
    model_name,
    plot_dir,
    metrics_dict=None,
    low_score=None,
    high_score=None,
):
    file_stem = os.path.splitext(os.path.basename(filename))[0]
    dataset_group = get_dataset_group(filename)
    final_dir = os.path.join(plot_dir, model_name, dataset_group)
    os.makedirs(final_dir, exist_ok=True)

    plot_score = normalize_score(output)
    plot_low = normalize_score(low_score) if low_score is not None else None
    plot_high = normalize_score(high_score) if high_score is not None else None

    plotFig(
        data=data,
        label=label,
        score=plot_score,
        slidingWindow=sliding_window,
        fileName=file_stem,
        modelName=model_name,
        plotRange=None,
        metrics_dict=metrics_dict,
        low_score=plot_low,
        high_score=plot_high,
    )

    src_path = os.path.join("figures", f"{file_stem}_{model_name}.png".replace(" ", "_"))
    dst_path = os.path.join(final_dir, os.path.basename(src_path))
    if os.path.exists(src_path):
        shutil.move(src_path, dst_path)
        print(f"Figure moved to {dst_path}")
    else:
        logging.warning(f"Expected figure was not found: {src_path}")


if __name__ == "__main__":
    start_t = time.time()

    parser = argparse.ArgumentParser(description="Generating Anomaly Score")
    parser.add_argument("--dataset_dir", type=str, default="../Datasets/TSB-AD-U/")
    parser.add_argument("--file_lsit", type=str, default="../Datasets/File_List/TSB-AD-U-Eva.csv")
    parser.add_argument("--score_dir", type=str, default="eval/score/uni/")
    parser.add_argument("--save_dir", type=str, default="eval/metrics/uni/")
    parser.add_argument("--plot_dir", type=str, default="eval/figures/uni/")
    parser.add_argument("--save", type=str2bool, default=False)
    parser.add_argument("--plot", type=str2bool, default=False)
    parser.add_argument("--AD_Name", type=str, default="IForest")
    args = parser.parse_args()

    target_dir = os.path.join(args.score_dir, args.AD_Name)
    os.makedirs(target_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.plot_dir, exist_ok=True)

    logging.basicConfig(
        filename=f"{target_dir}/000_run_{args.AD_Name}.log",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    file_list = pd.read_csv(args.file_lsit)["file_name"].values
    optimal_det_hp = Optimal_Uni_algo_HP_dict[args.AD_Name]
    print("Optimal_Det_HP: ", optimal_det_hp)

    write_csv = []
    metric_columns = None

    for filename in file_list:
        score_path = os.path.join(target_dir, filename.split(".")[0] + ".npy")
        if os.path.exists(score_path):
            continue

        print("Processing:{} by {}".format(filename, args.AD_Name))

        file_path = os.path.join(args.dataset_dir, filename)
        df = pd.read_csv(file_path).dropna()
        data = df.iloc[:, 0:-1].values.astype(float)
        label = df["Label"].astype(int).to_numpy()

        sliding_window = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
        train_index = filename.split(".")[0].split("_")[-3]
        data_train = data[: int(train_index), :]

        start_time = time.time()

        if args.AD_Name in Semisupervise_AD_Pool:
            result = run_Semisupervise_AD(args.AD_Name, data_train, data, **optimal_det_hp)
        elif args.AD_Name in Unsupervise_AD_Pool:
            result = run_Unsupervise_AD(args.AD_Name, data, **optimal_det_hp)
        else:
            raise Exception(f"{args.AD_Name} is not defined")

        end_time = time.time()
        run_time = end_time - start_time

        output, low_score, high_score = unpack_detector_output(result)

        if isinstance(output, np.ndarray):
            logging.info(
                f"Success at {filename} using {args.AD_Name} | "
                f"Time cost: {run_time:.3f}s at length {len(label)}"
            )
            np.save(score_path, output)
        else:
            logging.error(f"At {filename}: " + str(output))
            continue

        if args.save:
            evaluation_result = None
            try:
                evaluation_result = get_metrics(output, label, slidingWindow=sliding_window)
                print("evaluation_result: ", evaluation_result)
                list_w = list(evaluation_result.values())
                metric_columns = list(evaluation_result.keys())
            except Exception as exc:
                logging.error(f"Metric failed at {filename}: {exc}")
                if metric_columns is None:
                    metric_columns = [
                        "AUC-PR",
                        "AUC-ROC",
                        "VUS-PR",
                        "VUS-ROC",
                        "Standard-F1",
                        "PA-F1",
                        "Event-based-F1",
                        "R-based-F1",
                        "Affiliation-F",
                    ]
                list_w = [0] * len(metric_columns)

            list_w.insert(0, run_time)
            list_w.insert(0, filename)
            write_csv.append(list_w)

            col_w = list(metric_columns)
            col_w.insert(0, "Time")
            col_w.insert(0, "file")
            save_csv_with_mean(write_csv, col_w, f"{args.save_dir}/{args.AD_Name}.csv")

            if args.plot:
                try:
                    plot_and_move(
                        data=data,
                        label=label,
                        output=output,
                        sliding_window=sliding_window,
                        filename=filename,
                        model_name=args.AD_Name,
                        plot_dir=args.plot_dir,
                        metrics_dict=evaluation_result,
                        low_score=low_score,
                        high_score=high_score,
                    )
                except Exception as exc:
                    logging.error(f"Plot failed at {filename}: {exc}")
                    print(f"Plot failed at {filename}: {exc}")

    print(f"Total time cost: {time.time() - start_t:.3f}s")
