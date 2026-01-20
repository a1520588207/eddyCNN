import numpy as np
import scipy.io
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset, Dataset, random_split
import os
from datetime import datetime
from tqdm import tqdm
from scipy import ndimage
from matplotlib.patches import Patch
import copy
from matplotlib.colors import ListedColormap, Normalize
from model import EddyDetectionCNN,train_model,predict_global 
from VIS2 import visualize_filtered_eddies, identify_and_filter_eddies, classify_and_process_eddies
from data_set import load_and_preprocess_data,create_data_splits,OceanDataset
from scipy.interpolate import RegularGridInterpolator
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from loess.loess_1d import loess_1d

def _frac_for_len(L, span_px):
    return float(min(0.9, max(3.0 / max(L, 1), (2 * float(span_px) + 1.0) / max(L, 1))))

def _loess_smooth_1d_safe(y, frac, degree=1):
    x = np.arange(y.size, dtype=np.float32)
    m = np.isfinite(y)
    if np.sum(m) < 3:
        return y.astype(float)
    result = loess_1d(x[m], y[m].astype(float), x.astype(float), frac=frac, degree=degree)
    yhat = result[1] if isinstance(result, tuple) else result
    return np.asarray(yhat, dtype=float)

def loess_smooth_2d(arr, span_px=12, degree=1):
    a = np.asarray(arr, dtype=float)
    h, w = a.shape
    frac_x = _frac_for_len(w, span_px)
    frac_y = _frac_for_len(h, span_px)
    tmp = np.empty_like(a)
    for i in range(h):
        tmp[i, :] = _loess_smooth_1d_safe(a[i, :], frac=frac_x, degree=degree)
    out = np.empty_like(a)
    for j in range(w):
        out[:, j] = _loess_smooth_1d_safe(tmp[:, j], frac=frac_y, degree=degree)
    return out

def _loess_smooth_1d_safe_npoints(y, npoints, degree=1):
    x = np.arange(y.size, dtype=np.float32)
    m = np.isfinite(y)
    if np.sum(m) < 3:
        return y.astype(float)
    n = int(max(3, min(npoints, np.sum(m))))
    result = loess_1d(x[m], y[m].astype(float), x.astype(float), degree=degree, npoints=n)
    yhat = result[1] if isinstance(result, tuple) else result
    return np.asarray(yhat, dtype=float)

def loess_smooth_2d_aniso(arr, span_x_px, span_y_px, degree=1):
    a = np.asarray(arr, dtype=float)
    h, w = a.shape
    nx = int(max(3, min(w, 2 * int(span_x_px) + 1)))
    ny = int(max(3, min(h, 2 * int(span_y_px) + 1)))
    tmp = np.empty_like(a)
    for i in range(h):
        tmp[i, :] = _loess_smooth_1d_safe_npoints(a[i, :], npoints=nx, degree=degree)
    out = np.empty_like(a)
    for j in range(w):
        out[:, j] = _loess_smooth_1d_safe_npoints(tmp[:, j], npoints=ny, degree=degree)
    return out

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

# 统一结果保存/读取到桌面 results 目录
BASE_RESULTS_DIR = os.path.join(os.path.expanduser('~'), 'Desktop', 'CNN', 'results')

# cuDNN 后端设置：提高性能并尽量减少 plan 警告
import warnings
try:
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    # 允许 TF32（Ampere+ GPU 有效），可提升吞吐
    torch.backends.cudnn.allow_tf32 = True
    # PyTorch 2.0+ 提供 matmul 精度控制
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('medium')
except Exception as e:
    warnings.warn(f"cuDNN 后端设置失败: {e}")


def eddy_process_train():
   
    import argparse
    import glob
    import numpy as np  # Add this line to ensure np is available in this scope
    
    # 创建命令行参数解析器 - 简化版本
    parser = argparse.ArgumentParser(description='海洋涡旋检测与分析')
    parser.add_argument('--mode', type=str, default='all', choices=['all','predict_only'], help='运行模式: all(训练+预测), predict_only(仅加载最佳模型预测)')
    parser.add_argument('--data', type=str, default='slamesh_ceac.mat',
                        help='数据文件路径')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='学习率')
    parser.add_argument('--min_lat', type=float, default=10, 
                        help='训练数据的最小纬度')
    parser.add_argument('--max_lat', type=float, default=30,
                        help='训练数据的最大纬度')
    parser.add_argument('--min_lon', type=float, default=210,
                        help='训练数据的最小经度')
    parser.add_argument('--max_lon', type=float, default=250,
                        help='训练数据的最大经度')
    
    parser.add_argument('--target', type=str, default='ce', choices=['ce','ac'],
                        help='训练目标: ce(仅气旋), ac(仅反气旋)')
    args = parser.parse_args()
    
    # 创建必要的目录（桌面 results）
    os.makedirs(BASE_RESULTS_DIR, exist_ok=True)
    
    
    # 初始化模型
    # model = EddyDetectionModel(num_classes=3).to(device)  # 错误的类名
    model = EddyDetectionCNN(num_classes=2).to(device)
    
    
        # 加载数据
    print(f"加载数据文件: {args.data}")
        
        # 检查并确保经纬度范围的有效性
    if all(hasattr(args, attr) for attr in ['min_lat', 'max_lat', 'min_lon', 'max_lon']):
             
            
            latlon_range = (args.min_lat, args.max_lat, args.min_lon, args.max_lon)
            print(f"使用指定的经纬度范围进行数据筛选: {latlon_range}")
            
            # load_and_preprocess_data函数将只返回指定经纬度范围内的数据
            eddy_mesh_ce, eddy_mesh_ac, sla_obs, sst_obs = load_and_preprocess_data(
                file_path=args.data, 
                latlon_range=latlon_range  # 使用经纬度范围
            )
            
            print(f"已加载指定经纬度范围内的数据，形状: {sla_obs.shape}")
             
             
    else:
            print("未指定经纬度范围，加载全部数据")
        
        # 保存处理后的数据
    if latlon_range is not None:
            region_file = f'region_lat{args.min_lat}-{args.max_lat}_lon{args.min_lon}-{args.max_lon}.mat'
            scipy.io.savemat(os.path.join(BASE_RESULTS_DIR, region_file), {
                'lat_range': latlon_range[:2],
                'lon_range': latlon_range[2:],
                'eddy_mesh_ce': eddy_mesh_ce,
                'eddy_mesh_ac': eddy_mesh_ac,
                'sla_obs': sla_obs,
                'sst_obs': sst_obs
            })
            print(f"已保存经纬度区域数据到: {region_file}")
        
        # 训练模式
    if args.mode in ['all']:
            print(f"\n=== 开始全球训练模式 ===")
            
            # 按训练目标构建标签：目标类为1，非目标类（含另一类与纯背景）为0，NaN保持为-100忽略
            if args.target == 'ce':
                labels_for_train = np.full_like(eddy_mesh_ce, -100, dtype=eddy_mesh_ce.dtype)
                labels_for_train[(eddy_mesh_ce != 0)] = 1
                labels_for_train[(eddy_mesh_ce == 0)] = 0
            elif args.target == 'ac':
                labels_for_train = np.full_like(eddy_mesh_ac, -100, dtype=eddy_mesh_ac.dtype)
                labels_for_train[(eddy_mesh_ac != 0)] = 1
                labels_for_train[(eddy_mesh_ac == 0)] = 0
            
            # 创建数据集分割（使用目标标签）
            train_loader, val_loader, test_loader = create_data_splits(
                sla_obs, labels_for_train, 
                train_ratio=0.7, 
                val_ratio=0.15, 
                test_ratio=0.15
            )
             
            # 定义损失函数和优化器
            criterion = nn.CrossEntropyLoss(ignore_index=-100)
            optimizer = optim.Adam(model.parameters(), lr=args.lr)
            
            # 训练前尝试加载最佳模型以作为初始权重
            start_epoch = 0
            best_path = os.path.join('checkpoints', f'best_model_{args.target}.pth')
            if os.path.exists(best_path):
                ckpt = torch.load(best_path, map_location=device)
                if 'model_state_dict' in ckpt:
                    model.load_state_dict(ckpt['model_state_dict'])
                    print(f"训练前：已加载最佳模型权重")
                if 'optimizer_state_dict' in ckpt:
                    try:
                        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                        print("训练前：已加载优化器状态")
                    except Exception as e:
                        print(f"优化器状态加载失败，将使用新优化器：{e}")
                if 'epoch' in ckpt:
                    start_epoch = int(ckpt['epoch'])
                    print(f"从 epoch {start_epoch} 继续训练")
            else:
                print("训练前：未找到最佳模型，使用随机初始化权重")
           
            # 训练模型
            model = train_model(
                model, 
                train_loader, 
                val_loader, 
                criterion, 
                optimizer, 
                num_epochs=args.epochs,
                device=device,
                start_epoch=start_epoch,
                checkpoint_tag=args.target
            )
            
            print("训练完成!")
            return model, args.target
    else:
            # 跳过训练，直接加载最佳模型权重（若存在）
            best_path = os.path.join('checkpoints', f'best_model_{args.target}.pth')
            if os.path.exists(best_path):
                ckpt = torch.load(best_path, map_location=device)
                model.load_state_dict(ckpt['model_state_dict'])
                print('predict_only: 已加载最佳模型')
            else:
                print('predict_only: 未找到最佳模型，使用当前初始化权重')
            return model, args.target
    


def eddy_process_predict(model, sla_obs, sst_obs, i, min_area=5, max_area=2000, radius_min=1.0, radius_max=500.0, lat_range=None, lon_range=None, eddy_mesh_ce=None, eddy_mesh_ac=None, target='ce'):
            
            target_bin = None
            if (eddy_mesh_ce is not None) and (eddy_mesh_ac is not None):
                ce_t = eddy_mesh_ce[:, :, i]
                ac_t = eddy_mesh_ac[:, :, i]
                target_bin = np.full_like(ce_t, -100, dtype=np.int64)
                if target == 'ce':
                    target_bin[ce_t != 0] = 1
                    target_bin[ce_t == 0] = 0
                else:
                    target_bin[ac_t != 0] = 1
                    target_bin[ac_t == 0] = 0
            
            global_pred, accuracy, class_accuracy, confusion_mat = predict_global(
                            model, 
                            sla_obs[:,:,i],
                            target_data=target_bin,
                        )

            land_mask_pred = np.isnan(sla_obs[:,:,i]) | (sla_obs[:,:,i] == -100)
            if target == 'ce':
                eddy_mask_ce = np.zeros_like(global_pred, dtype=np.int8)
                eddy_mask_ce[global_pred == 1] = -1
                eddy_mask_bool = (global_pred == 1)
            else:
                eddy_mask_ac = np.zeros_like(global_pred, dtype=np.int8)
                eddy_mask_ac[global_pred == 1] = 1
                eddy_mask_bool = (global_pred == 1)

                
            eddy_mask_bool[land_mask_pred] = False

            sla=sla_obs[:,:,i]
            # 保存global_pred到 .mat（按天 i）

            eddy_type = 'cyclonic' if target == 'ce' else 'anticyclonic'
            filtered_eddies = identify_and_filter_eddies(
                            ssh_data=sla,
                            eddy_mask=eddy_mask_bool,
                            min_area=min_area,
                            max_area=max_area,
                            min_valid_points=2,
                            max_nan_ratio=0,
                            eddy_type=eddy_type)
                        
        
                        
                        # 创建陆地掩码
            val = sst_obs[:, :, i].astype(float)
           # val_save_path = os.path.join(BASE_RESULTS_DIR, f'eddies_{target}', 'val.mat')
           # os.makedirs(os.path.dirname(val_save_path), exist_ok=True)
          #  scipy.io.savemat(val_save_path, {'val': val})
           # print(f"已保存val到: {val_save_path}")
           
# 如有哨兵值，先转 NaN
            val[val == -100] = np.nan

            valid = ~np.isnan(val)
            val_zero = np.where(valid, val, 0.0)

            # 调整SSTA高通滤波参数：更小的尺度、更稳健的边界模式
            sigma_px = 12
            

            H, W = val.shape
            if lat_range is not None and lon_range is not None:
                lat_arr = np.array(lat_range).flatten()
                lon_arr = np.array(lon_range).flatten()
                lat_res = (float(lat_arr[1]) - float(lat_arr[0])) / float(H) if H > 0 else 0.25
                lon_res = (float(lon_arr[1]) - float(lon_arr[0])) / float(W) if W > 0 else 0.25
            else:
                lat_res = 0.25
                lon_res = 0.25
            win_lat_px = int(max(3, round(10.0 / max(lat_res, 1e-12))))
            win_lon_px = int(max(3, round(30.0 / max(lon_res, 1e-12))))
            span_y_px = int(max(1, (win_lat_px - 1) // 2))
            span_x_px = int(max(1, (win_lon_px - 1) // 2))


           
            sst_large_scale = loess_smooth_2d_aniso(val, span_x_px=span_x_px, span_y_px=span_y_px, degree=2)


             

            

# 异常场 = 原场 - 背景场；原始 NaN 位置保持 NaN
            ssta_filtered = val - sst_large_scale
            ssta_filtered[~valid] = np.nan
            
            # 同时保存原值、异常场与大尺度背景场到一个 .mat 文件
            combined_save_path = os.path.join(BASE_RESULTS_DIR, 'eddies', f'sst_components.mat')
            os.makedirs(os.path.dirname(combined_save_path), exist_ok=True)
            scipy.io.savemat(combined_save_path, {
                'val': val,
                'ssta_filtered': ssta_filtered,
                'sst_large_scale': sst_large_scale,
            })
            print(f"已保存val, ssta_filtered, sst_large_scale到: {combined_save_path}")
 
            print(ssta_filtered.dtype)
           
            # 处理SSTA数据
            ssta_filled = ssta_filtered.copy()
            
            ssta_filled[(ssta_filled > 5)|(ssta_filled < -5)] = np.nan

            
            # 生成筛选涡旋的可视化图像（边缘）
            viz_save_path_sla = os.path.join(BASE_RESULTS_DIR, f'eddies_{target}', f'viz_filtered_eddies_{target}_{i}_sla.png')
            viz_save_path_ssta = os.path.join(BASE_RESULTS_DIR, f'eddies_{target}', f'viz_filtered_eddies_{target}_{i}_ssta.png')

            # 基于原始值的缺测掩码（陆地/无数据），用于可视化的陆地填充
            land_mask_sst = np.isnan(val)
            # 为 SLA 可视化构建对应掩码，并将哨兵值/NaN置为 NaN 以避免污染色标
            land_mask_sla = np.isnan(sla) | (sla == -100)
            sla_plot = sla.astype(float).copy()
            sla_plot[land_mask_sla] = np.nan
            
                # 计算用于可视化的经纬度向量（与当前裁剪区域尺寸匹配）
            W, H = sla_plot.shape
            print(f"H: {H}, W: {W}")
            lat_vec, lon_vec = None, None
            if lat_range is not None and lon_range is not None:
                    try:
                        lat_arr = np.array(lat_range).flatten()
                        lon_arr = np.array(lon_range).flatten()
                        min_lat, max_lat = float(lat_arr[0]), float(lat_arr[1])
                        min_lon, max_lon = float(lon_arr[0]), float(lon_arr[1])
                        lat_step = (max_lat - min_lat) / H if H > 0 else 1.0
                        lon_step = (max_lon - min_lon) / W if W > 0 else 1.0

                      
                        lat_vec = np.linspace(min_lat + lat_step/2, max_lat - lat_step/2, H)
                       
                        lon_vec = np.linspace(min_lon + lon_step/2, max_lon - lon_step/2, W)
                    except Exception as e:
                        print(f"经纬度向量构建失败: {e}")
                        lat_vec, lon_vec = None, None
            pred_save_path = os.path.join(BASE_RESULTS_DIR, f'eddies_{target}', f'ssta_filled_{target}_day_{i}.mat')
            os.makedirs(os.path.dirname(pred_save_path), exist_ok=True) 


           


            scipy.io.savemat(pred_save_path, {'ssta_filled': ssta_filled, 'lat_vec': lat_vec, 'lon_vec': lon_vec})
            print(f"已保存ssta_filled到: {pred_save_path}")
            try:
                    visualize_filtered_eddies(
                        ssh_data=sla_plot,
                        prediction=eddy_mask_bool,
                        filtered_eddies=filtered_eddies,
                        land_mask=land_mask_sla,
                        save_path=viz_save_path_sla,
                        title=f'Eddy Detection Result (SLA Day {i})',
                        lon=lon_vec,
                        lat=lat_vec,
                    )
               
               
            except Exception as e:
                    print(f"SLA 可视化失败: {e}")

            # 生成SSTA的筛选涡旋可视化图像
            try:
                    visualize_filtered_eddies(
                        ssh_data=ssta_filled,
                        prediction=eddy_mask_bool,
                        filtered_eddies=filtered_eddies,
                        land_mask=land_mask_sst,
                        save_path=viz_save_path_ssta,
                        title=f'Eddy Detection Result (SSTA Day {i})', 
                        lon=lon_vec,
                        lat=lat_vec,
                    )
            except Exception as e:
                    print(f"SSTA 可视化失败: {e}")

            
            

                        
            
            day_composites = classify_and_process_eddies(
                            ssh_data=ssta_filled,
                            eddy_mask=eddy_mask_bool,
                            filtered_eddies=filtered_eddies,
                            i=i,
                            eddy_type=eddy_type,
                            save_dir=os.path.join(BASE_RESULTS_DIR, f'eddies_{target}'),
                            data_type='ssta',
                            normalize=False,
                            align_orientation=True,
                            alignment_method='tensor',
                            orientation_field_full=sst_large_scale,
                            alignment_pre_filter='lowpass',
                            hp_sigma=24.0,
                            tensor_sigma=2.0,
                            ring_bounds=(1, 26),
                            orientation_axis='normal',
                            radius_min=radius_min,
                            radius_max=radius_max,
                            lon=lon_vec,
                            lat=lat_vec
                        ) 

        

            if day_composites is not None and len(day_composites) >= 4:
                classified_masks = day_composites[2]
                
                print(f"classified_masks的形状: {classified_masks.shape}")
                # 根据classified_masks的结构提取各类掩码
                cyclonic_monopole_mask = classified_masks[0,:,:]
                cyclonic_dipole_mask = classified_masks[1,:,:]
                anticyclonic_monopole_mask = classified_masks[2,:,:]
                anticyclonic_dipole_mask = classified_masks[3,:,:]
                
                # 计算组合掩码
                monopole_mask = cyclonic_monopole_mask | anticyclonic_monopole_mask
                dipole_mask = cyclonic_dipole_mask | anticyclonic_dipole_mask
                eddy_mask = monopole_mask | dipole_mask
                cyclonic_mask = cyclonic_monopole_mask | cyclonic_dipole_mask
                anticyclonic_mask = anticyclonic_monopole_mask | anticyclonic_dipole_mask
                eddy_mask_ce = np.zeros_like(cyclonic_monopole_mask, dtype=np.int8)
                eddy_mask_ce[cyclonic_mask] = -1
                eddy_mask_ac = np.zeros_like(cyclonic_monopole_mask, dtype=np.int8)
                eddy_mask_ac[anticyclonic_mask] = 1
                
                
                individual_eddies = day_composites[4]
                def _collect_rr(rec_arr):
                    rrs = []
                    for k in range(rec_arr.shape[0]):
                        rid = int(rec_arr[k]['eddy_id'])
                        r = float(rec_arr[k]['structure_index'])
                        if rid > 0 and not np.isnan(r):
                            rrs.append(r)
                    return np.asarray(rrs, dtype=np.float32)
                rr_cyclonic_monopole = _collect_rr(individual_eddies[0, 0])
                rr_cyclonic_dipole = _collect_rr(individual_eddies[0, 1])
                rr_anticyclonic_monopole = _collect_rr(individual_eddies[1, 0])
                rr_anticyclonic_dipole = _collect_rr(individual_eddies[1, 1])

                truth_eddy_mask = None
                truth_monopole_mask = None
                truth_dipole_mask = None
                truth_cyclonic_mask = None
                truth_anticyclonic_mask = None
                truth_cyclonic_monopole_mask = None
                truth_cyclonic_dipole_mask = None
                truth_anticyclonic_monopole_mask = None
                truth_anticyclonic_dipole_mask = None
                rr_truth_cyclonic_monopole = np.array([], dtype=np.float32)
                rr_truth_cyclonic_dipole = np.array([], dtype=np.float32)
                rr_truth_anticyclonic_monopole = np.array([], dtype=np.float32)
                rr_truth_anticyclonic_dipole = np.array([], dtype=np.float32)

                if (eddy_mesh_ce is not None) or (eddy_mesh_ac is not None):
                    ce_truth = eddy_mesh_ce[:, :, i] if eddy_mesh_ce is not None else np.zeros_like(sla)
                    ac_truth = eddy_mesh_ac[:, :, i] if eddy_mesh_ac is not None else np.zeros_like(sla)
                    land_mask_truth = np.isnan(sla)
                    if target == 'ce':
                        truth_mask_bool = (ce_truth != 0)
                    else:
                        truth_mask_bool = (ac_truth != 0)
                    truth_mask_bool = truth_mask_bool & (~land_mask_truth)
                    filtered_eddies_truth = identify_and_filter_eddies(
                        ssh_data=sla,
                        eddy_mask=truth_mask_bool,
                        min_area=min_area,
                        max_area=max_area,
                        min_valid_points=2,
                        max_nan_ratio=0,
                        eddy_type=('cyclonic' if target == 'ce' else 'anticyclonic')
                    )
                    day_composites_truth = classify_and_process_eddies(
                        ssh_data=ssta_filled,
                        eddy_mask=truth_mask_bool,
                        filtered_eddies=filtered_eddies_truth,
                        i=i,
                        eddy_type=('cyclonic' if target == 'ce' else 'anticyclonic'),
                        save_dir=os.path.join(BASE_RESULTS_DIR, 'eddies'),
                        data_type='ssta',
                        normalize=False,
                        align_orientation=True,
                        alignment_method='tensor',
                        orientation_field_full=sst_large_scale,
                        alignment_pre_filter='lowpass',
                        hp_sigma=24.0,
                        tensor_sigma=2.0,
                        ring_bounds=(1, 26),
                        orientation_axis='normal',
                        radius_min=radius_min,
                        radius_max=radius_max,
                        lon=lon_vec,
                        lat=lat_vec
                    )
                    classified_masks_truth = day_composites_truth[2]
                    truth_cyclonic_monopole_mask = classified_masks_truth[0, :, :]
                    truth_cyclonic_dipole_mask = classified_masks_truth[1, :, :]
                    truth_anticyclonic_monopole_mask = classified_masks_truth[2, :, :]
                    truth_anticyclonic_dipole_mask = classified_masks_truth[3, :, :]
                    truth_monopole_mask = truth_cyclonic_monopole_mask | truth_anticyclonic_monopole_mask
                    truth_dipole_mask = truth_cyclonic_dipole_mask | truth_anticyclonic_dipole_mask
                    truth_eddy_mask = truth_monopole_mask | truth_dipole_mask
                    truth_cyclonic_mask = truth_cyclonic_monopole_mask | truth_cyclonic_dipole_mask
                    truth_anticyclonic_mask = truth_anticyclonic_monopole_mask | truth_anticyclonic_dipole_mask
                    individual_eddies_truth = day_composites_truth[4]
                    rr_truth_cyclonic_monopole = _collect_rr(individual_eddies_truth[0, 0])
                    rr_truth_cyclonic_dipole = _collect_rr(individual_eddies_truth[0, 1])
                    rr_truth_anticyclonic_monopole = _collect_rr(individual_eddies_truth[1, 0])
                    rr_truth_anticyclonic_dipole = _collect_rr(individual_eddies_truth[1, 1])
                    try:
                        comps_pred = day_composites[1]
                        comps_truth = day_composites_truth[1]
                        mat_result_combined = {
                            'cyclonic_monopole_composite': comps_pred[0, 0],
                            'cyclonic_dipole_composite': comps_pred[0, 1],
                            'anticyclonic_monopole_composite': comps_pred[1, 0],
                            'anticyclonic_dipole_composite': comps_pred[1, 1],
                            'truth_cyclonic_monopole_composite': comps_truth[0, 0],
                            'truth_cyclonic_dipole_composite': comps_truth[0, 1],
                            'truth_anticyclonic_monopole_composite': comps_truth[1, 0],
                            'truth_anticyclonic_dipole_composite': comps_truth[1, 1],
                            'data_type': 'ssta',
                            'lat_vec': lat_vec,
                            'lon_vec': lon_vec
                        }
                        combined_file = os.path.join(BASE_RESULTS_DIR, f'eddies_{target}', f'eddy_analysis_result_{target}_{i}.mat')
                        os.makedirs(os.path.dirname(combined_file), exist_ok=True)
                        scipy.io.savemat(combined_file, mat_result_combined)
                        print(f"分析结果(含truth)已保存至: {combined_file}")
                    except Exception as e:
                        print(f"合成结果保存失败: {e}")

                return eddy_mask, monopole_mask, dipole_mask, cyclonic_mask, anticyclonic_mask, cyclonic_monopole_mask, cyclonic_dipole_mask, anticyclonic_monopole_mask, anticyclonic_dipole_mask, rr_cyclonic_monopole, rr_cyclonic_dipole, rr_anticyclonic_monopole, rr_anticyclonic_dipole, truth_eddy_mask, truth_monopole_mask, truth_dipole_mask, truth_cyclonic_mask, truth_anticyclonic_mask, truth_cyclonic_monopole_mask, truth_cyclonic_dipole_mask, truth_anticyclonic_monopole_mask, truth_anticyclonic_dipole_mask, rr_truth_cyclonic_monopole, rr_truth_cyclonic_dipole, rr_truth_anticyclonic_monopole, rr_truth_anticyclonic_dipole, accuracy, np.array(class_accuracy, dtype=np.float32), confusion_mat, eddy_mask_ce, eddy_mask_ac
 

if __name__ == "__main__":
    model, target = eddy_process_train()

    # 使用最佳模型权重（若存在），以确保预测阶段最优
    best_path = os.path.join('checkpoints', f'best_model_{target}.pth')
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        print('已加载最佳模型用于预测')
    else:
        print('未找到最佳模型，使用当前训练权重')

     # 导入变量
    import glob
    region_files = glob.glob(os.path.join(BASE_RESULTS_DIR, 'region_lat*_lon*.mat'))
    
    region_files.sort(key=os.path.getmtime)
    mat_file_path = region_files[-1]
    print(f"使用最新的区域文件: {mat_file_path}")
    
 
    if os.path.exists(mat_file_path):
        mat_data = scipy.io.loadmat(mat_file_path)
        lat_range = mat_data['lat_range']
        lon_range = mat_data['lon_range']
        eddy_mesh_ce = mat_data.get('eddy_mesh_ce')
        eddy_mesh_ac = mat_data.get('eddy_mesh_ac')
      
        sla_obs = mat_data['sla_obs']
        sst_obs = mat_data['sst_obs']
        
    else:
        print(f"无法找到文件: {mat_file_path}")
    
 #   val_save_path = os.path.join(BASE_RESULTS_DIR, f'eddies_{target}', 'val.mat')
  #  os.makedirs(os.path.dirname(val_save_path), exist_ok=True)
  #  scipy.io.savemat(val_save_path, {'val': sla_obs})
 #   print(f"已保存val到: {val_save_path}")

    for i in range(sla_obs.shape[2]):
        print(i)
        eddy_mask, monopole_mask, dipole_mask, cyclonic_mask, anticyclonic_mask, cyclonic_monopole_mask, cyclonic_dipole_mask, anticyclonic_monopole_mask, anticyclonic_dipole_mask, rr_cyclonic_monopole, rr_cyclonic_dipole, rr_anticyclonic_monopole, rr_anticyclonic_dipole, truth_eddy_mask, truth_monopole_mask, truth_dipole_mask, truth_cyclonic_mask, truth_anticyclonic_mask, truth_cyclonic_monopole_mask, truth_cyclonic_dipole_mask, truth_anticyclonic_monopole_mask, truth_anticyclonic_dipole_mask, rr_truth_cyclonic_monopole, rr_truth_cyclonic_dipole, rr_truth_anticyclonic_monopole, rr_truth_anticyclonic_dipole, pixel_accuracy, class_accuracy_vec, confusion_mat, eddy_mask_ce, eddy_mask_ac = eddy_process_predict(model, sla_obs, sst_obs, i, lat_range=lat_range, lon_range=lon_range, eddy_mesh_ce=eddy_mesh_ce, eddy_mesh_ac=eddy_mesh_ac, target=target)

    # 保存掩码到文件
        masks_file = os.path.join(BASE_RESULTS_DIR, f'eddies_{target}', f'eddy_masks_{target}_{i}.mat')
    # 提取各类型涡旋数目（使用连通体计数得到实例个数）
        cyclonic_monopole_count = int(ndimage.label(cyclonic_monopole_mask.astype(np.int8))[1])
        cyclonic_dipole_count = int(ndimage.label(cyclonic_dipole_mask.astype(np.int8))[1])
        anticyclonic_monopole_count = int(ndimage.label(anticyclonic_monopole_mask.astype(np.int8))[1])
        anticyclonic_dipole_count = int(ndimage.label(anticyclonic_dipole_mask.astype(np.int8))[1])
        truth_cyclonic_monopole_count = int(ndimage.label((truth_cyclonic_monopole_mask.astype(np.int8)) if truth_cyclonic_monopole_mask is not None else np.zeros_like(cyclonic_monopole_mask, dtype=np.int8))[1])
        truth_cyclonic_dipole_count = int(ndimage.label((truth_cyclonic_dipole_mask.astype(np.int8)) if truth_cyclonic_dipole_mask is not None else np.zeros_like(cyclonic_dipole_mask, dtype=np.int8))[1])
        truth_anticyclonic_monopole_count = int(ndimage.label((truth_anticyclonic_monopole_mask.astype(np.int8)) if truth_anticyclonic_monopole_mask is not None else np.zeros_like(anticyclonic_monopole_mask, dtype=np.int8))[1])
        truth_anticyclonic_dipole_count = int(ndimage.label((truth_anticyclonic_dipole_mask.astype(np.int8)) if truth_anticyclonic_dipole_mask is not None else np.zeros_like(anticyclonic_dipole_mask, dtype=np.int8))[1])
    # 汇总数量
        total_cyclonic_count = cyclonic_monopole_count + cyclonic_dipole_count
        total_anticyclonic_count = anticyclonic_monopole_count + anticyclonic_dipole_count
        total_eddy_count = total_cyclonic_count + total_anticyclonic_count
        
        Wm, Hm = sla_obs[:, :, i].shape
        lat_arr = np.array(lat_range).flatten()
        lon_arr = np.array(lon_range).flatten()
        min_lat, max_lat = float(lat_arr[0]), float(lat_arr[1])
        min_lon, max_lon = float(lon_arr[0]), float(lon_arr[1])
        lat_step = (max_lat - min_lat) / Hm if Hm > 0 else 1.0
        lon_step = (max_lon - min_lon) / Wm if Wm > 0 else 1.0
        lat_vec_day = np.linspace(min_lat + lat_step/2, max_lat - lat_step/2, Hm)
        lon_vec_day = np.linspace(min_lon + lon_step/2, max_lon - lon_step/2, Wm)



        print(Hm)
        print(Wm)
        print(lat_vec_day.shape)
        


        scipy.io.savemat(masks_file, {
                    'eddy_mask': eddy_mask.astype(np.int8),
                    'eddy_mask_ce': eddy_mask_ce.astype(np.int8),
                    'eddy_mask_ac': eddy_mask_ac.astype(np.int8),
                    'cyclonic_mask': cyclonic_mask.astype(np.int8),
                    'anticyclonic_mask': anticyclonic_mask.astype(np.int8),
                    'cyclonic_monopole_mask': cyclonic_monopole_mask.astype(np.int8),
                    'anticyclonic_monopole_mask': anticyclonic_monopole_mask.astype(np.int8),
                    'cyclonic_dipole_mask': cyclonic_dipole_mask.astype(np.int8),
                    'anticyclonic_dipole_mask': anticyclonic_dipole_mask.astype(np.int8),
                    'monopole_mask': monopole_mask.astype(np.int8),
                    'dipole_mask': dipole_mask.astype(np.int8),
                    'lat_vec': lat_vec_day,
                    'lon_vec': lon_vec_day,
                    # 计数信息（实例个数）
                    'cyclonic_monopole_count': np.int32(cyclonic_monopole_count),
                    'cyclonic_dipole_count': np.int32(cyclonic_dipole_count),
                    'anticyclonic_monopole_count': np.int32(anticyclonic_monopole_count),
                    'anticyclonic_dipole_count': np.int32(anticyclonic_dipole_count),
                    'total_cyclonic_count': np.int32(total_cyclonic_count),
                    'total_anticyclonic_count': np.int32(total_anticyclonic_count),
                    'total_eddy_count': np.int32(total_eddy_count),
                    # 结构指数 r（每个类别的列表）
                    'rr_cyclonic_monopole': rr_cyclonic_monopole.astype(np.float32),
                    'rr_cyclonic_dipole': rr_cyclonic_dipole.astype(np.float32),
                    'rr_anticyclonic_monopole': rr_anticyclonic_monopole.astype(np.float32),
                    'rr_anticyclonic_dipole': rr_anticyclonic_dipole.astype(np.float32),
                    'truth_eddy_mask': (truth_eddy_mask.astype(np.int8)) if truth_eddy_mask is not None else np.zeros_like(eddy_mask, dtype=np.int8),
                    'truth_cyclonic_mask': (truth_cyclonic_mask.astype(np.int8)) if truth_cyclonic_mask is not None else np.zeros_like(cyclonic_mask, dtype=np.int8),
                    'truth_anticyclonic_mask': (truth_anticyclonic_mask.astype(np.int8)) if truth_anticyclonic_mask is not None else np.zeros_like(anticyclonic_mask, dtype=np.int8),
                    'truth_cyclonic_monopole_mask': (truth_cyclonic_monopole_mask.astype(np.int8)) if truth_cyclonic_monopole_mask is not None else np.zeros_like(cyclonic_monopole_mask, dtype=np.int8),
                    'truth_cyclonic_dipole_mask': (truth_cyclonic_dipole_mask.astype(np.int8)) if truth_cyclonic_dipole_mask is not None else np.zeros_like(cyclonic_dipole_mask, dtype=np.int8),
                    'truth_anticyclonic_monopole_mask': (truth_anticyclonic_monopole_mask.astype(np.int8)) if truth_anticyclonic_monopole_mask is not None else np.zeros_like(anticyclonic_monopole_mask, dtype=np.int8),
                    'truth_anticyclonic_dipole_mask': (truth_anticyclonic_dipole_mask.astype(np.int8)) if truth_anticyclonic_dipole_mask is not None else np.zeros_like(anticyclonic_dipole_mask, dtype=np.int8),
                    'truth_cyclonic_monopole_count': np.int32(truth_cyclonic_monopole_count),
                    'truth_cyclonic_dipole_count': np.int32(truth_cyclonic_dipole_count),
                    'truth_anticyclonic_monopole_count': np.int32(truth_anticyclonic_monopole_count),
                    'truth_anticyclonic_dipole_count': np.int32(truth_anticyclonic_dipole_count),
                    'rr_truth_cyclonic_monopole': rr_truth_cyclonic_monopole.astype(np.float32),
                    'rr_truth_cyclonic_dipole': rr_truth_cyclonic_dipole.astype(np.float32),
                    'rr_truth_anticyclonic_monopole': rr_truth_anticyclonic_monopole.astype(np.float32),
                    'rr_truth_anticyclonic_dipole': rr_truth_anticyclonic_dipole.astype(np.float32),
                    # 准确率指标
                    'pixel_accuracy': np.float32(pixel_accuracy if pixel_accuracy is not None else np.nan),
                    'class_accuracy': class_accuracy_vec.astype(np.float32) if class_accuracy_vec is not None else np.full((2,), np.nan, dtype=np.float32),
                    'confusion_mat': confusion_mat.astype(np.int32) if confusion_mat is not None else np.zeros((2,2), dtype=np.int32)
                })

            
                
        print(f"已保存涡旋掩码到: {masks_file}")
        print(f"  涡旋总数: {np.sum(eddy_mask)}")
        print(f"  气旋数量: {np.sum(cyclonic_mask)}, 反气旋数量: {np.sum(anticyclonic_mask)}")
        print(f"  气旋单极子: {np.sum(cyclonic_monopole_mask)}, 气旋偶极子: {np.sum(cyclonic_dipole_mask)}")
        print(f"  反气旋单极子: {np.sum(anticyclonic_monopole_mask)}, 反气旋偶极子: {np.sum(anticyclonic_dipole_mask)}")
        if 'pixel_accuracy' in locals() and pixel_accuracy is not None:
            print(f"  像素准确率: {pixel_accuracy:.2f}%  类别准确率: {class_accuracy_vec if class_accuracy_vec is not None else 'N/A'}")

        
