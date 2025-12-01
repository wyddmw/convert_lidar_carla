"""
This script is used to visualize the dataset and merge RGB, LiDAR and BEV views as a sanity check.
"""
import random
from copy import deepcopy
import os
import numpy as np
from pathlib import Path
import cv2
from PIL import Image
from data import CARLA_Data
import torch
from config import GlobalConfig
import transfuser_utils as t_u
from torch.utils.data import DataLoader
from generate_lidar_bev import generate_lidar_bev_images
import json
from tqdm import tqdm
category_list = ['car', 'pedestrian', 'traffic_light', 'stop_sign', 'emergency_vehicle']

# this function is copied from model.py
def visualize_model(
    config,
    step,
    save_path,
    rgb,
    lidar_bev,
    target_point,
    target_point_next,
    pred_checkpoint=None,
    gt_wp=None,
    gt_bbs=None,
    gt_speed=None,
    gt_bev_semantic=None,
    rgb_dir=None,
    bboxes_lidar=None
):
  # 0 Car, 1 Pedestrian, 2 Red light, 3 Stop sign, 4 emergency vehicle
  color_classes = [
      np.array([255, 165, 0]),
      np.array([0, 255, 0]),
      np.array([255, 0, 0]),
      np.array([250, 160, 160]),
      np.array([16, 133, 133])
  ]

  size_width = int((config.max_y - config.min_y) * config.pixels_per_meter)
  size_height = int((config.max_x - config.min_x) * config.pixels_per_meter)

  # NOTE: this is a hard code here
  scale_factor = 4
  origin_x_ratio = config.max_x / (config.max_x -
                                   config.min_x) if config.crop_bev and config.crop_bev_height_only_from_behind else 1
  origin = ((size_width * scale_factor) // 2, (origin_x_ratio * size_height * scale_factor) // 2)
  loc_pixels_per_meter = config.pixels_per_meter * scale_factor
  images_lidar = lidar_bev

  if gt_bev_semantic is not None:
    bev_semantic_indices = gt_bev_semantic[0].detach().cpu().numpy()
    converter = np.array(config.bev_classes_list)
    converter[1][0:3] = 40
    bev_semantic_image = converter[bev_semantic_indices, ...].astype('uint8')
    alpha = np.ones_like(bev_semantic_indices) * 0.33
    alpha = alpha.astype(float)
    alpha[bev_semantic_indices == 0] = 0.0
    alpha[bev_semantic_indices == 1] = 0.1

    alpha = cv2.resize(alpha, dsize=(alpha.shape[1] * 4, alpha.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
    alpha = np.expand_dims(alpha, 2)
    bev_semantic_image = cv2.resize(bev_semantic_image,
                                    dsize=(bev_semantic_image.shape[1] * 4, bev_semantic_image.shape[0] * 4),
                                    interpolation=cv2.INTER_NEAREST)
    images_lidar = bev_semantic_image * alpha + (1 - alpha) * images_lidar

    images_lidar = np.ascontiguousarray(images_lidar, dtype=np.uint8)

  # # Draw wps
  # # Red ground truth
  # if gt_wp is not None:
  #   gt_wp_color = (255, 255, 0)
  #   for wp in gt_wp.detach().cpu().numpy()[0]:
  #     wp_x = wp[0] * loc_pixels_per_meter + origin[0]
  #     wp_y = wp[1] * loc_pixels_per_meter + origin[1]
  #     cv2.circle(images_lidar, (int(wp_x), int(wp_y)), radius=10, color=gt_wp_color, thickness=-1)

  # Green predicted checkpoint
  if pred_checkpoint is not None:
    for wp in pred_checkpoint.detach().cpu().numpy()[0]:
      wp_x = wp[0] * loc_pixels_per_meter + origin[0]
      wp_y = wp[1] * loc_pixels_per_meter + origin[1]
      cv2.circle(images_lidar, (int(wp_x), int(wp_y)),
                 radius=8,
                 lineType=cv2.LINE_AA,
                 color=(0, 128, 255),
                 thickness=-1)

  # project the planning trajectory to the front view image
  if gt_wp is not None:
    traj_camera = t_u.proj_traj_to_image(config, gt_wp)
    first_view_camera = rgb[0].permute(1, 2, 0).cpu().numpy() # [H, W, 3]
    first_view_camera = np.ascontiguousarray(first_view_camera, dtype=np.uint8)
    for i in range(traj_camera.shape[1]):
      cv2.circle(first_view_camera, (int(traj_camera[0, i, 0]), int(traj_camera[0, i, 1])),
                radius=3,
                lineType=cv2.LINE_AA,
                color=(0, 128, 255),
                thickness=-1)
    first_view_camera = cv2.cvtColor(first_view_camera, cv2.COLOR_BGR2RGB)
    cv2.imwrite(f'traj_vis/{step:04d}.png', first_view_camera)

  # Draw target points
  if config.use_tp:
    x_tp = target_point[0][0] * loc_pixels_per_meter + origin[0]
    y_tp = target_point[0][1] * loc_pixels_per_meter + origin[1]
    cv2.circle(images_lidar, (int(x_tp), int(y_tp)), radius=12, lineType=cv2.LINE_AA, color=(255, 0, 0), thickness=-1)

    # draw next tp too
    x_tpn = target_point_next[0][0] * loc_pixels_per_meter + origin[0]
    y_tpn = target_point_next[0][1] * loc_pixels_per_meter + origin[1]
    cv2.circle(images_lidar, (int(x_tpn), int(y_tpn)), radius=12, lineType=cv2.LINE_AA, color=(255, 0, 0), thickness=-1)

  # Visualize Ego vehicle
  # sample_box = np.array([
  #     int(images_lidar.shape[0] / 2),
  #     int(origin_x_ratio * images_lidar.shape[1] / 2), config.ego_extent_x * loc_pixels_per_meter,
  #     config.ego_extent_y * loc_pixels_per_meter,
  #     np.deg2rad(90.0), 0.0
  # ])
  # images_lidar = t_u.draw_box(images_lidar, sample_box, color=(0, 200, 0), pixel_per_meter=16, thickness=4)

  # visualize the bounding box
  if isinstance(rgb_dir, list):
    if len(rgb_dir) == 1:
      rgb_dir = rgb_dir[0]
    else:
      raise NotImplementedError(f"rgb_dir is a list of length {len(rgb_dir)}, not implemented")
  
  detection_data = None
  planning_data = None
  # visualize the bounding box and generate the bev bounding box json
  if gt_bbs is not None:
    gt_bbs = gt_bbs.detach().cpu().numpy()[0]
    real_boxes = gt_bbs.sum(axis=-1) != 0.
    gt_bbs = gt_bbs[real_boxes]
    bboxes_lidar = bboxes_lidar.detach().cpu().numpy()[0]
    bboxes_lidar = bboxes_lidar[real_boxes]
    # random select car or pedestrains for detection
    car_ped_ids = np.where(((gt_bbs[..., -1]==0) | (gt_bbs[..., -1]==1)) == True)[0]
    if car_ped_ids.shape[0] > 0:
      target_index = random.choice(car_ped_ids)
      category = category_list[int(gt_bbs[target_index, -1])]
      box = gt_bbs[target_index]
      box_lidar = bboxes_lidar[target_index]
      box[:4] = box[:4] * scale_factor
      color_box = deepcopy(color_classes[int(box[7])])
      images_lidar_bbs = deepcopy(images_lidar)
      images_lidar_bbs = t_u.draw_box(images_lidar_bbs, box, color=color_box, pixel_per_meter=loc_pixels_per_meter, thickness=2, vis_speed=False)
      images_lidar_bbs = np.rot90(images_lidar_bbs, k=1)
      images_lidar_bbs = np.ascontiguousarray(images_lidar_bbs, dtype=np.uint8)
      images_lidar_bbs = Image.fromarray(images_lidar_bbs)
      raw_lidar_bev_path_bbs = rgb_dir.replace('rgb', 'lidar_bev_bbs')
      raw_lidar_bev_path_bbs = raw_lidar_bev_path_bbs.replace('PDM_Lite', 'PDM_Lite_supp')
      Path(raw_lidar_bev_path_bbs).parent.mkdir(parents=True, exist_ok=True)
      bbs_info ={
        'object_type': category,
        'offset': box_lidar[:2],
        # 'future_trajectory': box_lidar[2:],
      }
      images_lidar_bbs.save(raw_lidar_bev_path_bbs)
      # generate bev bounding box json
      detection_data = generate_llava_bev('detection', rgb_dir, raw_lidar_bev_path_bbs, bbs_info)

  images_lidar = np.rot90(images_lidar, k=1)
  images_lidar = np.ascontiguousarray(images_lidar, dtype=np.uint8)
  images_lidar = Image.fromarray(images_lidar)
  raw_lidar_bev_path = rgb_dir.replace('rgb', 'lidar_bev')
  raw_lidar_bev_path = raw_lidar_bev_path.replace('PDM_Lite', 'PDM_Lite_supp')
  Path(raw_lidar_bev_path).parent.mkdir(parents=True, exist_ok=True)
  images_lidar.save(raw_lidar_bev_path)
  return 
  traj_info = {
      'target_waypoint': target_point[0].data.numpy(),
      'future_trajectory': gt_wp[0].data.numpy(),
  }
  planning_data = generate_llava_bev('planning', rgb_dir, raw_lidar_bev_path, traj_info)

  return detection_data, planning_data


def generate_llava_bev(task, front_view_dir, bev_dir, info):
  '''
  This is only for two images case: first view and BEV view.
  '''
  data_list = []
  image_list = [front_view_dir, bev_dir]
  if task == 'detection':
    question = f"""Here is a lidar bird-eye view image and a front-view image from a driving scenario. How far is the {info['object_type']} in bounding box? Please provide me the offset to the ego vehicle in coordinate format, where the first value indicates the horizontal distance and the second value indicates the vertical distance."""
    answer = f"({info['offset'][0]:.1f}, {info['offset'][1]:.1f})"
  if task == 'planning':
    assert 'target_waypoint' in info, f"target_waypoint is not in info: {info}"
    assert 'future_trajectory' in info, f"future_trajectory is not in info: {info}"
    question = f"Your target waypoint is ({info['target_waypoint'][0]:.1f}, {info['target_waypoint'][1]:.1f}). Please help plan a future trajectory with five points."
    # answer = f"""({info['future_trajectory'][0, 0]:.1f}, {info['future_trajectory'][0, 1]:.1f}),
    #               ({info['future_trajectory'][1, 0]:.1f}, {info['future_trajectory'][1, 1]:.1f}), 
    #               ({info['future_trajectory'][2, 0]:.1f}, {info['future_trajectory'][2, 1]:.1f}), 
    #               ({info['future_trajectory'][3, 0]:.1f}, {info['future_trajectory'][3, 1]:.1f}), 
    #               ({info['future_trajectory'][4, 0]:.1f}, {info['future_trajectory'][4, 1]:.1f})"""
    answer = '({x1:.1f},{y1:.1f}),({x2:.1f},{y2:.1f}),({x3:.1f},{y3:.1f}),({x4:.1f},{y4:.1f}),({x5:.1f},{y5:.1f})'.format(
      x1=info['future_trajectory'][0, 0], y1=info['future_trajectory'][0, 1],
      x2=info['future_trajectory'][1, 0], y2=info['future_trajectory'][1, 1],
      x3=info['future_trajectory'][2, 0], y3=info['future_trajectory'][2, 1],
      x4=info['future_trajectory'][3, 0], y4=info['future_trajectory'][3, 1],
      x5=info['future_trajectory'][4, 0], y5=info['future_trajectory'][4, 1]
    )
    
    # ({info['future_trajectory'][0, 0]:.1f}, {info['future_trajectory'][0, 1]:.1f}),
    #               ({info['future_trajectory'][1, 0]:.1f}, {info['future_trajectory'][1, 1]:.1f}), 
    #               ({info['future_trajectory'][2, 0]:.1f}, {info['future_trajectory'][2, 1]:.1f}), 
    #               ({info['future_trajectory'][3, 0]:.1f}, {info['future_trajectory'][3, 1]:.1f}), 
    #               ({info['fut ure_trajectory'][4, 0]:.1f}, {info['future_trajectory'][4, 1]:.1f})"""
    
  data_dict = {
                "image": image_list,
                "conversations": [
                    {
                        "from": "human",
                        "value": question
                    },
                    {
                        "from": "gpt",
                        "value": answer
                    }
                ]
              }
  return data_dict


if __name__ == '__main__':
  device = 'cpu'
  # the source path should be one level in the directory hierarchy above the folder(s) that contain the actual rgb, lidar, ... folders
  # aka the SAVE_PATH from start_autopilot.sh
  # source_path = ['data/PDM_Lite/HazardAtSideLaneTwoWays']
  source_path = [os.path.join('/data/datasets/PDM_Lite', p) for p in os.listdir('/data/datasets/PDM_Lite')]

  config = GlobalConfig()
  print('Loading data')
  train_set = CARLA_Data(root=source_path, config=config)
  dataloader_train = DataLoader(train_set)

  planning_data_list = []
  detection_data_list = []
  planning_data_file = open('planning_data_all.json', 'a', encoding='utf-8')
  detection_data_file = open('detection_data_all.json', 'a', encoding='utf-8')

  for i, data in enumerate(dataloader_train, start=104600):  #enumerate(tqdm(dataloader_train, disable=rank != 0)):
    print(f'Processing sample {i}')
    rgb = data['rgb'].to(device, dtype=torch.float32)
    # bev_semantic_label = data['bev_semantic'].to(device, dtype=torch.long)
    depth_label = data['depth'].to(device, dtype=torch.float32)
    lidar = data['lidar'].to(device, dtype=torch.float32)
    target_point = data['target_point'].to(device, dtype=torch.float32)
    target_point_next = data['target_point_next'].to(device, dtype=torch.float32)
    bbs = data['bounding_boxes'].to(device, dtype=torch.float32)
    gt_speed = data['speed'].to(device, dtype=torch.float32)
    target_speed_twohot = data['target_speed_twohot'].to(device, dtype=torch.float32)
    checkpoint = data['route'][:, :20].to(device, dtype=torch.float32)
    lidar_raw = data['lidar_raw'].to(device, dtype=torch.float32)
    bboxes_lidar = data['bounding_boxes_lidar'].to(device, dtype=torch.float32)
    gt_wp = data['ego_waypoints'].to(device, dtype=torch.float32)
    # save lidar bev
    lidar_bev = generate_lidar_bev_images(lidar_raw[0].data.numpy(), None, 448, 448)
    
    # detection_data, planning_data = visualize_model(config=config,
    visualize_model(config=config,
                    step=i,
                    save_path=None,
                    rgb=rgb,
                    lidar_bev=lidar_bev,
                    target_point=target_point,
                    target_point_next=None,
                    gt_wp=None, # gt_wp,
                    gt_bbs=None,     # bbs is the default value, comment it if no obstacle bounding box is visualized
                    gt_speed=None,
                    pred_checkpoint=None,
                    gt_bev_semantic=None,
                    rgb_dir=data['rgb_route'],
                    bboxes_lidar=bboxes_lidar)
    # planning_data_list.append(planning_data)
    # if detection_data is not None:
    #   detection_data_list.append(detection_data)

  # for planning_data in planning_data_list:
  # planning_data_file.write(json.dumps(planning_data_list, indent=4))
  # detection_data_file.write(json.dumps(detection_data_list, indent=4))



      
