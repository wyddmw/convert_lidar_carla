import numpy as np
import imageio
import os
import glob
import json
from pathlib import Path
import sys
sys.path.append(Path(__file__).resolve().parent.parent)
from time import sleep

BOUNDARY = {
    "minX": -32,
    "maxX": 32,
    "minY": -32,
    "maxY": 32,
    "minZ": -2.73,
    "maxZ": 1.27,
    # "center_boundary_x": 0,
    # "center_boundary_y": 0,
}

def removePoints(PointCloud, BoundaryCond):
    # Boundary condition
    minX = BoundaryCond['minX']
    maxX = BoundaryCond['maxX']
    minY = BoundaryCond['minY']
    maxY = BoundaryCond['maxY']
    minZ = BoundaryCond['minZ']
    maxZ = BoundaryCond['maxZ']
    # center_boundary_x = BoundaryCond['center_boundary_x']
    # center_boundary_y = BoundaryCond['center_boundary_y']
    # Remove the point out of range x,y,z
    valid_mask = (PointCloud[:, 0] >= minX) & \
                (PointCloud[:, 0] <= maxX) & \
                (PointCloud[:, 1] >= minY) & \
                (PointCloud[:, 1] <= maxY) & \
                (PointCloud[:, 2] >= minZ) & \
                (PointCloud[:, 2] <= maxZ)

    # center_mask = (np.abs(PointCloud[:, 0]) < center_boundary_x) & (np.abs(PointCloud[:, 1]) < center_boundary_y)
    # PointCloud = PointCloud[valid_mask & (~center_mask)]
    PointCloud = PointCloud[valid_mask]

    PointCloud[:, 2] = PointCloud[:, 2] - minZ
    return PointCloud

def makeBVFeature(PointCloud_, BoundaryCond, img_height, img_width, Discretization):
    Height = img_height + 1
    Width = img_width + 1

    # Discretize Feature Map
    PointCloud = np.copy(PointCloud_)
    PointCloud[:, 0] = np.int_(np.floor(PointCloud[:, 0] / Discretization))
    PointCloud[:, 1] = np.int_(np.floor(PointCloud[:, 1] / Discretization))

    # sort-3times
    indices = np.lexsort((-PointCloud[:, 2], PointCloud[:, 1], PointCloud[:, 0]))
    PointCloud = PointCloud[indices]

    # Height Map
    heightMap = np.zeros((Height, Width))

    # because of the rounding of points, there are many identical points
    _, indices = np.unique(PointCloud[:, 0:2], axis=0, return_index=True)
    PointCloud_frac = PointCloud[indices]

    # Some important problem is image coordinate is (y,x), not (x,y)
    max_height = float(np.abs(BoundaryCond['maxZ'] - BoundaryCond['minZ']))
    heightMap[np.int_(PointCloud_frac[:, 0]), np.int_(PointCloud_frac[:, 1])] = PointCloud_frac[:, 2] / max_height

    # Intensity Map & DensityMap
    intensityMap = np.zeros((Height, Width))
    densityMap = np.zeros((Height, Width))

    # 'counts': The number of times each of the unique values comes up in the original array
    _, indices, counts = np.unique(PointCloud[:, 0:2], axis=0, return_index=True, return_counts=True)
    PointCloud_top = PointCloud[indices]
    normalizedCounts = np.minimum(1.0, np.log(counts + 1) / np.log(64))
    intensityMap[np.int_(PointCloud_top[:, 0]), np.int_(PointCloud_top[:, 1])] = PointCloud_top[:, 3]
    densityMap[np.int_(PointCloud_top[:, 0]), np.int_(PointCloud_top[:, 1])] = normalizedCounts

    RGB_Map = np.zeros((Height-1, Width-1, 3))
    RGB_Map[:, :, 0] = densityMap[0:img_height, 0:img_width]  # r_map
    RGB_Map[:, :, 1] = heightMap[0:img_height, 0:img_width]  # g_map
    RGB_Map[:, :, 2] = intensityMap[0:img_height, 0:img_width]  # / 255  # b_map

    # normalize RGB_Map from [0, 1] to [0, 255]
    RGB_Map = (255 * RGB_Map).astype(np.uint8)

    return RGB_Map

def draw_centerpoint_bev(bev_image, centerpoints):
    # centerpoints[:, 0] = centerpoints[:, 1]
    # centerpoints[:, 1] = centerpoints[:, 0]
    centerpoints[:, [0, 1]] = centerpoints[:, [1, 0]]
    centerpoints[:, 1] = centerpoints[:, 1] * -1
    centerpoints[:, 0] = centerpoints[:, 0] + BOUNDARY["maxX"]
    centerpoints[:, 1] = centerpoints[:, 1] + BOUNDARY["maxY"]
    discretization = (BOUNDARY["maxX"] - BOUNDARY["minX"]) / 336
    
    # centerpoints_int = np.int_(centerpoints)
    centerpoints[:, 0] = centerpoints[:, 0] / discretization
    centerpoints[:, 1] = centerpoints[:, 1] / discretization
    
    bev_image[np.int_(centerpoints[:, 1]), np.int_(centerpoints[:, 0])] = 255
    imageio.imwrite('bev_centerpoints.png', bev_image)
    # sleep(0.3)

def generate_lidar_bev_images(lidar_pc, saving_name=None, img_height=336, img_width=336):
    # Coordinate transform
    # x = -lidar_data[:, 0]
    # lidar_pc[:, :2] = lidar_pc[:, :2] * -1
    if lidar_pc.shape[-1] == 3:
        lidar_pc = np.concatenate([lidar_pc, np.ones((*lidar_pc.shape[:-1], 1))], axis=-1)
    lidar_pc = removePoints(lidar_pc, BOUNDARY)

    # convert to left-handed coordinate system
    # forward is x, left is y, up is z
    lidar_pc_filtered = np.copy(lidar_pc)
    lidar_pc_filtered[:, 0] = lidar_pc[:, 1]
    lidar_pc_filtered[:, 1] = lidar_pc[:, 0]

    lidar_pc_filtered[:, 0] = lidar_pc_filtered[:, 0] + BOUNDARY["maxX"]
    lidar_pc_filtered[:, 1] = lidar_pc_filtered[:, 1] + BOUNDARY["maxY"]

    # create Bird's Eye View
    discretization = (BOUNDARY["maxX"] - BOUNDARY["minX"]) / img_height
    lidar_bev = makeBVFeature(lidar_pc_filtered, BOUNDARY, img_height, img_width, discretization)

    lidar_bev[:, :, 2] = 0.0
    if saving_name is not None:
        imageio.imwrite(saving_name, lidar_bev)
    return lidar_bev

def get_combined_lidar(lidar_path_front, lidar_path_back):
    lidar_front = np.load(lidar_path_front, allow_pickle=True)
    lidar_back = np.load(lidar_path_back, allow_pickle=True)
    lidar_full = np.concatenate([lidar_front, lidar_back], axis=0)
    return lidar_full

def get_bev_bboxs(obj_data, meta_data, distance_threshold=40):
    '''
    x: right direction
    y: forward direction
    should be transformed to the ego coordinate system aligned with the lidar coordinate system
    '''
    x = meta_data['x']
    y = meta_data['y']
    
    # add a bias mannually
    x += 1
    # y += 0.5
    theta = -meta_data['theta']
    # theta = 0
    R = np.array(
                [[np.cos(np.pi / 2 + theta), -np.sin(np.pi / 2 + theta)],
                [np.sin(np.pi / 2 + theta), np.cos(np.pi / 2 + theta)]])
    
    obj_dict = {}
    if obj_data.endswith('npy'):
        obj_data = np.load(obj_data, allow_pickle=True).tolist()

    assert isinstance(obj_data, dict)
    vehicle_bboxs = np.array(obj_data['vehicles'])
    if vehicle_bboxs.shape[0] > 0:
        vehicle_bboxs = vehicle_bboxs[:, 0, :2]
        vehicle_bboxs[:, 0] -= x
        vehicle_bboxs[:, 1] -= y
        vehicle_bboxs = vehicle_bboxs.dot(R.T)
        # vehicle_bboxs[:, 1] = -vehicle_bboxs[:, 1]
        valid_mask = (np.abs(vehicle_bboxs[:, 0]) < distance_threshold) & \
                     (np.abs(vehicle_bboxs[:, 1]) < distance_threshold)
        if valid_mask.shape[0] > 0:
            obj_dict['vehicle'] = vehicle_bboxs[valid_mask]

        # vehicle_bboxs[:, [0, 1]] = vehicle_bboxs[:, [1, 0]] * -1
        # obj_dict['vehicle'] = vehicle_bboxs
    ped_bboxs = np.array(obj_data['pedestrians'])
    if ped_bboxs.shape[0] > 0:
        ped_bboxs = ped_bboxs[:, 0, :2] 
        ped_bboxs[:, 0] -= x
        ped_bboxs[:, 1] -= y
        ped_bboxs = ped_bboxs.dot(R.T)
        valid_mask = (ped_bboxs[:, 0] > 0) & \
                     (ped_bboxs[:, 0] < distance_threshold) & \
                     (np.abs(ped_bboxs[:, 1]) < distance_threshold)
        if valid_mask.shape[0] > 0:
            obj_dict['pedestrian'] = ped_bboxs[valid_mask]
        
    stop_bboxs = np.array(obj_data['stop_signs'])
    if stop_bboxs.shape[0] > 0:
        stop_bboxs = stop_bboxs[:, 0, :2]
        stop_bboxs[:, 0] -= x
        stop_bboxs[:, 1] -= y
        stop_bboxs = stop_bboxs.dot(R.T)
        valid_mask = (stop_bboxs[:, 0] > 0) & \
                     (stop_bboxs[:, 0] < distance_threshold) & \
                     (np.abs(stop_bboxs[:, 1]) < distance_threshold)
        if valid_mask.shape[0] > 0:
            obj_dict['stop_sign'] = stop_bboxs[valid_mask]
        
    traffic_bboxs = np.array(obj_data['traffic_lights'])
    if traffic_bboxs.shape[0] > 0:
        traffic_bboxs = traffic_bboxs[:, 0, :2]
        traffic_bboxs[:, 0] -= x
        traffic_bboxs[:, 1] -= y
        traffic_bboxs = traffic_bboxs.dot(R.T)
        valid_mask = (traffic_bboxs[:, 0] > 0) & \
                     (traffic_bboxs[:, 0] < distance_threshold) & \
                     (np.abs(traffic_bboxs[:, 1]) < distance_threshold)

        if valid_mask.shape[0] > 0:
            obj_dict['traffic light'] = traffic_bboxs[valid_mask]

    return obj_dict

def generate_3d_data(bbox_dict, scene_name, bev_dir, data_index):
    bev_image = imageio.imread(bev_dir)
    bev_points = []
    for key, value in bbox_dict.items():
        if value.shape[0] > 0:
            bev_points.append(value)
    bev_points = np.concatenate(bev_points, axis=0)
    draw_centerpoint_bev(bev_image, bev_points)
    data_list = []
    data_index = int(data_index)
    image_list = [os.path.join('data/carla/DATASET', scene_name, 'rgb_full', '%04d.jpg' % (id)) \
                for id in range(data_index-3, data_index+1)]
    image_list.append(bev_dir)
    # measurement_path = os.path.join(root_path, route_path, 'measurements_all.json')
    question = ("<image>\nHere are four images of the first view and a lidar bird-eye view image. "
                "The first three images are history images. "
                "Cars and cyclists are equally regarded as vehicles. "
                "Please give the bird-eye view coordinate of a vehicle or traffic sign you see.")

    for key, value in bbox_dict.items():
        index = np.random.choice(value.shape[0], size=1, replace=False)
        coords = value[index].round(2)
        answer = f"There is a {key} at [{coords[0, 0]}, {coords[0, 1]}]."
        data_dict = {
                    "image_id": scene_name,
                    'question_id': 0,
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
        
        
        data_list.append(data_dict)

    return data_list

def attach_debugger():
    import debugpy
    debugpy.listen(5678)
    print("Waiting for debugger!")
    debugpy.wait_for_client()
    print("Attached!")

if __name__ == "__main__":
    # attach_debugger()
    carla_data = 'data/carla/DATASETS'
    bbox3d_json = open('/data2/WiseAD/spatial_aware.json', 'a', encoding='utf-8')
    bbox3d_data = []
    
    subdirs = [d for d in glob.glob(os.path.join(carla_data, '*')) if os.path.isdir(d)]
    
    for scene_data in subdirs:
        
        bbox_dir = os.path.join(scene_data, '3d_bbs')
        bbox_lists = sorted(glob.glob(os.path.join(bbox_dir, '*.npy')))[4:]
        lidar_dir_front = os.path.join(scene_data, 'lidar')
        lidar_front_lists = sorted(glob.glob(os.path.join(lidar_dir_front, '*.npy')))[4:]
        lidar_dir_back = os.path.join(scene_data, 'lidar_odd')
        lidar_back_lists = sorted(glob.glob(os.path.join(lidar_dir_back, '*.npy')))[4:]
        measurement_dir = os.path.join(scene_data, 'measurements')
        measurement_lists = sorted(glob.glob(os.path.join(measurement_dir, '*.json')))[4:]
        
        # generate bev folders
        bev_image_dir = bbox_dir.replace('3d_bbs', 'bev_images')
        os.makedirs(bev_image_dir, exist_ok=True)
        scene_name = bev_image_dir.split('/')[-2]
        for bbox, lidar_front, lidar_back, measurement in zip(bbox_lists, lidar_front_lists, lidar_back_lists, measurement_lists):
            saving_bev_image = bbox.replace('3d_bbs', 'bev_images').replace('.npy', '.png')
            # generate combined lidar data
            lidar_bev_full = get_combined_lidar(lidar_front, lidar_back)
            generate_lidar_bev_images(lidar_bev_full, saving_bev_image)
            
            # obtain the json data
            data_dict = json.load(open(measurement, 'r'))
            bbox_dict = get_bev_bboxs(bbox, data_dict)
            data_index = saving_bev_image.split('/')[-1].split('.')[0]
            
            bbox_data = generate_3d_data(bbox_dict, scene_name, saving_bev_image, data_index)
            bbox3d_data.extend(bbox_data)
        break
    bbox3d_json.write(json.dumps(bbox3d_data, indent=4))
    bbox3d_json.close()