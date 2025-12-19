from controller import Robot, Keyboard, GPS, Camera, DistanceSensor, Supervisor
from task_manager import Task ,TaskScheduler, launch_gui
import threading
import numpy as np
import heapq
import math
import time
import cv2
# import sys
# print("Webots 使用的 Python 路徑：", sys.executable)

# Constants
TIME_STEP = 32
SPEED = 10.0
FAST_SPEED = 13.0
ARM_VELOCITY = 0.3
GRIPPER_VELOCITY = 0.03
ARM_STEP = 0.05  # 每次移動的步進值

# Avoid Launching GUI Again
gui_thread_started = False

# Robot and KUKA box initial positions and orientations
ROBOT_INITIAL_POSITION = [-0.1, 0.0, 0.102]  # [x, y, z]
# ROBOT_INITIAL_POSITION = [-3.79372, 2.89176, 0.102]
ROBOT_INITIAL_ROTATION = [0, 0, 1, 0]      # [x, y, z, angle]

KUKA_BOX_INITIAL_POSITION = { "front": [ 0.5, 0, 0.412],
                             "left": [0, 0.4, 0.412],
                            #  "right": [0, 0.4, 0.412],
                            "shelf_A": [-3.50000000000067, 2.4999999999967315, 0.3724917228125013]
                             }
KUKA_BOX_INITIAL_ROTATION = { "front": [0, 0, 1, 0],
                              "left": [0, 0, 1, 0],
                            #   "right": [0, 0, 1, 0],
                            "shelf_A": [0, 0, 1, 0]
                              }
WOODEN_BOX_INITIAL_POSITION = { "front": [ 0.7, 0, 0.2],
                             "left": [-0.015, 0.6, 0.2],
                            #  "right": [0, 0.4, 0.412]
                             }
WOODEN_BOX_INITIAL_ROTATION = { "front": [0, 0, 1, 0],
                              "left": [0, 0, 1, 0],
                            #   "right": [0, 0, 1, 0]
                              }

# 在文件開頭添加 KUKA box 的實際大小常數
KUKA_BOX_SIZE = {
    'width': 0.03,    # 寬度（米）
    'height': 0.03,   # 高度（米）
    'depth': 0.03     # 深度（米）
}

# 更新手臂參數定義
ANCHORS = {
    'arm1': np.array([0.0, 0.0, 0.077]),
    'arm2': np.array([0.033, 0.0, 0.07]),
    'arm3': np.array([0.0, 0.0, 0.155]),
    'arm4': np.array([0.0, 0.0, 0.135]),
    'arm5': np.array([0.0, 0.0, 0.081]),
    'gripper': np.array([0.0, 0.0, 0.122])
}

ROTATION_AXES = {
    'arm1': np.array([0, 0, 1]),
    'arm2': np.array([0, -1, 0]),
    'arm3': np.array([0, -1, 0]),
    'arm4': np.array([0, -1, 0]),
    'arm5': np.array([0, 0, 1]),
}

# 添加手臂關節的轉動極限（以弧度為單位）
ARM_JOINT_LIMITS = {
    'arm1': {'min': math.radians(-169), 'max': math.radians(169)},
    'arm2': {'min': math.radians(-65), 'max': math.radians(90)},
    'arm3': {'min': math.radians(-151), 'max': math.radians(146)},
    'arm4': {'min': math.radians(-102), 'max': math.radians(102)},
    'arm5': {'min': math.radians(-169), 'max': math.radians(169)}  # 假設 arm5 的極限與 arm1 相同
}

# 添加手臂預設角度和誤差常數
ARM_DEFAULT_ANGLES = {
    # 'arm1': math.radians(19.80),  # arm1 預設角度
    # 'arm2': math.radians(-0.5),   # arm2 預設角度
}

ARM_ANGLE_ERRORS = {
    # 'arm1': math.radians(19.80),  # arm1 誤差補償
    # 'arm2': math.radians(-0.5),   # arm2 誤差補償
}

# Grid Settings
GRID_RESOLUTION = 0.5  # Each grid cell is 0.5m
MAP_WIDTH = int(10.0 / GRID_RESOLUTION)  # From -5 to +5
MAP_HEIGHT = int(10.0 / GRID_RESOLUTION)

# Set Target point 
SHELF_A = [-3.5, 2.0]
SHELF_B = [-3.5, 0.5]
SHELF_C = [-3.5, -2.0]
ORIGIN = [0.0 ,0.0]
TARGET = SHELF_A  # Shelf_B

# Initialize robot and keyboard
robot = Supervisor()  # 使用 Supervisor 控制器
keyboard = Keyboard()
keyboard.enable(TIME_STEP)

# GPS Settings
gps = robot.getDevice('gps')
gps.enable(TIME_STEP)

# LiDAR Settings
lidarfront = robot.getDevice("lidarfront")
lidarfront.enable(TIME_STEP)
lidarfront.enablePointCloud()
lidarback = robot.getDevice("lidarback")
lidarback.enable(TIME_STEP)
lidarback.enablePointCloud()
lidarleft = robot.getDevice("lidarleft")
lidarleft.enable(TIME_STEP)
lidarleft.enablePointCloud()
lidarright = robot.getDevice("lidarright")
lidarright.enable(TIME_STEP)
lidarright.enablePointCloud()

# Compass Settings
compass = robot.getDevice("compass")
compass.enable(TIME_STEP)

# Display minimap Settings
display = robot.getDevice("minimap")
display_width = display.getWidth()
display_height = display.getHeight()
cell_size = min(display_width, display_height) // MAP_WIDTH

# Map Setting
warehouse_map = np.zeros((MAP_HEIGHT, MAP_WIDTH), dtype=int)
shelf_positions = [
    [-3.5, 2.5],
    [-3.5, 0.0],
    [-3.5, -2.5],
]
platform = [0.6, 0.0]

# Task Scheduler Settings
scheduler = TaskScheduler()

direction_table = [
    (11.25,  0.000, 1.000),
    (33.75,  0.383, 0.924),
    (56.25,  0.707, 0.707),
    (78.75,  0.924, 0.383),
    (101.25, 1.000, 0.000),
    (123.75, 0.924, -0.383),
    (146.25, 0.707, -0.707),
    (168.75, 0.383, -0.924),
    (180.00, 0.000, -1.000),
    (202.5, -0.383, -0.924),
    (236.25,-0.707, -0.707),
    (258.75,-0.924, -0.383),
    (281.25,-1.000, 0.000),
    (303.75,-0.924, 0.383),
    (326.25,-0.707, 0.707),
    (348.75,-0.383, 0.924),
]

def axis_angle_to_matrix(axis, angle):
    """將 axis-angle 轉換為 3x3 旋轉矩陣"""
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1 - c
    return np.array([
        [c + x*x*C,     x*y*C - z*s, x*z*C + y*s],
        [y*x*C + z*s,   c + y*y*C,   y*z*C - x*s],
        [z*x*C - y*s,   z*y*C + x*s, c + z*z*C  ]
    ])

def rotation_matrix(axis, theta):
    """從旋轉軸和角度生成旋轉矩陣"""
    axis = axis / np.linalg.norm(axis)
    a = math.cos(theta / 2.0)
    b, c, d = -axis * math.sin(theta / 2.0)
    aa, bb, cc, dd = a * a, b * b, c * c, d * d
    bc, ad, ac, ab, bd, cd = b * c, a * d, a * c, a * b, b * d, c * d
    return np.array([
        [aa + bb - cc - dd, 2 * (bc + ad), 2 * (bd - ac)],
        [2 * (bc - ad), aa + cc - bb - dd, 2 * (cd + ab)],
        [2 * (bd + ac), 2 * (cd - ab), aa + dd - bb - cc]
    ])

def matrix_to_axis_angle(matrix):
    """將 3x3 旋轉矩陣轉換為 axis-angle 表示法
    
    Args:
        matrix: 3x3 旋轉矩陣
        
    Returns:
        tuple: (axis, angle)
            axis: 旋轉軸向量 [x, y, z]
            angle: 旋轉角度（弧度）
    """
    # 確保輸入是 numpy 陣列
    matrix = np.array(matrix)
    
    # 計算旋轉角度
    trace = np.trace(matrix)
    cos_theta = (trace - 1) / 2
    cos_theta = np.clip(cos_theta, -1.0, 1.0)  # 確保在 [-1, 1] 範圍內
    theta = math.acos(cos_theta)
    
    # 如果角度接近 0 或 π，需要特殊處理
    if abs(theta) < 1e-6 or abs(theta - math.pi) < 1e-6:
        if abs(theta) < 1e-6:
            # 接近 0 度，返回任意軸和 0 度
            return np.array([1, 0, 0]), 0.0
        else:
            # 接近 180 度，需要特殊處理
            # 找出矩陣對角線上的最大元素
            diag = np.diag(matrix)
            max_idx = np.argmax(diag)
            axis = np.zeros(3)
            axis[max_idx] = 1.0
            return axis, theta
    
    # 計算旋轉軸
    axis = np.array([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1]
    ]) / (2 * math.sin(theta))
    
    # 標準化軸向量
    axis = axis / np.linalg.norm(axis)
    
    return axis, theta

def combine_axis_rotations(rot1, rot2):
    """將兩組 axis-angle rotation 相乘，返回合併後的 axis-angle。"""
    R1 = axis_angle_to_matrix(np.array(rot1[:3]), rot1[3])
    R2 = axis_angle_to_matrix(np.array(rot2[:3]), rot2[3])
    R_combined = R2 @ R1
    axis, angle = matrix_to_axis_angle(R_combined)
    return list(axis) + [angle]

def info(value):
    """處理並返回方向信息的格式化字串
    
    Args:
        value: 方向數據，可能是向量、四元數或矩陣
        
    Returns:
        str: 格式化後的信息字串
    """
    # 檢查是否為 numpy 陣列
    if isinstance(value, np.ndarray):
        # 如果是 3x3 矩陣
        if value.shape == (3, 3):
            result = "方向矩陣 (3x3):\n"
            for row in value:
                result += f"[{row[0]:.3f}, {row[1]:.3f}, {row[2]:.3f}]\n"
            
            # 將 3x3 矩陣轉換為軸角表示
            axis, angle = matrix_to_axis_angle(value)
            result += f"\n軸角表示:\n"
            result += f"旋轉軸: [{axis[0]:.3f}, {axis[1]:.3f}, {axis[2]:.3f}]\n"
            result += f"旋轉角度: {math.degrees(angle):.3f}度"
            return result
        # 如果是向量
        elif value.shape == (3,):
            return f"[{value[0]:.3f}, {value[1]:.3f}, {value[2]:.3f}]"
    # 如果是列表
    elif isinstance(value, list):
        n = len(value)
        if n == 3:
            return f"[{value[0]:.3f}, {value[1]:.3f}, {value[2]:.3f}]"
        elif n == 4:
            return f"[{value[0]:.3f}, {value[1]:.3f}, {value[2]:.3f}, {value[3]:.3f}]"
        elif n == 9:
            result = "方向矩陣 (3x3):\n"
            for i in range(0, 9, 3):
                result += f"[{value[i]:.3f}, {value[i+1]:.3f}, {value[i+2]:.3f}]\n"
            
            # 將 3x3 矩陣轉換為軸角表示
            matrix = np.array(value).reshape(3, 3)
            axis, angle = matrix_to_axis_angle(matrix)
            result += f"\n軸角表示:\n"
            result += f"旋轉軸: [{axis[0]:.3f}, {axis[1]:.3f}, {axis[2]:.3f}]\n"
            result += f"旋轉角度: {math.degrees(angle):.3f}度"
            return result
        elif n == 16:
            result = "方向矩陣 (4x4):\n"
            for i in range(0, 16, 4):
                result += f"[{value[i]:.3f}, {value[i+1]:.3f}, {value[i+2]:.3f}, {value[i+3]:.3f}]\n"
            return result
    else:
        return f"未知格式: {type(value)}"

# Arm setup
arm_names = [f'arm{i}' for i in range(1, 6)]
arm_motors = {name: robot.getDevice(name) for name in arm_names}
arm_sensors = {name: robot.getDevice(f'{name}sensor') for name in arm_names}
arm_positions = {name: 0.0 for name in arm_names}

for motor in arm_motors.values():
    motor.setVelocity(ARM_VELOCITY)

# Enable position sensors
for sensor in arm_sensors.values():
    sensor.enable(TIME_STEP)

# 每個相機的固定 translation 和 rotation 參數
CAMERA_POSE_PRESETS = {
    "cam_front": {
        "translation": [0.19, 0.0, 0.4],
        "rotation": [0, 1, 0, 0.2618]
    },
    "cam_left": {
        "translation": [0, -0.2, 0.35],
        # "rotation": combine_axis_rotations([0, 1, 0, 0.2618], [0, 0, 1, math.pi / 2])
        "rotation": [0, 0, 1, math.pi / 2]
    },
    "cam_right": {
        "translation": [0, 0.2, 0.35],
        # "rotation": combine_axis_rotations([0, 1, 0, 0.2618], [0, 0, 1, -math.pi / 2])
        "rotation": [0, 0, 1, -math.pi / 2]
    }
}

# 呼叫 setup_all_cameras 並取得裝置與參數
camera_names = ["cam_front", "cam_left", "cam_right"]
camera_devices = {}
camera_params_all = {}

def update_camera_params():
    global camera_params_all

    robot_node = robot.getSelf()
    robot_rotation = np.array(robot_node.getOrientation()).reshape(3, 3)
    robot_position = np.array(robot_node.getPosition())

    updated_params = {}
    for name in camera_names:
        node = robot.getFromDef(name)
        cam = robot.getDevice(name)
        if node is None or cam is None:
            continue

        params = {
            'translation': node.getField("translation").getSFVec3f(),
            'rotation': node.getField("rotation").getSFRotation(),
            'fov': node.getField("fieldOfView").getSFFloat(),
            'near': node.getField("near").getSFFloat(),
            'far': node.getField("far").getSFFloat(),
        }
        params['fov_half'] = params['fov'] / 2

        axis = np.array(params['rotation'][:3])
        angle = params['rotation'][3]
        camera_local_rotation = axis_angle_to_matrix(axis, angle)
        rot_matrix = robot_rotation @ camera_local_rotation
        params['rot_matrix'] = rot_matrix

        local_offset = np.array(params['translation'])
        world_position = robot_position + robot_rotation @ local_offset
        params['world_position'] = world_position

        view_distance = 1.0
        camera_width = cam.getWidth()
        camera_height = cam.getHeight()
        params['view_width'] = 2 * view_distance * math.tan(params['fov_half'])
        params['view_height'] = params['view_width'] * (camera_height / camera_width)

        updated_params[name] = params

    camera_params_all = updated_params

def setup_all_cameras():
    global camera_devices

    for name in camera_names:
        cam = robot.getDevice(name)
        if cam is None:
            print(f"[ERROR] 相機裝置 {name} 不存在！")
            continue

        cam.enable(TIME_STEP)
        camera_devices[name] = cam

        # 設定相機位姿
        translation = CAMERA_POSE_PRESETS[name]["translation"]
        rotation = CAMERA_POSE_PRESETS[name]["rotation"]
        node = robot.getFromDef(name)
        node.getField("translation").setSFVec3f(translation)
        node.getField("rotation").setSFRotation(rotation)

    update_camera_params()

def initialize_arm_positions():
    """初始化手臂位置到預設角度"""
    print("\n初始化手臂位置...")
    for name in arm_names:
        if name in ARM_ANGLE_ERRORS:
            target_angle = ARM_ANGLE_ERRORS[name]
            print(f"有誤差，設置 {name} 到 {math.degrees(target_angle):.1f} 度")
            arm_motors[name].setPosition(target_angle)
        else:
            arm_motors[name].setPosition(0.0)
        passive_wait(0.5)  # 等待手臂移動
        current_angle = arm_sensors[name].getValue()

    for name in arm_names:
        current_angle = arm_sensors[name].getValue()
        print(f"{name} 當前角度: {math.degrees(current_angle):.1f}度")
    
    # 初始化時打開夾爪
    gripper_release()
    passive_wait(1.0)

def initialize_robot_positions():
    """初始化機器人的位置和方向"""
    print("\n初始化機器人位置...")
    robot_node = robot.getFromDef("YOUBOT")
    if robot_node is None:
        print("無法找到 YOUBOT 節點")
        return False
    
    # 設置位置
    translationField = robot_node.getField("translation")
    translationField.setSFVec3f(ROBOT_INITIAL_POSITION)
    
    # 設置方向
    rotationField = robot_node.getField("rotation")
    rotationField.setSFRotation(ROBOT_INITIAL_ROTATION)
    
    print("機器人位置初始化完成")
    print(f"位置: [{ROBOT_INITIAL_POSITION[0]:.3f}, {ROBOT_INITIAL_POSITION[1]:.3f}, {ROBOT_INITIAL_POSITION[2]:.3f}]")
    print(f"角度: [{ROBOT_INITIAL_ROTATION[0]:.3f}, {ROBOT_INITIAL_ROTATION[1]:.3f}, {ROBOT_INITIAL_ROTATION[2]:.3f}, {ROBOT_INITIAL_ROTATION[3]:.3f}], ")
    return True

def initialize_kuka_box():
    """初始化 KUKA box 的位置到指定座標
    
    Returns:
        bool: 是否成功初始化
    """
    print("\n初始化 KUKA box 位置...")
    kuka_node = robot.getFromDef("KUKA_BOX1")
    
    if kuka_node is None:
        print("找不到 KUKA box 節點")
        return False
    
    # 設置位置
    translationField = kuka_node.getField("translation")
    translationField.setSFVec3f(KUKA_BOX_INITIAL_POSITION["shelf_A"])
    
    # 設置方向
    rotationField = kuka_node.getField("rotation")
    rotationField.setSFRotation(KUKA_BOX_INITIAL_ROTATION["shelf_A"])

    # 4. 獲取 KUKA box 的實際大小
    kuka_node = robot.getFromDef("KUKA_BOX1")
    if kuka_node:
        size_field = kuka_node.getField("size")
        if size_field:
            actual_size = size_field.getSFVec3f()
            print("\nKUKA box 實際大小:")
            print(f"寬度: {actual_size[0]:.3f}m")
            print(f"高度: {actual_size[1]:.3f}m")
            print(f"深度: {actual_size[2]:.3f}m")
            
            # 更新 KUKA_BOX_SIZE 常數
            global KUKA_BOX_SIZE
            KUKA_BOX_SIZE = {
                'width': actual_size[0],
                'height': actual_size[1],
                'depth': actual_size[2]
            }
            # print("\n已更新 KUKA_BOX_SIZE 常數")
    
    print("KUKA box 位置初始化完成")
    print(f"位置: [{KUKA_BOX_INITIAL_POSITION['front'][0]:.3f}, {KUKA_BOX_INITIAL_POSITION['front'][1]:.3f}, {KUKA_BOX_INITIAL_POSITION['front'][2]:.3f}]")
    print(f"角度: [{KUKA_BOX_INITIAL_ROTATION['front'][0]:.3f}, {KUKA_BOX_INITIAL_ROTATION['front'][1]:.3f}, {KUKA_BOX_INITIAL_ROTATION['front'][2]:.3f}, {KUKA_BOX_INITIAL_ROTATION['front'][3]:.3f}]")
    return True

def initialize_wooden_box_position():
    """初始化 wooden box 的位置到指定座標
    
    Returns:
        bool: 是否成功初始化
    """
    print("\n初始化 wooden box 位置...")
    wooden_box_node = robot.getFromDef("WOODEN_BOX")
    
    if wooden_box_node is None:
        print("找不到 KUKA box 節點")
        return False
    
    # 設置位置
    translationField = wooden_box_node.getField("translation")
    translationField.setSFVec3f(WOODEN_BOX_INITIAL_POSITION["front"])
    
    # 設置方向
    rotationField = wooden_box_node.getField("rotation")
    rotationField.setSFRotation(WOODEN_BOX_INITIAL_ROTATION["front"])
    
    print("wooden box 位置初始化完成")
    print(f"位置: [{WOODEN_BOX_INITIAL_POSITION['front'][0]:.3f}, {WOODEN_BOX_INITIAL_POSITION['front'][1]:.3f}, {WOODEN_BOX_INITIAL_POSITION['front'][2]:.3f}]")
    print(f"角度: [{WOODEN_BOX_INITIAL_ROTATION['front'][0]:.3f}, {WOODEN_BOX_INITIAL_ROTATION['front'][1]:.3f}, {WOODEN_BOX_INITIAL_ROTATION['front'][2]:.3f}, {WOODEN_BOX_INITIAL_ROTATION['front'][3]:.3f}]")
    return True

def arm_set_position(name, value):
    """設置手臂關節位置，並檢查是否在極限範圍內
    
    Args:
        name: 關節名稱
        value: 目標角度（弧度）
    """
    if name in arm_motors:
        # 檢查是否在極限範圍內
        if name in ARM_JOINT_LIMITS:
            limits = ARM_JOINT_LIMITS[name]
            if value < limits['min']:
                print(f"警告: {name} 角度 {math.degrees(value):.1f}度 小於最小限制 {math.degrees(limits['min']):.1f}度")
                value = limits['min']
            elif value > limits['max']:
                print(f"警告: {name} 角度 {math.degrees(value):.1f}度 大於最大限制 {math.degrees(limits['max']):.1f}度")
                value = limits['max']
        
        arm_positions[name] = value
        arm_motors[name].setPosition(value)

def arm_stop(name):
    if name in arm_motors:
        # 獲取當前位置並設置為目標位置，這樣可以立即停止運動
        current_pos = arm_sensors[name].getValue()
        arm_positions[name] = current_pos
        arm_motors[name].setPosition(current_pos)

def emergency_stop():
    """緊急停止功能"""
    print("Emergency stop activated!")
    set_wheel_velocity(0, 0, 0, 0)
    initialize_arm_positions()
    gripper_release()

# Gripper setup
gripper_left = robot.getDevice('finger::left')
gripper_right = robot.getDevice('finger::right')

gripper_left.setVelocity(GRIPPER_VELOCITY)
gripper_right.setVelocity(GRIPPER_VELOCITY)

def gripper_grip():
    gripper_left.setPosition(0.0)
    gripper_right.setPosition(0.0)

def gripper_release():
    gripper_left.setPosition(0.025)
    gripper_right.setPosition(0.025)    

# Helper function for passive waiting
def passive_wait(seconds):
    start_time = robot.getTime()
    while robot.getTime() < start_time + seconds:
        if robot.step(TIME_STEP) == -1:
            break

def get_robot_base_position():
    """獲取 Youbot base 的世界座標"""
    robot_node = robot.getSelf()
    if robot_node is None:
        print("無法獲取機器人節點")
        return None
    
    position = robot_node.getPosition()
    orientation = robot_node.getOrientation()
    print(f"\n=== 機器人基座信息 ===")
    print("位置:", info(position))
    
    # 使用新的函數處理方向信息
    print("方向:", info(orientation))
    
    return position

def get_kuka_box_position():
    """直接從 Webots 場景中獲取 KUKA box 的位置
    
    Returns:
        tuple: (position, orientation) 或 None（如果找不到物體）
        position: [x, y, z] 世界座標
        orientation: [x, y, z, angle] 旋轉四元數
    """
    # 使用 Supervisor 獲取 KUKA box 節點
    kuka_node = robot.getFromDef("KUKA_BOX1")  # 請確保在 Webots 中設置了正確的 DEF 名稱
    
    if kuka_node is None:
        print("找不到 KUKA box 節點")
        return None
    
    # 獲取位置和方向
    position = kuka_node.getPosition()
    orientation = kuka_node.getOrientation()
    
    print("\nKUKA box 實際位置：")
    print(f"位置: {position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}")
    # print(f"方向: {orientation}")
    
    return position, orientation

def get_arm_world_positions():
    """使用正向運動學計算所有手臂關節的世界座標
    
    Returns:
        dict: 包含每個關節世界座標的字典
    """
    # 獲取機器人基座位置
    base_pos = get_robot_base_position()
    if base_pos is None:
        return {}
    
    # 獲取當前所有關節角度並應用誤差補償
    arm_angles = {}
    for name in arm_names:
        sensor_angle = arm_sensors[name].getValue()
        if name in ARM_ANGLE_ERRORS:
            arm_angles[name] = sensor_angle - ARM_ANGLE_ERRORS[name]
        else:
            arm_angles[name] = sensor_angle
    
    # 計算世界座標
    current_pos = np.array([
        base_pos[0] + 0.156,  # base 的 X 偏移
        base_pos[1],          # base 的 Y 偏移
        base_pos[2]           # base 的 Z 偏移
    ])
    current_rot = np.eye(3)
    world_positions = {}

    # 計算 arm1 的位置和旋轉
    current_pos = np.array(current_pos) + ANCHORS['arm1']
    world_positions['arm1'] = current_pos.copy()
    
    arm1_angle = arm_angles.get('arm1', 0.0)
    current_rot = rotation_matrix(ROTATION_AXES['arm1'], arm1_angle)

    for joint in ['arm2', 'arm3', 'arm4', 'arm5', 'gripper']:
        offset = ANCHORS[joint]
        rotated_offset = current_rot @ offset
        current_pos += rotated_offset
        world_positions[joint] = current_pos.copy()
        
        if joint != 'gripper':
            theta = arm_angles.get(joint, 0.0)
            axis = ROTATION_AXES[joint]
            R = rotation_matrix(axis, theta)
            current_rot = current_rot @ R
    
    return world_positions

def print_arm_positions(world_positions):
    """輸出手臂關節的世界座標
    
    Args:
        world_positions: 由 get_arm_world_positions 返回的座標字典
    """
    print("\n=== 手臂關節世界座標 ===")
    base_pos = get_robot_base_position()
    print(f"基座位置: [{base_pos[0]:.3f}, {base_pos[1]:.3f}, {base_pos[2]:.3f}]")
    
   

    print("\n當前關節角度：")
    for name in arm_names:
        current_angle = arm_sensors[name].getValue()
        print(f"{name}: {math.degrees(current_angle):.1f}度")

    print("\n各關節角度(已補償誤差)：")
    for name in arm_names:
        current_angle = arm_sensors[name].getValue()
        if name in ARM_ANGLE_ERRORS:
            current_angle = current_angle - ARM_ANGLE_ERRORS[name]
        print(f"{name}: {math.degrees(current_angle):.1f}度")

     # 輸出每個關節的詳細信息
    print("\n各關節位置：")
    for name in ['arm1', 'arm2', 'arm3', 'arm4', 'arm5', 'gripper']:
        pos = world_positions[name]
        print(f"{name}: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]")
    
    # # 計算並輸出關節之間的距離
    # print("\n關節間距離：")
    # prev_pos = None
    # for name in ['arm1', 'arm2', 'arm3', 'arm4', 'arm5', 'gripper']:
    #     current_pos = world_positions[name]
    #     if prev_pos is not None:
    #         distance = np.linalg.norm(np.array(current_pos) - np.array(prev_pos))
    #         print(f"{prev_name} 到 {name}: {distance:.3f}m")
    #     prev_pos = current_pos
    #     prev_name = name
    
    # # 計算 gripper 到基座的距離
    # gripper_pos = world_positions['gripper']
    # base_to_gripper = np.linalg.norm(np.array(gripper_pos) - np.array(base_pos))
    # print(f"\n基座到 gripper 總距離: {base_to_gripper:.3f}m")
    
    print("\n=== 信息輸出完成 ===")

def get_oriented_offset(gripper_pitch=math.radians(0)):
    robot_node = robot.getSelf()
    if robot_node is None:
        print("Cannot get robot node")
        return None
    
    # 獲取機器人的方向矩陣
    orientation = robot_node.getOrientation()
    orientation_matrix = np.array(orientation).reshape(3, 3)
    
    # 合併 arm5 和 gripper 的原始偏移向量
    original_offset = ANCHORS['arm5'] + ANCHORS['gripper']
    
    cos_p = math.cos(gripper_pitch + math.radians(90))
    sin_p = math.sin(gripper_pitch + math.radians(90))
    pitch_rot = np.array([
        [cos_p, 0, sin_p],
        [0,     1,    0],
        [-sin_p, 0, cos_p]
    ])

    rotated_offset = pitch_rot @ original_offset
    final_offset = orientation_matrix @ rotated_offset
    print("IN get_oriented_offset:")
    # print(f"    orientation_matrix: {info(orientation_matrix)}")
    print(f"    pitch_rot: {info(pitch_rot)}")
    print(f"    rotated_offset: {info(rotated_offset)}")
    print(f"    final_offset: {info(final_offset)}")
    # return rotated_offset
    return final_offset

def try_pitch(base_point, target_pos, current_rot, offset_rot, gripper_pitch, reverse=False):
    try:
        wrist_offset = get_oriented_offset(gripper_pitch)
        wrist_vector = offset_rot @ wrist_offset
        wrist_target = np.array(target_pos) - wrist_vector

        current_pos = base_point + current_rot @ ANCHORS['arm2']
        delta = wrist_target - current_pos
        local_delta = current_rot.T @ delta
        x, z = local_delta[0], local_delta[2]
        r = math.sqrt(x**2 + z**2)

        L1 = np.linalg.norm(ANCHORS['arm3'])
        L2 = np.linalg.norm(ANCHORS['arm4'])

        if r > L1 + L2:
            print(f"❌ Error: r > L1 + L2: {r:.3f} > {L1 + L2:.3f}")
            print(f"reverse: {reverse}")
            print(f"Arm 1 current_rot: {info(current_rot)}")
            print(f"Arm 1 offset_rot: {info(offset_rot)}")
            print(f"ANCHORS['arm5'] + ANCHORS['gripper']: {info(ANCHORS['arm5'] + ANCHORS['gripper'])}")
            print(f"wrist_offset: {info(wrist_offset)}")
            print(f"wrist_vector: {info(wrist_vector)}")
            print(f"wrist_target: {info(wrist_target)}")
            return None

        cos_theta3 = (L1**2 + L2**2 - r**2) / (2 * L1 * L2)
        cos_theta3 = np.clip(cos_theta3, -1.0, 1.0)
        theta3 = math.acos(cos_theta3)

        theta_trianglefor2 = math.acos((L1**2 + r**2 - L2**2) / (2 * L1 * r))
        theta_addfor2 = math.atan2(z, x)
        if theta_addfor2 < 0:
            theta_addfor2 += 2 * math.pi
            theta2 = theta_addfor2 - theta_trianglefor2
        else:
            theta2 = theta_addfor2 + theta_trianglefor2

        angle_2 = math.radians(-90) + theta2

        if reverse:
            angle_3 = math.radians(180) - theta3
            angle_4 = gripper_pitch + math.radians(90) - (angle_2 + angle_3)
        else:
            angle_3 = -(math.radians(180) - theta3)
            angle_4 = -gripper_pitch + math.radians(-90) - (angle_2 + angle_3)

        
        joint_angles = {
            # 'arm1': arm_angles['arm1'],  # This is the angle after correcting the error
            'arm2': angle_2,
            'arm3': angle_3,
            'arm4': angle_4
        }
        error_found = False

        for joint_name, angle in joint_angles.items():
            limits = ARM_JOINT_LIMITS[joint_name]
            if not (limits['min'] <= angle <= limits['max']):
                print(f"❌ Error: {joint_name} exceeds angle limit: {math.degrees(angle):.1f}° Not in [{math.degrees(limits['min']):.1f}°, {math.degrees(limits['max']):.1f}°]")
                error_found = True

        if error_found:
            for joint_name, angle in joint_angles.items():
                limits = ARM_JOINT_LIMITS[joint_name]
                if limits['min'] <= angle <= limits['max']:
                    print(f"✅ Normal: {joint_name} = {math.degrees(angle):.1f}° In the range [{math.degrees(limits['min']):.1f}°, {math.degrees(limits['max']):.1f}°]")
            
            print(f"reverse: {reverse}")
            print(f"Arm 1 current_rot: {info(current_rot)}")
            print(f"Arm 1 offset_rot: {info(offset_rot)}")
            print(f"ANCHORS['arm5'] + ANCHORS['gripper']: {info(ANCHORS['arm5'] + ANCHORS['gripper'])}")
            print(f"wrist_offset: {info(wrist_offset)}")
            print(f"wrist_vector: {info(wrist_vector)}")
            print(f"wrist_target: {info(wrist_target)}")
            print(f"Arm 2 current_pos: {info(current_pos)}")
            print(f"Arm 2 to Arm 4 delta: {info(delta)}")
            print(f"Arm 2 to Arm 4 local_delta: {info(local_delta)}")
            print(f"Arm 2 to Arm 4's x: {x:.3f}, z: {z:.3f}")
            print(f"Arm 2 to Arm 4 r: {r:.3f}")
            print(f"Arm2 to Arm3 L1: {L1:.3f}, Arm3 to Arm4 L2: {L2:.3f}")
            print(f"Arm 2 to Arm 3 to Arm 4 cos_theta3: {cos_theta3:.3f}")
            print(f"Arm 2 to Arm 3 to Arm 4 cos_theta3_cliped: {cos_theta3:.3f}")
            print(f"Arm 2 to Arm 3 to Arm 4 theta3: {theta3:.3f}, {math.degrees(theta3):.1f}°")
            print(f"Arm 4 to Arm 2 to Arm 3 theta_trianglefor2: {theta_trianglefor2:.3f}, {math.degrees(theta_trianglefor2):.1f}°")
            print(f"Horizontal to Arm 2 to Arm 4 theta_addfor2: {theta_addfor2:.3f}, {math.degrees(theta_addfor2):.1f}°")
            print(f"Horizontal to Arm 2 to Arm 3 theta2: {theta2:.3f}, {math.degrees(theta2):.1f}°")
            return None

        return {
            'arm2': angle_2,
            'arm3': angle_3,
            'arm4': angle_4
        }
    except:
        return None

def suggest_valid_pitch(base_point, target_pos, current_rot, offset_rot, reverse=False):
    print("開始嘗試 gripper_pitch 從 90° 到 0°...")

    for deg in range(90, -1, -5):
        test_pitch = math.radians(deg)
        print(f"嘗試 gripper_pitch = {deg}°")
        arm_angles = try_pitch(base_point, target_pos, current_rot, offset_rot, test_pitch, reverse)
        if arm_angles:
            print(f"✔ 成功找到合法姿態：gripper_pitch = {deg}°")
            arm_angles['gripper_pitch'] = test_pitch
            return arm_angles

    print("❌ 無法在 90°~0° 範圍內找到合法 gripper_pitch")
    return None

def solve_inverse_kinematics(base_pos, target_pos, gripper_pitch=None):
    arm_angles = {}
    base_offset = np.array([0.156, 0.0, 0.0]) + ANCHORS['arm1']
    base_point = np.array(base_pos) + base_offset
    dx, dy = target_pos[0] - base_point[0], target_pos[1] - base_point[1]

    theta1 = math.atan2(dy, dx)
    offset_rot = rotation_matrix(ROTATION_AXES['arm1'], theta1)

    arm1_limits = ARM_JOINT_LIMITS['arm1']
    if theta1 < arm1_limits['min'] or theta1 > arm1_limits['max']:
        print(f"Warning: theta1 ({math.degrees(theta1):.1f}°) exceeds arm1 limit")
        theta1 = (theta1 + math.pi) % (2 * math.pi)
        current_rot = rotation_matrix(ROTATION_AXES['arm1'], theta1)
        reverse = True
    else:
        current_rot = offset_rot
        reverse = False

    arm_angles['arm1'] = theta1 + ARM_ANGLE_ERRORS.get('arm1', 0.0)

    if gripper_pitch is None:
        print("Auto-estimate gripper_pitch...")
        result = suggest_valid_pitch(base_point, target_pos, current_rot, offset_rot, reverse)
        if result is None:
            return None
        arm_angles.update(result)
        arm_angles['arm5'] = 0.0
        return arm_angles
    else:
        print(f"Selected gripper_pitch: {math.degrees(gripper_pitch):.1f}°")
        result = try_pitch(base_point, target_pos, current_rot, offset_rot, gripper_pitch, reverse)
        if result is None:
            return None
        arm_angles.update(result)
        arm_angles['arm5'] = 0.0
        return arm_angles

def pick_up_sequence(target_pos=None):
    """Execute pick up sequence"""
    print("Start pick up sequence")
    
    # 1. 獲取 KUKA box 的實際位置
    if target_pos is None:
        actual_position = get_kuka_box_position()
    else:
        actual_position = [target_pos, None]
        
    if actual_position is None:
        print("Cannot get KUKA box position")
        return False
    
    kuka_position, kuka_orientation = actual_position
    # kuka_position,_ = detect_kuka_box()
    
    # 2. 獲取 Youbot base 位置
    base_position = get_robot_base_position()
    if base_position is None:
        print("Cannot get robot position")
        return False
    
    # 3. 計算手臂角度
    print("\nCalculate arm angles...")
    gripper_pitch = math.radians(20)
    joint_angles = solve_inverse_kinematics(base_position, kuka_position, gripper_pitch)
    # joint_angles = solve_inverse_kinematics(base_position, kuka_position)
    if joint_angles is None:
        print("Cannot calculate valid joint angles")
        # initialize_arm_positions()
        return False
    
    # 4. 移動手臂到目標位置
    print("Move arm to target position...")
    for joint_name, angle in joint_angles.items():
        print(f"Move {joint_name} to {math.degrees(angle):.1f}°")
        arm_set_position(joint_name, angle)
        passive_wait(2.0)
    
    # for joint_name, angle in reversed(list(joint_angles.items())):
    #     print(f"移動 {joint_name} 到 {math.degrees(angle):.1f}度")
    #     arm_set_position(joint_name, angle)
    #     passive_wait(2.0)
    
    # 5. 持續監控 gripper 位置直到達到目標或超時
    print("\nMonitor gripper position...")
    start_time = robot.getTime()
    timeout = 10.0  # 10 秒超時
    min_distance = float('inf')
    
    while robot.getTime() - start_time < timeout:
        world_positions = get_arm_world_positions()
        gripper_pos = world_positions['gripper']
        distance = np.linalg.norm(np.array(kuka_position) - np.array(gripper_pos))
        
        # 更新最小距離
        min_distance = min(min_distance, distance)
        
        print(f"Gripper to target distance: {distance:.3f}m")
        
        if distance < 0.1:  # 10cm 以內
            print("Reach target distance, wait 2 seconds to pick up...")
            passive_wait(2.0)
            print("Pick up Object...")
            gripper_grip()
            passive_wait(1.0)
            print("Pick up Object Done")
            break
        
        # If distance starts to increase, it may mean that the target has been missed
        if distance > min_distance * 1.5:  # Distance increases by more than 50%
            print("Warning: Gripper is moving away from target")
            return False
            
        passive_wait(0.5)  # Check every 0.5 seconds
    
    if min_distance >= 0.1:
        print(f"\nPick up failed:")
        print(f"Minimum distance: {min_distance:.3f}m")
        print(f"Timeout: {timeout:.1f}s")
        return False

    # 6. Execute placement sequence
    return True

def place_on_platform_sequence( target_pos=None):
    """執行放置序列"""
    print("\n開始放置序列")
    # 1. 獲取 Youbot base 位置
    base_position = get_robot_base_position()
    if base_position is None:
        print("無法獲取機器人位置")
        return False
    
    if target_pos is None:
        print("計算放置平台位置...")
        platform_position = [
        base_position[0] - 0.2,  # 後方 0.2m
        base_position[1],        # 保持 y 座標不變
        base_position[2] + 0.06  # 上方 0.06m
    ]
    else:
        platform_position = target_pos
    # 2. 計算放置平台位置
   
    print(f"放置平台位置: {info(platform_position)}")
    
    # 3. 計算放置時的手臂角度
    print("計算放置時的手臂角度...")
    gripper_pitch = math.radians(20)
    # place_angles = solve_inverse_kinematics(base_position, platform_position)
    place_angles = solve_inverse_kinematics(base_position, platform_position, gripper_pitch)
    if place_angles is None:
        print("無法計算出有效的放置角度")
        return False
    
    # 4. 移動手臂到放置位置
    print("移動手臂到放置位置...")
    for joint_name, angle in place_angles.items():
        print(f"移動 {joint_name} 到 {math.degrees(angle):.1f}度")
        arm_set_position(joint_name, angle)
        passive_wait(0.5)
    
    # 5. 持續監控 gripper 位置直到達到放置位置或超時
    print("\n監控放置位置...")
    start_time = robot.getTime()
    timeout = 10.0  # 10 秒超時
    min_distance = float('inf')
    
    while robot.getTime() - start_time < timeout:
        world_positions = get_arm_world_positions()
        gripper_pos = world_positions['gripper']
        distance = np.linalg.norm(np.array(platform_position) - np.array(gripper_pos))
        
        # 更新最小距離
        min_distance = min(min_distance, distance)
        
        print(f"Gripper 到放置位置距離: {distance:.3f}m")
            
        passive_wait(0.5)  # 每 0.5 秒檢查一次
        if distance < 0.1:  # 10cm 以內
            print("達到放置位置，等待 2 秒後放開...")
            passive_wait(2.0)
            print("放開物體...")
            gripper_release()
            passive_wait(1.0)
            print("放置完成")
        
        # 如果距離開始變大，可能表示已經錯過最佳位置
        if distance > min_distance * 1.5:  # 距離增加超過 50%
            print("警告：Gripper 正在遠離放置位置")
            break
            
        passive_wait(0.5)  # 每 0.5 秒檢查一次
        
    if min_distance >= 0.1:
        print(f"\n放置失敗：")
        print(f"最小距離: {min_distance:.3f}m")
        print(f"超時時間: {timeout:.1f}秒")
        return False

    scheduler.mark_task_done(success=True, stage="pick")
    return True

def color_mask(image_array, color="gray"):
    """
    根據指定顏色建立遮罩。
    支援 gray, red, green, blue, yellow, black, white。
    """
    r, g, b = image_array[:, :, 0], image_array[:, :, 1], image_array[:, :, 2]
    if color == "gray":
        return (
            (abs(r - g) < 10) & (abs(g - b) < 10) & (r > 130) & (r < 170)
        )
    elif color == "red":
        return (r > 150) & (g < 100) & (b < 100)
    elif color == "green":
        return (g > 150) & (r < 100) & (b < 100)
    elif color == "blue":
        return (b > 150) & (r < 100) & (g < 100)
    elif color == "yellow":
        return (r > 150) & (g > 150) & (b < 100)
    elif color == "black":
        return (r < 50) & (g < 50) & (b < 50)
    elif color == "white":
        return (r > 200) & (g > 200) & (b > 200)
    else:
        return np.zeros_like(r, dtype=bool)

def calculate_kuka_position_with_matrix(image_x, image_y, distance, camera_width, camera_height, camera_params):
    """
    從影像座標與距離推估世界座標（補償幾何中心）
    """
    # Step 1: normalize to NDC
    x_ndc = (image_x - camera_width / 2) / (camera_width / 2)
    y_ndc = (image_y - camera_height / 2) / (camera_height / 2)

    # Step 2: compute direction in camera frame
    x_angle = math.tan(camera_params['fov_half']) * x_ndc
    y_angle = math.tan(camera_params['fov_half']) * y_ndc
    direction_camera = np.array([1.0, x_angle, -y_angle])  # ✅ X 為前，Y 為左右，Z 為上下
    # direction_camera = [forward (X+), right (Y+), down (Z−)] for this specific camera orientation

    # Step 3: rotate to world frame
    R = camera_params['rot_matrix']
    direction_world = R @ direction_camera
    direction_world = direction_world / np.linalg.norm(direction_world)

    print(f"Direction in camera frame: {info(direction_camera)}")
    print(f"Direction in world frame: {info(direction_world)}")

    # Step 4: estimate hit point on box surface
    camera_pos = camera_params['world_position']
    surface_point = camera_pos + direction_world * distance

    # Step 5: apply offset to object center (沿視線方向補正深度/2)
    box_center_offset = direction_world * (KUKA_BOX_SIZE['depth'] / 2)
    center_point = surface_point - box_center_offset

    return center_point.tolist()

def calculate_distance_from_size(pixel_width, pixel_height, camera_params, correction_factor=1.0):
    """
    根據物體影像大小估算距離，使用對角線計算並可套用修正係數。
    """
    fov_half = camera_params['fov_half']
    camera_width = camera_params['view_width']
    focal_length_px = (camera_width / 2) / math.tan(fov_half)

    pixel_diag = math.sqrt(pixel_width**2 + pixel_height**2)
    real_diag = math.sqrt(KUKA_BOX_SIZE['width']**2 + KUKA_BOX_SIZE['height']**2)

    distance = (real_diag * focal_length_px) / pixel_diag

    return distance * correction_factor

def detect_kuka_box(target_camera=None, target_color="gray"):
    update_camera_params()

    for name in camera_names:
        if target_camera and target_camera.lower() not in name.lower():
            continue

        cam = camera_devices[name]
        params = camera_params_all[name]

        if params['world_position'] is None or params['fov_half'] is None:
            print(f"Error: Camera parameters not initialized for {name}")
            continue

        image = cam.getImage()
        camera_width = cam.getWidth()
        camera_height = cam.getHeight()
        image_array = np.frombuffer(image, dtype=np.uint8).reshape((camera_height, camera_width, 4))

        mask = color_mask(image_array[:, :, :3], color=target_color)
        mask_uint8 = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest)
            center_x = x + w // 2
            center_y = y + h // 2
            pixel_width = w
            pixel_height = h

            image_bgr = cv2.cvtColor(image_array[:, :, :3], cv2.COLOR_RGB2BGR).copy()
            cv2.circle(image_bgr, (center_x, center_y), 5, (0, 0, 255), -1)
            cv2.rectangle(image_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(image_bgr, f"{pixel_width}x{pixel_height}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.namedWindow(f"{name}_KUKA Box", cv2.WINDOW_NORMAL)  # 可拉伸大小
            cv2.resizeWindow(f"{name}_KUKA Box", 800, 600)          # 指定初始大小
            cv2.imshow(f"{name}_KUKA Box", image_bgr)
            cv2.waitKey(1)

            relative_x = (center_x - camera_width / 2) / (camera_width / 2)
            relative_y = (center_y - camera_height / 2) / (camera_height / 2)

            estimated_distance = calculate_distance_from_size(pixel_width, pixel_height, params)

            kuka_position = calculate_kuka_position_with_matrix(
                image_x=center_x,
                image_y=center_y,
                distance=estimated_distance,
                camera_width=camera_width,
                camera_height=camera_height,
                camera_params=params
            )

            if kuka_position is None:
                continue

            

            print(f"\n[{name}] 偵測到 KUKA box:")
            print(f"相機視野中的相對位置: ({relative_x:.2f}, {relative_y:.2f})")
            print(f"相機世界座標: {info(params['world_position'])}")
            print(f"KUKA box 預測世界座標: {info(kuka_position)}")
            print(f"估算距離: {estimated_distance:.2f}m")
            print(f"物體像素大小: {pixel_width}x{pixel_height}")

            return kuka_position, estimated_distance

        print(f"[{name}] 未偵測到 {target_color} KUKA box")

    return None

def compare_kuka_positions():
    """比較相機偵測到的 KUKA box 位置和實際位置"""
    print("\n=== 比較 KUKA box 位置 ===")
    
    # 1. 獲取實際位置
    actual_position = get_kuka_box_position()
    if actual_position is None:
        print("無法獲取 KUKA box 實際位置")
        return
    
    actual_pos, actual_rot = actual_position
    print("\n實際位置:")
    print(f"位置: {info(actual_pos)}")
    print(f"方向: {info(actual_rot)}")
    
    # 2. 使用相機偵測位置
    detected_info = detect_kuka_box()
    if detected_info is None:
        print("\n無法使用相機偵測到 KUKA box")
        return
    
    detected_pos, detected_distance = detected_info
    print("\n相機偵測位置:")
    print(f"位置: {info(detected_pos)}")
    print(f"估算距離: {detected_distance:.3f}m")
    
    # 3. 計算誤差
    position_error = np.linalg.norm(np.array(actual_pos) - np.array(detected_pos))
    print("\n位置誤差分析:")
    print(f"總誤差: {position_error:.3f}m")
    print(f"X軸誤差: {abs(actual_pos[0] - detected_pos[0]):.3f}m")
    print(f"Y軸誤差: {abs(actual_pos[1] - detected_pos[1]):.3f}m")
    print(f"Z軸誤差: {abs(actual_pos[2] - detected_pos[2]):.3f}m")
    
    
    
    print("\n=== 比較完成 ===")

# 在主循環開始前調用初始化函數
print("\n=== 機器人初始化 ===")
setup_all_cameras()
initialize_robot_positions()
initialize_arm_positions()
initialize_wooden_box_position()
initialize_kuka_box()  # 添加 KUKA box 初始化
print("=== 初始化完成 ===\n")
# 修改鍵盤控制映射，移除移動相關的按鍵
print("\nControl commands:\n"
      " G:             Grip\n"
      " R:             Release\n"
      " 1:             Control 底部關節 - arm1(左右) and arm2(上下)\n"
      " 2:             Control 中部關節 - arm3(上下)\n"
      " 3:             Control 末端關節 - arm4(上下) and arm5(左右)\n"
      " Space:         Reset all joints\n"
      " P:             pick\n"
      " O:             Print arm info\n"
      " K:             Compare KUKA box positions\n")

# Map Setting
def world_to_grid(pos):
    gx = round((pos[0] + 5.0) / 0.5)
    gy = round((pos[1] + 5.0) / 0.5)
    return (gy, gx)  # row(y), col(x)

def grid_to_world(grid_pos):
    x = -5.0 + grid_pos[1] * 0.5
    y = -5.0 + grid_pos[0] * 0.5
    return [x, y]

def initial_MAP():
    for pos in shelf_positions:
        gy, gx = world_to_grid(pos)
        warehouse_map[gy, gx] = 1
        if gx + 1 < MAP_WIDTH:
            warehouse_map[gy, gx + 1] = 1
        if gx - 1 >= 0:
            warehouse_map[gy, gx - 1] = 1
    gy, gx = world_to_grid(platform)
    warehouse_map[gy, gx] = 2

# Draw Minimap
def draw_minimap():
    display.setColor(0xFFFFFF)
    display.fillRectangle(0, 0, display_width, display_height)
    for y in range(MAP_HEIGHT):
        for x in range(MAP_WIDTH):
            val = warehouse_map[y][x]
            if val == 1:
                display.setColor(0x666666)
            elif val == 2:
                display.setColor(0x00FF00)
            else:
                display.setColor(0xCCCCCC)
            py = (MAP_HEIGHT - 1 - y) * cell_size
            px = x * cell_size
            display.fillRectangle(px, py, cell_size, cell_size)
    ry, rx = world_to_grid(get_position())
    if 0 <= ry < MAP_HEIGHT and 0 <= rx < MAP_WIDTH:
        display.setColor(0xFF0000)
        py = (MAP_HEIGHT - 1 - ry) * cell_size
        px = rx * cell_size
        display.fillRectangle(px, py, cell_size, cell_size)

def astar(map_data, start, goal):
    rows, cols = map_data.shape
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    
    def h(p1, p2):
        return abs(p1[0]-p2[0]) + abs(p1[1]-p2[1])  # 曼哈頓距離

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path

        x, y = current
        for dx, dy in [(-1,0), (1,0), (0,-1), (0,1)]:
            nx, ny = x+dx, y+dy
            if 0 <= nx < rows and 0 <= ny < cols and map_data[nx][ny] == 0:
                neighbor = (nx, ny)
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    g_score[neighbor] = tentative_g
                    priority = tentative_g + h(neighbor, goal)
                    heapq.heappush(open_set, (priority, neighbor))
                    came_from[neighbor] = current
    return []

def correct_final_rotation(desired_rotation):
    robot_node = robot.getFromDef("YOUBOT")
    if robot_node:
        robot_node.getField("rotation").setSFRotation(desired_rotation)
        
def go_to_path(target_world, mark_done=True, is_internal=False):
    # Special case：如果目標是 [0, 0]，先走 [-0.5, 0]
    if target_world == [0.0, 0.0] and not is_internal:
        # print("Special case: first go to [-0.5, 0.0]")
        go_to_path([-0.5, 0.0], mark_done=False, is_internal=True)
        go_to_path([0.0, 0.0], mark_done=True, is_internal=True)
        return

    start_world = get_position()
    start_grid = world_to_grid(start_world)
    goal_grid = world_to_grid(target_world)

    # print(f"Start grid: {start_grid}, Goal grid: {goal_grid}")
    path = astar(warehouse_map, start_grid, goal_grid)
    if not path:
        # print("Can't find path.")
        if mark_done:
            scheduler.mark_task_done(success=False)
        return

    # print("PATH：", path)

    for node in path:
        if scheduler.is_interrupted():
            # print("Task Interrupted")
            set_wheel_velocity(0, 0, 0, 0)
            return
            
        target_point = grid_to_world(node)
        # print(f"Grid {node} → World {target_point}")
        move = go_to_target(target_point)
        if not move:
            # print("Interrupted. Stopping old path.")
            go_to_path(target_world, mark_done=mark_done)
            warehouse_map.fill(0)
            initial_MAP()
            draw_minimap()
            return 
    # 路徑完成後再精確走一次 target_world
    if not scheduler.is_interrupted():
        final_move = go_to_target(target_world)
        correct_final_rotation(ROBOT_INITIAL_ROTATION)
        if not final_move:
            if mark_done:
                scheduler.mark_task_done(success=False)
            return
            
    set_wheel_velocity(0, 0, 0, 0)
    
    if mark_done:
        scheduler.mark_task_done(success=True, stage="move")

# Get Position
def get_position():
    pos = gps.getValues()
    return [pos[0], pos[1]]

# Get Orientation
def get_orientation():
    north = compass.getValues()  # return [x, y, z]
    rad = math.atan2(north[0], north[1])
    return rad

def region_avg(start, end, lidar):
    lidar_data = lidar.getRangeImage()
    max_range = lidar.getMaxRange()
    region = lidar_data[start:end]
    region = [r for r in region if not math.isinf(r)]
    return sum(region) / len(region) if region else max_range

def try_evasive_maneuver_forward(lidar,threshold=0.035):
    lidar_data = lidar.getRangeImage()
    n = len(lidar_data)
    left = region_avg(0, n // 2, lidar)
    right = region_avg(n // 2, n, lidar)
    # print(f"[AVOID FORWARD] Lidar distances → LEFT: {left:.2f} | RIGHT: {right:.2f}")
    # Obstacle ahead — decide strafe direction
    if right >= left:
        # print("[AVOID FORWARD] Avoiding...")
        # For omni-wheels: strafe right
        set_wheel_velocity(-SPEED, SPEED, SPEED, -SPEED)
    else:
        # print("[AVOID FORWARD] Avoiding...")
        set_wheel_velocity(SPEED, -SPEED, -SPEED, SPEED)
    passive_wait(1.1)

def try_evasive_maneuver_backward(lidar,threshold=0.04):
    lidar_data = lidar.getRangeImage()
    n = len(lidar_data)
    left = region_avg(0, n // 2, lidar)
    right = region_avg(n // 2, n, lidar)
    # print(f"[AVOID BACKWARD] Lidar distances → LEFT: {left:.2f} | RIGHT: {right:.2f}")
    # Obstacle ahead — decide strafe direction
    if right < left:
        # print("[AVOID BACKWARD] Avoiding...")
        # For omni-wheels: strafe right
        set_wheel_velocity(-SPEED, SPEED, SPEED, -SPEED)
    else:
        # print("[AVOID BACKWARD] Avoiding...")
        set_wheel_velocity(SPEED, -SPEED, -SPEED, SPEED)
    passive_wait(1.1)

def try_evasive_maneuver_strafe_right(lidar,threshold=0.04):
    lidar_data = lidar.getRangeImage()
    n = len(lidar_data)
    left = region_avg(0, n // 2, lidar)
    right = region_avg(n // 2, n, lidar)

    # print(f"[AVOID RIGHT] Lidar distances → LEFT: {left:.2f} | RIGHT: {right:.2f}")
    # Obstacle ahead — decide strafe direction
    if right > left:
        # print("[AVOID RIGHT] Avoiding...")
        # For omni-wheels: strafe right
        set_wheel_velocity(SPEED, SPEED, SPEED, SPEED)
    else:
        # print("[AVOID RIGHT] Avoiding...")
        set_wheel_velocity(-SPEED, -SPEED, -SPEED, -SPEED)
    passive_wait(1.5)

def try_evasive_maneuver_strafe_left(lidar,threshold=0.05):
    lidar_data = lidar.getRangeImage()
    n = len(lidar_data)
    left = region_avg(0, n // 2, lidar)
    right = region_avg(n // 2, n, lidar)

    # print(f"[AVOID LEFT] Lidar distances → LEFT: {left:.2f} | RIGHT: {right:.2f}")
    # Obstacle ahead — decide strafe direction
    if right > left:
        # print("[AVOID LEFT]Avoiding...")
        # For omni-wheels: strafe right
        set_wheel_velocity(-SPEED, -SPEED, -SPEED, -SPEED)
    else:
        # print("[AVOID LEFT] Avoiding...")
        set_wheel_velocity(SPEED, SPEED, SPEED, SPEED)
    passive_wait(1.5)

def update_map_with_obstacle(i, distance, offset, lidar_data):
    current_pos = get_position()
    new_obstacle = False
    if math.isinf(distance) or math.isnan(distance):
        return False  # Skip invalid points
    angle = offset + (i / len(lidar_data)) * (2 * math.pi)
    obs_x = current_pos[0] + distance * math.cos(angle)
    obs_y = current_pos[1] + distance * math.sin(angle)
    gy, gx = world_to_grid([obs_x, obs_y])

    warehouse_map[gy][gx] = 1
    new_obstacle = True
    return new_obstacle

def obstacle_detected(threshold=0.05):
    lidar_data_front = lidarfront.getRangeImage()
    lidar_data_back = lidarback.getRangeImage()
    lidar_data_left = lidarleft.getRangeImage()
    lidar_data_right = lidarright.getRangeImage()
    n = len(lidar_data_front)
    if region_avg(0, n, lidarfront) < 0.035:
        for i, distance in enumerate(lidar_data_front):
            offset = math.pi
            update_map_with_obstacle(i, distance, offset, lidar_data_front)
        try_evasive_maneuver_forward(lidarfront)
        return True
    n = len(lidar_data_back)
    if region_avg(0, n, lidarback) < 0.035:
        for i, distance in enumerate(lidar_data_back):
            offset = 0.0
            update_map_with_obstacle(i, distance, offset, lidar_data_back)
        try_evasive_maneuver_backward(lidarback)
        return True
    n = len(lidar_data_left)
    if region_avg(0, n, lidarleft) < threshold:
        for i, distance in enumerate(lidar_data_left):
            offset = math.pi / 2
            update_map_with_obstacle(i, distance, offset, lidar_data_left)
        try_evasive_maneuver_strafe_left(lidarback)
        return True 
    n = len(lidar_data_right)
    if region_avg(0, n, lidarright) < threshold:
        for i, distance in enumerate(lidar_data_right):
            offset = 3*math.pi / 2
            update_map_with_obstacle(i, distance, offset, lidar_data_right)
        try_evasive_maneuver_strafe_right(lidarright)
        return True
    return False

def go_to_target(target, tolerance=0.01):
    while robot.step(TIME_STEP) != -1:
        if scheduler.is_interrupted():
            # print("Interrupted", target)
            set_wheel_velocity(0, 0, 0, 0)
            return False
    
        current = get_position()
        theta = get_orientation()
        
        dx = target[0] - current[0]
        dy = target[1] - current[1]
        distance = math.hypot(dx, dy)
        angle = math.atan2(dy, dx)
        draw_minimap()
        
        if distance < tolerance:
            set_wheel_velocity(0, 0, 0, 0)
            # print("Arrived at the destination：", target)
            return True
        elif obstacle_detected():
            return False
            
        angle_diff = (angle + math.pi) % (2 * math.pi) - math.pi
        deg = math.degrees(angle_diff)
        
        # print("----- Robot Status -----")
        # print(f"Current Position: {current}")
        # print(f"Target Position : {target}")
        # print(f"Distance to Target: {distance:.4f}")
        # print(f"Global angle to target: {deg:.2f}°")

        # 正規化角度到 0–360°
        angle_deg = (math.degrees(angle_diff) + 360) % 360
        
        for limit, vx_unit, vy_unit in direction_table:
            if angle_deg <= limit:
                vx_local = vx_unit * SPEED
                vy_local = vy_unit * SPEED
                break
            else:
                vx_local, vy_local = 0, SPEED
        
        # 麥克納姆輪速度分配
        omega = 0
        w1 = vy_local + vx_local - omega
        w2 = vy_local - vx_local + omega
        w3 = vy_local - vx_local - omega
        w4 = vy_local + vx_local + omega

        set_wheel_velocity(w1, w2, w3, w4)

# Wheel setup
wheel_names = ['wheel1', 'wheel2', 'wheel3', 'wheel4']
wheels = {name: robot.getDevice(name) for name in wheel_names}

for wheel in wheels.values():
    wheel.setPosition(float('inf'))
    wheel.setVelocity(0.0)

def set_wheel_velocity(v1, v2, v3, v4):
    wheels['wheel1'].setVelocity(v1)
    wheels['wheel2'].setVelocity(v2)
    wheels['wheel3'].setVelocity(v3)
    wheels['wheel4'].setVelocity(v4)

def pick_and_put_sequence(pick_target_pos=None, put_target_pos=None):
    if pick_up_sequence(pick_target_pos):
        place_on_platform_sequence(put_target_pos)
        # initialize_arm_positions()
        return True
    else:
        return False

def place_item():
    base_position = get_robot_base_position()
    if base_position is None:
        print("無法獲取機器人位置")
        return False

    print("計算放置平台位置...")
    platform_position = [
        base_position[0] - 0.2,  # 後方 0.2m
        base_position[1],        # 保持 y 座標不變
        base_position[2] + 0.06  # 上方 0.06m
    ]
    pick_up_sequence(platform_position)
    place_on_platform_sequence(KUKA_BOX_INITIAL_POSITION["front"])
    initialize_arm_positions()
    scheduler.mark_task_done(success=True, stage="place")
    

last_key = None
current_key = None
control_mode = 1  # 預設為模式1
warehouse_map.fill(0)
initial_MAP()

# Main
while robot.step(TIME_STEP) != -1:
    current = get_position()
    gy, gx = world_to_grid(current)

    if not gui_thread_started:
        threading.Thread(target=launch_gui, args=(scheduler,), daemon=True).start()
        gui_thread_started = True
        
    scheduler.move_func = go_to_path
    scheduler.pick_func = pick_and_put_sequence
    scheduler.place_func = place_item
    scheduler.update()
        
    key = keyboard.getKey()
    if key != -1:
        current_key = key
        print(key)
        if key == ord('K'):  # 添加 K 鍵的處理
            compare_kuka_positions()
        elif key == ord('O'):
            world_positions = get_arm_world_positions()
            print_arm_positions(world_positions)
        elif key == ord('P'):  # 使用 P 鍵開始夾取任務
            print("開始夾取任務")
            pick_and_put_sequence()
        elif key == ord(' '):  # Reset
            initialize_arm_positions()
        elif key == ord('G'):
            gripper_grip()
        elif key == ord('R'):
            gripper_release()
        elif key == ord('E'):  # 緊急停止按鈕
            emergency_stop()
        # 選擇控制模式
        elif key == ord('1'):
            control_mode = 1
            print("模式1: 控制底部關節 - arm1(左右) 和 arm2(上下)")
        elif key == ord('2'):
            control_mode = 2
            print("模式2: 控制中部關節 - arm3(上下)")
        elif key == ord('3'):
            control_mode = 3
            print("模式3: 控制末端關節 - arm4(上下) 和 arm5(左右)")
        # 根據不同模式控制手臂
        elif key == Keyboard.UP:
            if control_mode == 1:
                arm_set_position('arm2', arm_positions['arm2'] + ARM_STEP)
            elif control_mode == 2:
                arm_set_position('arm3', arm_positions['arm3'] + ARM_STEP)
            elif control_mode == 3:
                arm_set_position('arm4', arm_positions['arm4'] + ARM_STEP)
        elif key == Keyboard.DOWN:
            if control_mode == 1:
                arm_set_position('arm2', arm_positions['arm2'] - ARM_STEP)
            elif control_mode == 2:
                arm_set_position('arm3', arm_positions['arm3'] - ARM_STEP)
            elif control_mode == 3:
                arm_set_position('arm4', arm_positions['arm4'] - ARM_STEP)
        elif key == Keyboard.LEFT:
            if control_mode == 1:
                arm_set_position('arm1', arm_positions['arm1'] + ARM_STEP)
            elif control_mode == 3:
                arm_set_position('arm5', arm_positions['arm5'] + ARM_STEP)
        elif key == Keyboard.RIGHT:
            if control_mode == 1:
                arm_set_position('arm1', arm_positions['arm1'] - ARM_STEP)
            elif control_mode == 3:
                arm_set_position('arm5', arm_positions['arm5'] - ARM_STEP)
        elif key == ord('N'):
            print("Start moving to Target：", ORIGIN)
        elif key == ord('M'):
            print(warehouse_map)
    else:
        # 當放開方向鍵時停止對應關節的移動
        if current_key in [Keyboard.UP, Keyboard.DOWN, Keyboard.LEFT, Keyboard.RIGHT]:
            if control_mode == 1:
                if current_key in [Keyboard.LEFT, Keyboard.RIGHT]:
                    arm_stop('arm1')
                if current_key in [Keyboard.UP, Keyboard.DOWN]:
                    arm_stop('arm2')
            elif control_mode == 2:
                arm_stop('arm3')
            elif control_mode == 3:
                if current_key in [Keyboard.LEFT, Keyboard.RIGHT]:
                    arm_stop('arm5')
                if current_key in [Keyboard.UP, Keyboard.DOWN]:
                    arm_stop('arm4')
        current_key = None

    last_key = key