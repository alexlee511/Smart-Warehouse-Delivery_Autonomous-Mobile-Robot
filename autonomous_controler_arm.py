from controller import Robot, Keyboard, GPS, Camera, DistanceSensor, Supervisor
import numpy as np
import math
import time
import heapq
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

# Robot and KUKA box initial positions and orientations
ROBOT_INITIAL_POSITION = [-0.1, 0.0, 0.1]  # [x, y, z]
ROBOT_INITIAL_ROTATION = [0, 0, 1, 0]      # [x, y, z, angle]

KUKA_BOX_INITIAL_POSITION = [0.4, 0.0, 0.412]  # [x, y, z]
KUKA_BOX_INITIAL_ROTATION = [0, 0, 1, 0]       # [x, y, z, angle]

# 在文件開頭添加 KUKA box 的實際大小常數
KUKA_BOX_SIZE = {
    'width': 0.025,    # 寬度（米）
    'height': 0.025,   # 高度（米）
    'depth': 0.025     # 深度（米）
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

# Set Target point 
SHELF_A = [-2.5, 2.0]
SHELF_B = [-2.5, 0.5]
SHELF_C = [-2.5, -2.0]
ORIGIN = [0.0, 0.0]
TARGET = SHELF_A  # Shelf_B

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
    
# Initialize robot and keyboard
robot = Supervisor()  # 使用 Supervisor 控制器
keyboard = Keyboard()
keyboard.enable(TIME_STEP)

gripper_left = robot.getDevice('finger::left')
gripper_right = robot.getDevice('finger::right')

gripper_left.setVelocity(GRIPPER_VELOCITY)
gripper_right.setVelocity(GRIPPER_VELOCITY)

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
    

# Camera setup
camera = robot.getDevice('camera')
camera.enable(TIME_STEP)
camera_width = camera.getWidth()
camera_height = camera.getHeight()
print(f"Camera resolution: {camera_width}x{camera_height}")

# 相機參數
camera_params = {
    'translation': None,
    'rotation': None,
    'fov': None,
    'near': None,
    'far': None,
    'world_position': None,
    'rot_matrix': None,   # ✅ 使用矩陣代替 world_rotation
    'fov_half': None,
    'view_width': None,
    'view_height': None
}

camera_node = robot.getFromDef("cam_up")
robot_node = robot.getSelf()

if camera_node and robot_node:
    # 1. 擷取相對旋轉 (axis-angle)
    camera_params['translation'] = camera_node.getField("translation").getSFVec3f()
    camera_params['rotation'] = camera_node.getField("rotation").getSFRotation()
    camera_params['fov'] = camera_node.getField("fieldOfView").getSFFloat()
    camera_params['near'] = camera_node.getField("near").getSFFloat()
    camera_params['far'] = camera_node.getField("far").getSFFloat()
    camera_params['fov_half'] = camera_params['fov'] / 2

    # 2. 擷取 robot 的世界旋轉與位置
    robot_rotation = np.array(robot_node.getOrientation()).reshape(3, 3)
    robot_position = np.array(robot_node.getPosition())

    # 3. 將相對的 axis-angle rotation 轉為矩陣
    axis = np.array(camera_params['rotation'][:3])
    angle = camera_params['rotation'][3]
    camera_local_rotation = axis_angle_to_matrix(axis, angle)

    # 4. 得到世界旋轉矩陣：R_world = R_robot × R_camera
    rot_matrix = robot_rotation @ camera_local_rotation
    camera_params['rot_matrix'] = rot_matrix

    # 5. 得到世界位置：world_pos = base_pos + R_robot × local_offset
    local_offset = np.array(camera_params['translation'])
    world_position = robot_position + robot_rotation @ local_offset
    camera_params['world_position'] = world_position

    # 6. 計算視野尺寸（例如距離1m處的觀察範圍）
    view_distance = 1.0
    camera_params['view_width'] = 2 * view_distance * math.tan(camera_params['fov_half'])
    camera_params['view_height'] = camera_params['view_width'] * (camera_height / camera_width)
else:
    print("ERROR: 找不到 camera_node 或 robot_node")




def initialize_arm_positions():
    """初始化手臂位置到預設角度"""
    print("\n初始化手臂位置...")
    for name in arm_names:
        if name in ARM_ANGLE_ERRORS:
            target_angle = ARM_ANGLE_ERRORS[name]
            print(f"設置 {name} 到 {math.degrees(target_angle):.1f} 度")
            arm_motors[name].setPosition(target_angle)
        else:
            print(f"設置 {name} 到 0 度")
            arm_motors[name].setPosition(0.0)
        passive_wait(1.0)  # 等待手臂移動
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

def initialize_kuka_position():
    """初始化 KUKA box 的位置到指定座標
    
    Returns:
        bool: 是否成功初始化
    """
    print("\n初始化 KUKA box 位置...")
    kuka_node = robot.getFromDef("KUKA_BOX")
    
    if kuka_node is None:
        print("找不到 KUKA box 節點")
        return False
    
    # 設置位置
    translationField = kuka_node.getField("translation")
    translationField.setSFVec3f(KUKA_BOX_INITIAL_POSITION)
    
    # 設置方向
    rotationField = kuka_node.getField("rotation")
    rotationField.setSFRotation(KUKA_BOX_INITIAL_ROTATION)
    
    print("KUKA box 位置初始化完成")
    print(f"位置: [{KUKA_BOX_INITIAL_POSITION[0]:.3f}, {KUKA_BOX_INITIAL_POSITION[1]:.3f}, {KUKA_BOX_INITIAL_POSITION[2]:.3f}]")
    print(f"角度: [{KUKA_BOX_INITIAL_ROTATION[0]:.3f}, {KUKA_BOX_INITIAL_ROTATION[1]:.3f}, {KUKA_BOX_INITIAL_ROTATION[2]:.3f}, {KUKA_BOX_INITIAL_ROTATION[3]:.3f}]")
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


def gripper_grip():
    gripper_left.setPosition(-0.025)
    gripper_right.setPosition(-0.025)

def gripper_release():
    gripper_left.setPosition(0.0)
    gripper_right.setPosition(0.0)    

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
    kuka_node = robot.getFromDef("KUKA_BOX")  # 請確保在 Webots 中設置了正確的 DEF 名稱
    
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


# List all available devices
# print("\nAvailable devices:")
# for i in range(robot.getNumberOfDevices()):
#     device = robot.getDeviceByIndex(i)
#     print(f"- {device.getName()} ({device.getNodeType()})")

# Distance sensors setup



def get_oriented_offset(direction='horizontal'):
    """計算考慮機器人方向後的偏移向量
    
    Args:
        direction (str): 夾取方向，可選值：
            - 'horizontal': 水平夾取（X軸方向）
            - 'vertical_down': 垂直向下夾取（-Z軸方向）
            - 'vertical_up': 垂直向上夾取（Z軸方向）
    
    Returns:
        numpy.ndarray: 考慮機器人方向後的合併偏移向量
    """
    # 獲取機器人基座位置和方向
    robot_node = robot.getSelf()
    if robot_node is None:
        print("無法獲取機器人節點")
        return None
    
    # 獲取機器人的方向矩陣
    orientation = robot_node.getOrientation()
    orientation_matrix = np.array(orientation).reshape(3, 3)
    
    # 合併 arm5 和 gripper 的原始偏移向量
    original_offset = ANCHORS['arm5'] + ANCHORS['gripper']
    
    # 根據方向選擇旋轉矩陣
    if direction == 'horizontal':
        # 將Z軸旋轉到X軸
        rot_matrix = np.array([
            [0, 0, 1],  # 原Z軸變為新X軸
            [0, 1, 0],  # Y軸保持不變
            [-1, 0, 0]  # 原X軸變為新-Z軸
        ])
    elif direction == 'vertical_down':
        # 將Z軸旋轉到-Z軸
        rot_matrix = np.array([
            [1, 0, 0],   # X軸保持不變
            [0, 1, 0],   # Y軸保持不變
            [0, 0, -1]   # Z軸反向
        ])
    elif direction == 'vertical_up':
        # 保持Z軸方向不變
        rot_matrix = np.eye(3)
    else:
        print(f"未知的方向參數: {direction}")
        return None
    
    # 應用旋轉
    rotated_offset = rot_matrix @ original_offset
    
    # 考慮機器人的方向
    final_offset = orientation_matrix @ rotated_offset
    
    return final_offset

def solve_inverse_kinematics(base_pos, target_pos):
    """計算逆運動學
    
    Args:
        base_pos: 基座位置
        target_pos: 目標位置
    
    Returns:
        dict: 各關節角度，如果計算失敗則返回 None
    """
    arm_angles = {}
    base_offset = np.array([0.156, 0.0, 0.0]) + ANCHORS['arm1']
    base_point = np.array(base_pos) + base_offset
    dx, dy = target_pos[0] - base_point[0], target_pos[1] - base_point[1]
    
    # 計算 arm1 的初始角度
    theta1 = math.atan2(dy, dx)
    offset_rot = rotation_matrix(ROTATION_AXES['arm1'], theta1)
    # 檢查 theta1 是否超出 arm1 的極限
    arm1_limits = ARM_JOINT_LIMITS['arm1']
    if theta1 < arm1_limits['min'] or theta1 > arm1_limits['max']:
        print(f"警告: theta1 ({math.degrees(theta1):.1f}度) 超出 arm1 極限 [{math.degrees(arm1_limits['min']):.1f}度, {math.degrees(arm1_limits['max']):.1f}度]")
        # 使用相反角度
        theta1 = (theta1 + math.pi) % (2 * math.pi)
        current_rot = rotation_matrix(ROTATION_AXES['arm1'], theta1)
        reverse = True
        print(f"使用相反角度: {math.degrees(theta1):.1f}度")
    else:
        current_rot = offset_rot
        reverse = False
    arm_angles['arm1'] = theta1 + ARM_ANGLE_ERRORS.get('arm1', 0.0)
    
    

    wrist_offset = get_oriented_offset()
    
    wrist_vector = offset_rot @ wrist_offset   
    
    wrist_target = np.array(target_pos) - wrist_vector
    

    current_pos = base_point + current_rot @ ANCHORS['arm2']
    
    delta = wrist_target - current_pos
    

    local_delta = current_rot.T @ delta
    
    x, z = local_delta[0], local_delta[2]
    r = math.sqrt(x**2 + z**2)
    
    
    L1 = np.linalg.norm(ANCHORS['arm3'])
    L2 = np.linalg.norm(ANCHORS['arm4'])
    print(f"L1: {L1:.3f}, L2: {L2:.3f}")

    # 檢查是否可達
    if r > L1 + L2:
        print(f"錯誤: 目標位置不可達 (r={r:.3f}m > L1+L2={L1+L2:.3f}m)")
        return None

    cos_theta3 = (L1**2 + L2**2 - r**2) / (2 * L1 * L2)
    cos_theta3 = np.clip(cos_theta3, -1.0, 1.0)
    theta3 = math.acos(cos_theta3)
    theta_trianglefor2 = math.acos((L1**2 + r**2 - L2**2) / (2 * L1 * r))
    theta_addfor2 = math.atan2(z, x)
    # print(f"Test theta_addfor2: {theta_addfor2:.3f}, {math.degrees(theta_addfor2):.1f}度")
    if(math.radians(theta_addfor2) < 0):
        theta_addfor2 = theta_addfor2 + 2*math.pi
        theta2 = theta_addfor2 - theta_trianglefor2
    else:
        theta2 = theta_addfor2 + theta_trianglefor2
    # print(f"Final theta_addfor2: {theta_addfor2:.3f}, {math.degrees(theta_addfor2):.1f}度")
    
    angle_2 = math.radians(-90) + theta2

    if(reverse):
        angle_3 = math.radians(180) - theta3
        angle_4 = math.radians(90) - angle_2 - angle_3
    else:
        angle_3 = -(math.radians(180) - theta3)
        angle_4 = math.radians(-90) - angle_2 - angle_3
    print(f"angle_4: {angle_4:.3f}, {math.degrees(angle_4):.1f}度")
    
    arm_angles['arm2'] = angle_2
    arm_angles['arm3'] = angle_3
    arm_angles['arm4'] = angle_4
    
    arm_angles['arm5'] = 0.0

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
    print(f"Arm 2 to Arm 3 to Arm 4 theta3: {theta3:.3f}, {math.degrees(theta3):.1f}度")
    print(f"Arm 4 to Arm 2 to Arm 3 theta_trianglefor2: {theta_trianglefor2:.3f}, {math.degrees(theta_trianglefor2):.1f}度")
    print(f"Horizontal to Arm 2 to Arm 4 theta_addfor2: {theta_addfor2:.3f}, {math.degrees(theta_addfor2):.1f}度")
    print(f"Horizontal to Arm 2 to Arm 3 theta2: {theta2:.3f}, {math.degrees(theta2):.1f}度")

    return arm_angles

def place_on_platform_sequence():
    """執行放置序列"""
    print("\n開始放置序列")
    
    # 1. 獲取 Youbot base 位置
    base_position = get_robot_base_position()
    if base_position is None:
        print("無法獲取機器人位置")
        return False
    
    # 2. 計算放置平台位置
    print("計算放置平台位置...")
    platform_position = [
        base_position[0] - 0.2,  # 後方 0.2m
        base_position[1],        # 保持 y 座標不變
        base_position[2] + 0.06  # 上方 0.06m
    ]
    print(f"放置平台位置: {info(platform_position)}")
    
    # 3. 計算放置時的手臂角度
    print("計算放置時的手臂角度...")
    place_angles = solve_inverse_kinematics(base_position, platform_position)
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
    
    return True
    
def pick_up_sequence():
    """執行夾取序列"""
    print("開始夾取序列")
    
    # 1. 獲取 KUKA box 的實際位置
    actual_position = get_kuka_box_position()
    if actual_position is None:
        print("無法獲取 KUKA box 位置")
        return False
    
    kuka_position, kuka_orientation = actual_position
    
    # 2. 獲取 Youbot base 位置
    base_position = get_robot_base_position()
    if base_position is None:
        print("無法獲取機器人位置")
        return False
    
    # 3. 計算手臂角度
    print("\n計算手臂角度...")
    joint_angles = solve_inverse_kinematics(base_position, kuka_position)
    if joint_angles is None:
        print("無法計算出有效的關節角度")
        # initialize_arm_positions()
        return False
    
    # 4. 移動手臂到目標位置
    print("移動手臂到目標位置...")
    for joint_name, angle in joint_angles.items():
        print(f"移動 {joint_name} 到 {math.degrees(angle):.1f}度")
        arm_set_position(joint_name, angle)
        passive_wait(0.5)
    
    # 5. 持續監控 gripper 位置直到達到目標或超時
    print("\n監控 gripper 位置...")
    start_time = robot.getTime()
    timeout = 10.0  # 10 秒超時
    min_distance = float('inf')
    
    while robot.getTime() - start_time < timeout:
        world_positions = get_arm_world_positions()
        gripper_pos = world_positions['gripper']
        distance = np.linalg.norm(np.array(kuka_position) - np.array(gripper_pos))
        
        # 更新最小距離
        min_distance = min(min_distance, distance)
        
        print(f"Gripper 到目標距離: {distance:.3f}m")
        
        if distance < 0.1:  # 10cm 以內
            print("達到目標距離，等待 2 秒後夾取...")
            passive_wait(2.0)
            print("夾取物體...")
            gripper_grip()
            passive_wait(1.0)
            print("夾取完成")
            break
        
        # 如果距離開始變大，可能表示已經錯過最佳位置
        if distance > min_distance * 1.5:  # 距離增加超過 50%
            print("警告：Gripper 正在遠離目標")
            return False
            
        passive_wait(0.5)  # 每 0.5 秒檢查一次
    
    if min_distance >= 0.1:
        print(f"\n夾取失敗：")
        print(f"最小距離: {min_distance:.3f}m")
        print(f"超時時間: {timeout:.1f}秒")
        return False

    # 6. 執行放置序列
    return True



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



def calculate_distance_from_size(pixel_width, pixel_height, correction_factor=1.0):
    """
    根據物體影像大小估算距離，使用對角線計算並可套用修正係數。
    """
    fov_half = camera_params['fov_half']
    focal_length_px = (camera_width / 2) / math.tan(fov_half)

    # 對角線長度
    pixel_diag = math.sqrt(pixel_width**2 + pixel_height**2)
    real_diag = math.sqrt(KUKA_BOX_SIZE['width']**2 + KUKA_BOX_SIZE['height']**2)

    # 基本距離估算
    distance = (real_diag * focal_length_px) / pixel_diag

    return distance * correction_factor

def get_camera_tilt_auto_axis(camera_params):
    """
    根據 rotation_matrix 自動判斷相機主要朝向（最大分量軸），
    並計算 tilt 角度（仰角），即相機朝向與 XZ 平面的夾角。
    """
    R = camera_params['rot_matrix']
    
    # 取得相機的「前方向量」：rotation_matrix × [1,0,0], [0,1,0], or [0,0,1]
    # 找出哪一個軸被當作「主要朝向」（轉出來最大分量）
    axes = {
        'x': R @ np.array([1, 0, 0]),
        'y': R @ np.array([0, 1, 0]),
        'z': R @ np.array([0, 0, 1]),
    }

    # 根據 X、Y、Z 軸的投影長度，找最接近前方的向量（最大 absolute X 分量）
    max_axis = max(axes.items(), key=lambda kv: abs(kv[1][0]))[0]
    forward_world = axes[max_axis]
    forward_world = forward_world / np.linalg.norm(forward_world)

    # 使用 Y 分量對 XZ 平面計算 tilt
    horizontal_length = math.sqrt(forward_world[0]**2 + forward_world[2]**2)
    tilt_angle = math.atan2(forward_world[1], horizontal_length)

    print(f"[AUTO] 相機主要朝向為 {max_axis}-axis")
    print(f"[AUTO] Camera tilt: {math.degrees(tilt_angle):.2f}°")

    return tilt_angle

def detect_kuka_box():
    """使用相機偵測 KUKA box（灰色物體）並計算其實際位置"""
    if camera_params['world_position'] is None or camera_params['fov_half'] is None:
        print("Error: Camera parameters not initialized")
        return None

    image = camera.getImage()
    image_array = np.frombuffer(image, dtype=np.uint8).reshape((camera_height, camera_width, 4))

    # 建立灰色遮罩（收緊條件以排除背景）
    gray_mask = (
        (abs(image_array[:, :, 0] - image_array[:, :, 1]) < 10) &
        (abs(image_array[:, :, 1] - image_array[:, :, 2]) < 10) &
        (image_array[:, :, 0] > 130) & (image_array[:, :, 0] < 170)
    )

    # 將遮罩轉為 uint8 格式以便 OpenCV 使用
    gray_mask_uint8 = gray_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(gray_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # 取得最大輪廓
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        center_x = x + w // 2
        center_y = y + h // 2
        pixel_width = w
        pixel_height = h

        # 顯示圖像（加上框與標註）
        image_bgr = cv2.cvtColor(image_array[:, :, :3], cv2.COLOR_RGB2BGR).copy()
        cv2.rectangle(image_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(image_bgr, (center_x, center_y), 5, (0, 0, 255), -1)
        cv2.putText(image_bgr, f"{pixel_width}x{pixel_height}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.namedWindow("KUKA Box Detection", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("KUKA Box Detection", 800, 600)
        cv2.imshow("KUKA Box Detection", image_bgr)
        cv2.waitKey(1)

        # 計算相對位置（-1 到 1 範圍）
        relative_x = (center_x - camera_width / 2) / (camera_width / 2)
        relative_y = (center_y - camera_height / 2) / (camera_height / 2)

        # 根據輪廓 bounding box 大小估算距離（建議 correction_factor 根據實驗微調）
        estimated_distance = calculate_distance_from_size(pixel_width, pixel_height, correction_factor=1.0)

        # 使用中心點與距離推估世界座標
        kuka_position = calculate_kuka_position_with_matrix(
            image_x=center_x,
            image_y=center_y,
            distance=estimated_distance,
            camera_width=camera_width,
            camera_height=camera_height,
            camera_params=camera_params
        )

        if kuka_position is None:
            return None

        # 計算 tilt 與水平距離
        camera_tilt = get_camera_tilt_auto_axis(camera_params)
        horizontal_distance = estimated_distance * math.cos(camera_tilt)

        # 印出資訊
        print(f"\n偵測到 KUKA box:")
        print(f"相機視野中的相對位置: ({relative_x:.2f}, {relative_y:.2f})")
        print(f"相機世界座標: {info(camera_params['world_position'])}")
        print(f"相機傾斜角度: {math.degrees(camera_tilt):.2f}度")
        print(f"KUKA box 預測世界座標: {info(kuka_position)}")
        print(f"估算距離: {estimated_distance:.2f}m")
        print(f"水平距離: {horizontal_distance:.2f}m")
        print(f"物體像素大小: {pixel_width}x{pixel_height}")

        return kuka_position, estimated_distance

    print("未偵測到 KUKA box")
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
    
    # 4. 獲取 KUKA box 的實際大小
    kuka_node = robot.getFromDef("KUKA_BOX")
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
            print("\n已更新 KUKA_BOX_SIZE 常數")
    
    print("\n=== 比較完成 ===")

# MAP
warehouse_map = np.zeros((20, 20), dtype=int)
shelf_positions = [
    [-2.5, 2.5],
    [-2.5, 0.0],
    [-2.5, -2.5],
]

# 在主循環開始前調用初始化函數
print("\n=== 機器人初始化 ===")
initialize_robot_positions()
initialize_arm_positions()
initialize_kuka_position()  # 添加 KUKA box 初始化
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

last_key = None
current_key = None
control_mode = 1  # 預設為模式1
# 修改主循環
while robot.step(TIME_STEP) != -1:
    key = keyboard.getKey()
    
    if key != -1:
        current_key = key
        if key == ord('K'):  # 添加 K 鍵的處理
            compare_kuka_positions()
        elif key == ord('O'):
            world_positions = get_arm_world_positions()
            print_arm_positions(world_positions)
        elif key == ord('P'):  # 使用 P 鍵開始夾取任務
            print("開始夾取任務")
            if(pick_up_sequence()):
                place_on_platform_sequence()
                initialize_arm_positions()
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




def world_to_grid(pos):
    gx = int((pos[0] + 5.0) / 0.5)
    gy = int((pos[1] + 5.0) / 0.5)
    return (gy, gx)  # row(y), col(x)

def grid_to_world(grid_pos):
    x = -5.0 + grid_pos[1] * 0.5
    y = -5.0 + grid_pos[0] * 0.5
    return [x, y]
    
def initial_MAP():
    for pos in shelf_positions:
        gy, gx = world_to_grid(pos)
        warehouse_map[gy, gx] = 1
        warehouse_map[gy, gx + 1] = 1
        warehouse_map[gy, gx - 1] = 1
# GPS
gps = robot.getDevice('gps')
gps.enable(TIME_STEP)

# Compass
compass = robot.getDevice("compass")
compass.enable(TIME_STEP)

# Platform position (behind the robot)
PLATFORM_POSITION = [0.0, -0.5]  # 相對於機器人的位置

# Get Position
def get_position():
    pos = gps.getValues()
    return [pos[0], pos[2]]

# Get Orientation
def get_orientation():
    north = compass.getValues()  # return [x, y, z]
    rad = math.atan2(north[0], north[2])
    return rad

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





