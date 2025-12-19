from controller import Robot, Keyboard, GPS
from task_manager import Task ,TaskScheduler, launch_gui
import numpy as np
import heapq
import math

# Constants
TIME_STEP = 32
SPEED = 10.0
FAST_SPEED = 5.0
ARM_VELOCITY = 0.3
GRIPPER_VELOCITY = 0.03
ARM_STEP = 0.05  # 每次移動的步進值

# Grid settings
GRID_RESOLUTION = 0.5  # 每格 0.25m
MAP_WIDTH = int(10.0 / GRID_RESOLUTION)  # 從 -5 到 +5
MAP_HEIGHT = int(10.0 / GRID_RESOLUTION)

# Set Target point 
SHELF_A = [-3.5, 2.0]
SHELF_B = [-3.5, 0.5]
SHELF_C = [-3.5, -2.0]
ORIGIN = [0.0 ,0.0]
TARGET = SHELF_A  # Shelf_B

# Initialize robot and keyboard
robot = Robot()
keyboard = Keyboard()
keyboard.enable(TIME_STEP)

# GPS
gps = robot.getDevice('gps')
gps.enable(TIME_STEP)

# LiDAR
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

# Compass
compass = robot.getDevice("compass")
compass.enable(TIME_STEP)

# Display minimap
display = robot.getDevice("minimap")
display_width = display.getWidth()
display_height = display.getHeight()
cell_size = min(display_width, display_height) // MAP_WIDTH

# Task Scheduler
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

# Get Position
def get_position():
    pos = gps.getValues()
    return [pos[0], pos[1]]

# Get Orientaion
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
    print(f"[AVOID FORWARD] Lidar distances → LEFT: {left:.2f} | RIGHT: {right:.2f}")
    # Obstacle ahead — decide strafe direction
    if right >= left:
        print("[AVOID FORWARD] Avoiding...")
        # For omni-wheels: strafe right
        set_wheel_velocity(-SPEED, SPEED, SPEED, -SPEED)
    else:
        print("[AVOID FORWARD] Avoiding...")
        set_wheel_velocity(SPEED, -SPEED, -SPEED, SPEED)
    passive_wait(1.1)

        
def try_evasive_maneuver_backward(lidar,threshold=0.04):
    lidar_data = lidar.getRangeImage()
    n = len(lidar_data)
    left = region_avg(0, n // 2, lidar)
    right = region_avg(n // 2, n, lidar)
    print(f"[AVOID BACKWARD] Lidar distances → LEFT: {left:.2f} | RIGHT: {right:.2f}")
    # Obstacle ahead — decide strafe direction
    if right < left:
        print("[AVOID BACKWARD] Avoiding...")
        # For omni-wheels: strafe right
        set_wheel_velocity(-SPEED, SPEED, SPEED, -SPEED)
    else:
        print("[AVOID BACKWARD] Avoiding...")
        set_wheel_velocity(SPEED, -SPEED, -SPEED, SPEED)
    passive_wait(1.1)

def try_evasive_maneuver_strafe_right(lidar,threshold=0.04):
    lidar_data = lidar.getRangeImage()
    n = len(lidar_data)
    left = region_avg(0, n // 2, lidar)
    right = region_avg(n // 2, n, lidar)

    print(f"[AVOID RIGHT] Lidar distances → LEFT: {left:.2f} | RIGHT: {right:.2f}")
    # Obstacle ahead — decide strafe direction
    if right > left:
        print("[AVOID RIGHT] Avoiding...")
        # For omni-wheels: strafe right
        set_wheel_velocity(SPEED, SPEED, SPEED, SPEED)
    else:
        print("[AVOID RIGHT] Avoiding...")
        set_wheel_velocity(-SPEED, -SPEED, -SPEED, -SPEED)
    passive_wait(1.5)
        
def try_evasive_maneuver_strafe_left(lidar,threshold=0.05):
    lidar_data = lidar.getRangeImage()
    n = len(lidar_data)
    left = region_avg(0, n // 2, lidar)
    right = region_avg(n // 2, n, lidar)

    print(f"[AVOID LEFT] Lidar distances → LEFT: {left:.2f} | RIGHT: {right:.2f}")
    # Obstacle ahead — decide strafe direction
    if right > left:
        print("[AVOID LEFT]Avoiding...")
        # For omni-wheels: strafe right
        set_wheel_velocity(-SPEED, -SPEED, -SPEED, -SPEED)
    else:
        print("[AVOID LEFT] Avoiding...")
        set_wheel_velocity(SPEED, SPEED, SPEED, SPEED)
    passive_wait(1.5)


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

def go_to_target(target, tolerance=0.05):
    while robot.step(TIME_STEP) != -1:
        if scheduler.is_interrupted():
            print("Interrupted", target)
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
            print("Arrived at the destination：", target)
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

def arm_reset():
    global arm_positions
    for name in arm_positions:
        arm_positions[name] = 0.0
        arm_motors[name].setPosition(arm_positions[name])

def arm_set_position(name, value):
    if name in arm_motors:
        arm_positions[name] = value
        arm_motors[name].setPosition(value)

def arm_stop(name):
    if name in arm_motors:
        # 獲取當前位置並設置為目標位置，這樣可以立即停止運動
        current_pos = arm_sensors[name].getValue()
        arm_positions[name] = current_pos
        arm_motors[name].setPosition(current_pos)
     
# Gripper setup
gripper_left = robot.getDevice('finger::left')
gripper_right = robot.getDevice('finger::right')

gripper_left.setVelocity(GRIPPER_VELOCITY)
gripper_right.setVelocity(GRIPPER_VELOCITY)

def clamp(value, min_value=0.0, max_value=0.025):
    return max(min_value, min(max_value, value))
    
def gripper_grip():
    gripper_left.setPosition(0.025)
    gripper_right.setPosition(0.025)

def gripper_release():
    gripper_left.setPosition(0.0)
    gripper_right.setPosition(0.0)

# Helper function for passive waiting
def passive_wait(seconds):
    start_time = robot.getTime()
    while robot.getTime() < start_time + seconds:
        if robot.step(TIME_STEP) == -1:
            break

# MAP
def world_to_grid(pos):
    gx = round((pos[0] + 5.0) / GRID_RESOLUTION)
    gy = round((pos[1] + 5.0) / GRID_RESOLUTION)
    return (gy, gx)

def grid_to_world(grid_pos):
    x = -5.0 + grid_pos[1] * GRID_RESOLUTION
    y = -5.0 + grid_pos[0] * GRID_RESOLUTION
    return [x, y]
    
warehouse_map = np.zeros((MAP_HEIGHT, MAP_WIDTH), dtype=int)
shelf_positions = [
    [-3.5, 2.5],
    [-3.5, 0.0],
    [-3.5, -2.5],
]
platform = [0.6, 0.0]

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
           
def go_to_path(target_world, mark_done=True, is_internal=False):
    # Special case：如果目標是 [0, 0]，先走 [-0.5, 0]
    if target_world == [0.0, 0.0] and not is_internal:
        print("Special case: first go to [-0.5, 0.0]")
        go_to_path([-0.5, 0.0], mark_done=False, is_internal=True)
        go_to_path([0.0, 0.0], mark_done=True, is_internal=True)
        return

    start_world = get_position()
    start_grid = world_to_grid(start_world)
    goal_grid = world_to_grid(target_world)

    print(f"Start grid: {start_grid}, Goal grid: {goal_grid}")
    path = astar(warehouse_map, start_grid, goal_grid)
    if not path:
        print("Can't find path.")
        if mark_done:
            scheduler.mark_task_done(success=False)
        return

    print("PATH：", path)

    for node in path:
        if scheduler.is_interrupted():
            print("Task Interrupted")
            set_wheel_velocity(0, 0, 0, 0)
            return
            
        target_point = grid_to_world(node)
        print(f"Grid {node} → World {target_point}")
        move = go_to_target(target_point)
        if not move:
            print("Interrupted. Stopping old path.")
            go_to_path(target_world, mark_done=mark_done)
            warehouse_map.fill(0)
            initial_MAP()
            draw_minimap()
            return 
    set_wheel_velocity(0, 0, 0, 0)
    
    if mark_done:
        scheduler.mark_task_done(success=True, stage="move")
       
# Keyboard control mapping
print("\nControl commands:\n"
      " Arrows:         Move the robot\n"
      " Page Up/Down:   Rotate the robot\n"
      " +/-:            (Un)grip\n"
      " Shift + arrows: Handle the arm\n"
      " Space:          Reset\n")

last_key = None
current_key = None
warehouse_map.fill(0)
initial_MAP()

while robot.step(TIME_STEP) != -1:
    current = get_position()
    gy, gx = world_to_grid(current)
    key = keyboard.getKey()

    scheduler.move_func = go_to_path
    launch_gui(scheduler)
    
    # 處理按鍵按下和持續按住的狀態
    if key != -1:
        current_key = key
        if key == ord(' '):  # Reset
            arm_reset()
        elif key in (ord('+'), 388, 65585):
            gripper_grip()
        elif key in (ord('-'), 390):
            gripper_release()
        elif key == ord('W'):
            arm_set_position('arm2', arm_positions['arm2'] + ARM_STEP)
        elif key == ord('S'):
            arm_set_position('arm2', arm_positions['arm2'] - ARM_STEP)
        elif key == ord('A'):
            arm_set_position('arm3', arm_positions['arm3'] - ARM_STEP)
        elif key == ord('D'):
            arm_set_position('arm3', arm_positions['arm3'] + ARM_STEP)
        elif key == ord('1'):
            print("Start moving to Target：", SHELF_A)
            go_to_path(SHELF_A)
        elif key == ord('2'):
            print("Start moving to Target：", SHELF_B)
            go_to_path(SHELF_B)
        elif key == ord('3'):
            print("Start moving to Target：", SHELF_C)
            TARGET = (SHELF_C)
            go_to_path(SHELF_C)
        elif key == ord('N'):
            print("Start moving to Target：", ORIGIN)
            go_to_path(ORIGIN)
            # go_to_target(ORIGIN)
        elif key == ord('M'):
            print(current)
            print(gy, gx)
        elif key == ord('P'):
            world = get_position()
            print(f"World {world}");
    else:
        # 當沒有按鍵被按下時，立即停止所有手臂運動
        if current_key in [ord('W'), ord('S')]:
            arm_stop('arm2')
        if current_key in [ord('A'), ord('D')]:
            arm_stop('arm3')
        current_key = None

    last_key = key