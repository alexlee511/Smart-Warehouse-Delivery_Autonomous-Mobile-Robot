"""my_controller controller."""

from controller import Robot, Keyboard
import math

# Constants
TIME_STEP = 32
ARM_VELOCITY = 0.3
GRIPPER_VELOCITY = 0.03
ARM_STEP = 0.05  # 每次移動的步進值

# Initialize robot and keyboard
robot = Robot()
keyboard = Keyboard()
keyboard.enable(TIME_STEP)

# List all available devices
print("Available devices:")
for i in range(robot.getNumberOfDevices()):
    device = robot.getDeviceByIndex(i)
    print(f"- {device.getName()} ({device.getNodeType()})")

# Arm setup
arm_names = [f'arm{i}' for i in range(1, 6)]
arm_motors = {name: robot.getDevice(name) for name in arm_names}
arm_sensors = {name: robot.getDevice(f'{name}sensor') for name in arm_names}
arm_positions = {name: 0.0 for name in arm_names}

# Enable position sensors
for sensor in arm_sensors.values():
    sensor.enable(TIME_STEP)

for motor in arm_motors.values():
    motor.setVelocity(ARM_VELOCITY)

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
def clamp(value, min_value=0.0, max_value=0.045):
    return max(min_value, min(max_value, value))

gripper_left = robot.getDevice('finger::left')
gripper_right = robot.getDevice('finger::right')

gripper_left.setVelocity(GRIPPER_VELOCITY)
gripper_right.setVelocity(GRIPPER_VELOCITY)

def gripper_grip():
    gripper_left.setPosition(clamp(0.010))
    gripper_right.setPosition(clamp(0.010))

def gripper_release():
    gripper_left.setPosition(clamp(0.045))
    gripper_right.setPosition(clamp(0.045))

# Helper function for passive waiting
def passive_wait(seconds):
    start_time = robot.getTime()
    while robot.getTime() < start_time + seconds:
        if robot.step(TIME_STEP) == -1:
            break

# Print control instructions
print("\nControl commands:\n"
      " W/S:           Move arm up/down\n"
      " A/D:           Rotate arm left/right\n"
      " G:             Grip\n"
      " R:             Release\n"
      " Space:         Reset arm position\n")

# Main loop
last_key = None
current_key = None
while robot.step(TIME_STEP) != -1:
    key = keyboard.getKey()
    
    # 處理按鍵按下和持續按住的狀態
    if key != -1:
        current_key = key
        if key == ord(' '):  # Reset
            arm_reset()
        elif key == ord('G'):
            gripper_grip()
        elif key == ord('R'):
            gripper_release()
        elif key == ord('W'):
            arm_set_position('arm2', arm_positions['arm2'] + ARM_STEP)
        elif key == ord('S'):
            arm_set_position('arm2', arm_positions['arm2'] - ARM_STEP)
        elif key == ord('A'):
            arm_set_position('arm3', arm_positions['arm3'] - ARM_STEP)
        elif key == ord('D'):
            arm_set_position('arm3', arm_positions['arm3'] + ARM_STEP)
    else:
        # 當沒有按鍵被按下時，立即停止所有手臂運動
        if current_key in [ord('W'), ord('S')]:
            arm_stop('arm2')
        if current_key in [ord('A'), ord('D')]:
            arm_stop('arm3')
        current_key = None

    last_key = key

# Enter here exit cleanup code.
