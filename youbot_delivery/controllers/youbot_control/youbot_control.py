from controller import Robot, Keyboard
import math

# Constants
TIME_STEP = 32
SPEED = 10.0
FAST_SPEED = 13.0
ARM_VELOCITY = 0.3
GRIPPER_VELOCITY = 0.03

# Initialize robot and keyboard
robot = Robot()
keyboard = Keyboard()
keyboard.enable(TIME_STEP)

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
arm_positions = {name: 0.0 for name in arm_names}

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

# Gripper setup
def clamp(value, min_value=0.0, max_value=0.045):
    return max(min_value, min(max_value, value))

gripper_left = robot.getDevice('finger::left')
gripper_right = robot.getDevice('finger::right')

gripper_left.setVelocity(GRIPPER_VELOCITY)
gripper_right.setVelocity(GRIPPER_VELOCITY)

def gripper_grip():
    gripper_left.setPosition(clamp(0.025))
    gripper_right.setPosition(clamp(0.025))

def gripper_release():
    gripper_left.setPosition(clamp(0.0))
    gripper_right.setPosition(clamp(0.0))

# Helper function for passive waiting
def passive_wait(seconds):
    start_time = robot.getTime()
    while robot.getTime() < start_time + seconds:
        if robot.step(TIME_STEP) == -1:
            break

# Automatic behavior sequence
def automatic_behavior():
    passive_wait(2.0)
    gripper_release()
    arm_set_position('arm2', 0.3)
    passive_wait(4.0)
    gripper_grip()
    passive_wait(1.0)
    arm_set_position('arm2', 0.1)
    passive_wait(3.0)
    gripper_release()
    passive_wait(1.0)
    arm_reset()
    set_wheel_velocity(-SPEED, SPEED, -SPEED, SPEED)
    passive_wait(5.0)
    gripper_grip()
    set_wheel_velocity(0, 0, 0, 0)
    passive_wait(1.0)
    set_wheel_velocity(-SPEED, SPEED, SPEED, -SPEED)
    passive_wait(1.0)
    set_wheel_velocity(0, 0, 0, 0)
    gripper_release()
    arm_set_position('arm2', 0.1)
    passive_wait(3.0)
    gripper_grip()
    passive_wait(1.0)
    arm_set_position('arm2', 0.0)
    passive_wait(2.0)
    arm_set_position('arm2', 0.3)
    arm_set_position('arm3', 0.3)
    passive_wait(4.0)
    arm_set_position('arm2', 0.0)
    passive_wait(2.0)
    gripper_release()
    passive_wait(1.0)
    arm_set_position('arm2', 0.3)
    passive_wait(2.0)
    arm_set_position('arm2', 0.0)
    passive_wait(2.0)
    arm_reset()
    gripper_grip()
    passive_wait(2.0)

# Keyboard control mapping
print("\nControl commands:\n"
      " Arrows:         Move the robot\n"
      " Page Up/Down:   Rotate the robot\n"
      " +/-:            (Un)grip\n"
      " Shift + arrows: Handle the arm\n"
      " Space:          Reset\n")

args = robot.getCustomData()
if args == "demo":
    automatic_behavior()

current_velocity = [0, 0, 0, 0]
last_key = None

while robot.step(TIME_STEP) != -1:
    key = keyboard.getKey()
    if key != -1 and key != last_key:
        if key == Keyboard.UP:
            current_velocity = [SPEED, SPEED, SPEED, SPEED]
        elif key == Keyboard.DOWN:
            current_velocity = [-SPEED, -SPEED, -SPEED, -SPEED]
        elif key == Keyboard.RIGHT:
            current_velocity = [-FAST_SPEED, FAST_SPEED, FAST_SPEED, -FAST_SPEED]
        elif key == Keyboard.LEFT:
            current_velocity = [FAST_SPEED, -FAST_SPEED, -FAST_SPEED, FAST_SPEED]
        elif key == ord(' '):  # Reset
            current_velocity = [0, 0, 0, 0]
            arm_reset()
        elif key in (ord('+'), 388, 65585):
            gripper_grip()
        elif key in (ord('-'), 390):
            gripper_release()
        elif key == ord('W'):
            arm_set_position('arm2', arm_positions['arm2'] + 0.05)
        elif key == ord('S'):
            arm_set_position('arm2', arm_positions['arm2'] - 0.05)
        elif key == ord('A'):
            arm_set_position('arm3', arm_positions['arm3'] - 0.05)
        elif key == ord('D'):
            arm_set_position('arm3', arm_positions['arm3'] + 0.05)

        set_wheel_velocity(*current_velocity)
    else:
        set_wheel_velocity(*current_velocity)

    last_key = key