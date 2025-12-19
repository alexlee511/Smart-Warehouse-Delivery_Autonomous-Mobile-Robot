from controller import Robot, Keyboard
import math

TIME_STEP = 32
SPEED = 10.0
FASTSPEED = 13.0
ARM_VELOCITY = 0.3

robot = Robot()
keyboard = Keyboard()
keyboard.enable(TIME_STEP)

# print("Available devices:")
# for i in range(robot.getNumberOfDevices()):
    # device = robot.getDeviceByIndex(i)
    # print(f"- {device.getName()} ({device.getNodeType()})")

# 輪子控制
wheel_names = ['wheel1', 'wheel2', 'wheel3', 'wheel4']
wheels = [robot.getDevice(name) for name in wheel_names]
for wheel in wheels:
    wheel.setPosition(float('inf'))
    wheel.setVelocity(0.0)

def set_wheel_velocity(v1, v2, v3, v4):
    wheels[0].setVelocity(v1)
    wheels[1].setVelocity(v2)
    wheels[2].setVelocity(v3)
    wheels[3].setVelocity(v4)

# 手臂控制
arm_names = [f'arm{i}' for i in range(1, 6)]
arm_motors = [robot.getDevice(name) for name in arm_names]
for motor in arm_motors:
    motor.setVelocity(ARM_VELOCITY)

arm_positions = [0.0] * 5

# 夾爪控制 + clamp
def clamp(val, min_val=0.0, max_val=0.045):
    return max(min_val, min(max_val, val))

gripper_left = robot.getDevice('finger::left')
gripper_right = robot.getDevice('finger::right')
gripper_left.setVelocity(0.03)
gripper_right.setVelocity(0.03)

def gripper_grip():
    gripper_left.setPosition(clamp(0.025))
    gripper_right.setPosition(clamp(0.025))

def gripper_release():
    gripper_left.setPosition(clamp(0.045))
    gripper_right.setPosition(clamp(0.045))

def arm_reset():
    global arm_positions
    arm_positions = [0.0] * 5
    for i in range(5):
        arm_motors[i].setPosition(arm_positions[i])

def arm_set_height(val):
    arm_positions[1] = val
    arm_motors[1].setPosition(val)

def arm_set_orientation(val):
    arm_positions[2] = val
    arm_motors[2].setPosition(val)

def passive_wait(sec):
    start_time = robot.getTime()
    while robot.getTime() < start_time + sec:
        if robot.step(TIME_STEP) == -1:
            break

# 模擬的自動行為
def automatic_behavior():
    passive_wait(2.0)
    gripper_release()
    arm_set_height(0.3)
    passive_wait(4.0)
    gripper_grip()
    passive_wait(1.0)
    arm_set_height(0.1)
    passive_wait(3.0)
    gripper_release()
    passive_wait(1.0)
    arm_reset()
    set_wheel_velocity(-SPEED, SPEED, -SPEED, SPEED)  # strafe left
    passive_wait(5.0)
    gripper_grip()
    set_wheel_velocity(0, 0, 0, 0)
    passive_wait(1.0)
    set_wheel_velocity(-SPEED, SPEED, SPEED, -SPEED)  # turn left
    passive_wait(1.0)
    set_wheel_velocity(0, 0, 0, 0)
    gripper_release()
    arm_set_height(0.1)
    passive_wait(3.0)
    gripper_grip()
    passive_wait(1.0)
    arm_set_height(0.0)
    passive_wait(2.0)
    arm_set_height(0.3)
    arm_set_orientation(0.3)
    passive_wait(4.0)
    arm_set_height(0.0)
    passive_wait(2.0)
    gripper_release()
    passive_wait(1.0)
    arm_set_height(0.3)
    passive_wait(2.0)
    arm_set_height(0.0)
    passive_wait(2.0)
    arm_reset()
    gripper_grip()
    passive_wait(2.0)

# 執行主迴圈
print("\nControl commands:\n"
      " Arrows:         Move the robot\n"
      " Page Up/Down:   Rotate the robot\n"
      " +/-:            (Un)grip\n"
      " Shift + arrows: Handle the arm\n"
      " Space:          Reset\n")

args = robot.getCustomData()
if args == "demo":
    automatic_behavior()

last_key = 0
while robot.step(TIME_STEP) != -1:
    key = keyboard.getKey()
    if key != -1 and key != last_key:
        if key == Keyboard.UP:
            set_wheel_velocity(SPEED, SPEED, SPEED, SPEED)
        elif key == Keyboard.DOWN: 
            set_wheel_velocity(-SPEED, -SPEED, -SPEED, -SPEED)
        elif key == Keyboard.RIGHT:
            set_wheel_velocity(FASTSPEED, -FASTSPEED, -FASTSPEED, FASTSPEED)
        elif key == Keyboard.LEFT:
            set_wheel_velocity(-FASTSPEED, FASTSPEED, FASTSPEED, -FASTSPEED)
        elif key == Keyboard.PAGEUP:
            set_wheel_velocity(-FASTSPEED, FASTSPEED, FASTSPEED, -FASTSPEED)
        elif key == Keyboard.PAGEDOWN:
            set_wheel_velocity(SPEED, -SPEED, -SPEED, SPEED)
        elif key == ord(' '):
            print("Reset")
            set_wheel_velocity(0, 0, 0, 0)
            arm_reset()
        elif key == ord('+') or key == 388 or key == 65585:
            print("Grip")
            gripper_grip()
        elif key == ord('-') or key == 390:
            print("Release")
            gripper_release()
        elif key == ord('W'):
            arm_positions[1] += 0.05
            arm_motors[1].setPosition(arm_positions[1])
            print("Arm up")
        elif key == ord('S'):
            arm_positions[1] -= 0.05
            arm_motors[1].setPosition(arm_positions[1])
            print("Arm down")
        elif key == ord('A'):
            arm_positions[2] -= 0.05
            arm_motors[2].setPosition(arm_positions[2])
            print("Arm rotate left")
        elif key == ord('D'):
            arm_positions[2] += 0.05
            arm_motors[2].setPosition(arm_positions[2])
            print("Arm rotate right")
        else:
            print("Unknown key:", key)
    else:
        set_wheel_velocity(0, 0, 0, 0)

    last_key = key
