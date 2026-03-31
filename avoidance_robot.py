import math
import time
import pybullet as p
import pybullet_data


# =========================
# Configuration
# =========================
USE_GUI = True
TIME_STEP = 1.0 / 240.0

# Obstacle avoidance parameters
RAY_LENGTH = 3.0
SAFE_DISTANCE = 1.2       # start slowing down
CRITICAL_DISTANCE = 0.7   # turn away strongly

# Robot control
FORWARD_SPEED = 8.0
SLOW_SPEED = 3.0
TURN_GAIN = 0.6
MAX_FORCE = 20.0


# =========================
# Utility functions
# =========================
def yaw_from_quaternion(quat):
    """Extract yaw angle from a quaternion."""
    _, _, yaw = p.getEulerFromQuaternion(quat)
    return yaw


def create_box(position, half_extents=(0.3, 0.3, 0.3), mass=0):
    """
    Create a box obstacle.
    mass=0 makes it static.
    """
    collision = p.createCollisionShape(
        shapeType=p.GEOM_BOX,
        halfExtents=half_extents
    )
    visual = p.createVisualShape(
        shapeType=p.GEOM_BOX,
        halfExtents=half_extents
    )
    body = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position
    )
    return body


def build_sensor_rays(robot_id, ray_length=RAY_LENGTH):
    """
    Build 5 front-facing rays in world coordinates based on the robot yaw.
    """
    pos, orn = p.getBasePositionAndOrientation(robot_id)
    yaw = yaw_from_quaternion(orn)

    # Slightly above the ground so the rays don't clip the floor
    ray_start = [pos[0], pos[1], pos[2] + 0.2]

    # Angles relative to robot heading
    relative_angles = [-50, -25, 0, 25, 50]

    ray_from = []
    ray_to = []

    for angle_deg in relative_angles:
        angle = yaw + math.radians(angle_deg)
        end = [
            ray_start[0] + ray_length * math.cos(angle),
            ray_start[1] + ray_length * math.sin(angle),
            ray_start[2]
        ]
        ray_from.append(ray_start)
        ray_to.append(end)

    return ray_from, ray_to, relative_angles


def read_distances(ray_results, ray_length=RAY_LENGTH):
    """
    Convert ray hit fractions to actual distances.
    If no hit, return full ray length.
    """
    distances = []
    for result in ray_results:
        hit_fraction = result[2]   # rayHitFraction
        if hit_fraction < 1.0:
            distances.append(hit_fraction * ray_length)
        else:
            distances.append(ray_length)
    return distances


def draw_rays(ray_from, ray_to, ray_results):
    """
    Debug visualization:
    - red if hit
    - green if clear
    """
    p.removeAllUserDebugItems()
    for start, end, result in zip(ray_from, ray_to, ray_results):
        hit_fraction = result[2]
        color = [1, 0, 0] if hit_fraction < 1.0 else [0, 1, 0]
        p.addUserDebugLine(start, end, color, lineWidth=2, lifeTime=0.05)


def apply_reactive_control(robot_id, distances):
    """
    Reactive obstacle avoidance logic.

    distances order:
    [far_left, left, center, right, far_right]
    """
    far_left, left, center, right, far_right = distances

    # Default: go forward
    target_speed = FORWARD_SPEED
    steering = 0.0

    # Slow down when something is moderately close ahead
    if center < SAFE_DISTANCE or left < SAFE_DISTANCE or right < SAFE_DISTANCE:
        target_speed = SLOW_SPEED

    # Strong avoidance if obstacle is too close in front
    if center < CRITICAL_DISTANCE:
        left_space = (far_left + left) / 2.0
        right_space = (far_right + right) / 2.0

        # Turn toward the freer side
        if left_space > right_space:
            steering = TURN_GAIN
        else:
            steering = -TURN_GAIN

        target_speed = SLOW_SPEED * 0.7

    # If one side is tighter than the other, gently bias away from it
    else:
        steering = 0.35 * ((far_left + left) - (right + far_right)) / RAY_LENGTH

    # Clamp steering to a sensible range
    steering = max(-0.7, min(0.7, steering))

    # Official Bullet racecar examples use wheel velocity + steering joints.
    # Wheel joint for racecar.urdf: 2
    # Steering joints: 4, 6
    drive_wheels = [2]
    steering_joints = [4, 6]

    for wheel in drive_wheels:
        p.setJointMotorControl2(
            robot_id,
            wheel,
            p.VELOCITY_CONTROL,
            targetVelocity=target_speed,
            force=MAX_FORCE
        )

    for joint in steering_joints:
        p.setJointMotorControl2(
            robot_id,
            joint,
            p.POSITION_CONTROL,
            targetPosition=steering
        )


# =========================
# Main simulation
# =========================
def main():
    client = p.connect(p.GUI if USE_GUI else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(TIME_STEP)

    # Environment
    p.loadURDF("plane.urdf")

    # Obstacles: 3 boxes
    create_box([2.5, 0.0, 0.3], half_extents=(0.3, 0.8, 0.3))
    create_box([4.5, 1.0, 0.3], half_extents=(0.4, 0.4, 0.3))
    create_box([4.0, -1.2, 0.3], half_extents=(0.5, 0.3, 0.3))

    # Robot
    robot = p.loadURDF("racecar/racecar.urdf", [0, 0, 0.2])

    # Disable inactive wheels, following the official example pattern
    inactive_wheels = [3, 5, 7]
    for wheel in inactive_wheels:
        p.setJointMotorControl2(
            robot,
            wheel,
            p.VELOCITY_CONTROL,
            targetVelocity=0,
            force=0
        )

    # Let the robot settle
    for _ in range(120):
        p.stepSimulation()
        time.sleep(TIME_STEP)

    try:
        while True:
            # 1) Sense
            ray_from, ray_to, _ = build_sensor_rays(robot)
            ray_results = p.rayTestBatch(ray_from, ray_to)
            distances = read_distances(ray_results)

            # 2) Decide + 3) Act
            apply_reactive_control(robot, distances)

            # Debug visuals
            draw_rays(ray_from, ray_to, ray_results)

            # Optional console output
            print(
                f"Distances -> "
                f"FL:{distances[0]:.2f} "
                f"L:{distances[1]:.2f} "
                f"C:{distances[2]:.2f} "
                f"R:{distances[3]:.2f} "
                f"FR:{distances[4]:.2f}",
                end="\r"
            )

            p.stepSimulation()
            time.sleep(TIME_STEP)

    except KeyboardInterrupt:
        print("\nSimulation stopped by user.")

    finally:
        p.disconnect()


if __name__ == "__main__":
    main()