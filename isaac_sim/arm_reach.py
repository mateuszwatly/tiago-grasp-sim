"""Screen target wrist poses against the live seven-joint arm geometry."""
import numpy as np
from scipy.spatial.transform import Rotation


def rotation_matrix(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1, axis=-1)).as_matrix()


class ArmReach:
    def __init__(self, robot, arm_indices, link, position, quaternion, lower, upper):
        jacobians = robot.get_jacobians()
        fixed = jacobians.shape[1] == len(robot.body_names)-1
        columns = [i if fixed else i+6 for i in arm_indices]
        jacobian = jacobians[0, link-int(fixed)][:, columns].numpy().astype(float)
        self.position = position.numpy().astype(float)
        self.orientation = rotation_matrix(quaternion.numpy())
        self.angles = robot.get_joint_positions()[0, arm_indices].numpy().astype(float)
        self.lower = lower[0, arm_indices].numpy() - self.angles
        self.upper = upper[0, arm_indices].numpy() - self.angles
        # Revolute Jacobian v = axis x (wrist - pivot). Any point on
        # the same axis works for computing the forward transformation.
        self.axes = jacobian[3:].T
        self.pivots = self.position + np.cross(self.axes, jacobian[:3].T)

    def errors(self, goals):
        """Batched bounded IK from the measured pose. No simulator state changes."""
        count = len(goals)
        target = rotation_matrix(goals[:, 3:7])
        angles = np.zeros((count, 7))
        for _ in range(32):
            rotations = Rotation.from_rotvec((angles[:,:,None]*self.axes).reshape(-1,3)).as_matrix()
            rotations = rotations.reshape(count, 7, 3, 3)
            transform = np.broadcast_to(np.eye(3), (count, 3, 3))
            offset = np.zeros((count,3))
            axes = np.empty((count, 7, 3))
            pivots = np.empty_like(axes)
            for i in range(7):
                axes[:,i] = transform @ self.axes[i]
                pivots[:,i] = transform @ self.pivots[i] + offset
                transform = transform @ rotations[:,i]
                offset = pivots[:,i] - transform @ self.pivots[i]
            wrist = transform @ self.position + offset
            rotation = target @ (transform @ self.orientation).transpose(0,2,1)
            angular = Rotation.from_matrix(rotation).as_rotvec()
            linear = goals[:,:3]-wrist
            linear_jacobian = np.cross(axes, wrist[:,None,:]-pivots)
            jacobian = np.concatenate((linear_jacobian, axes), axis=2).transpose(0,2,1)
            error = np.concatenate((linear, angular), axis=1)
            transpose = jacobian.transpose(0,2,1)
            step = transpose @ np.linalg.solve(jacobian @ transpose + .0025*np.eye(6), error[:,:,None])
            angles = np.clip(angles+np.clip(step[:,:,0], -.25, .25), self.lower, self.upper)
        return np.linalg.norm(linear, axis=1), np.linalg.norm(angular, axis=1)
