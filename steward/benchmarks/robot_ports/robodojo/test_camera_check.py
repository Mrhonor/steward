"""Run with steward/src on PYTHONPATH and python -m unittest test_camera_check."""
import unittest

import numpy as np

from camera_check import compare


def pair():
    # The translated USD frame has +Y pointing along world +Z.
    usd = np.array([[1, 0, 0, .3], [0, 0, -1, -.2], [0, 1, 0, 1.2], [0, 0, 0, 1.]])
    optical = np.array([[1, 0, 0, .3], [0, 0, 1, -.2], [0, -1, 0, 1.2], [0, 0, 0, 1.]])
    h5 = {"additional_info/frequency": np.array(25)}
    for side in ("left", "right"):
        h5[f"vision/cam_{side}_wrist/extrinsic_matrix"] = np.tile(usd, (2, 1, 1))
        h5[f"state/{side}_arm_joint_states"] = np.zeros((2, 6))
        h5[f"state/{side}_ee_poses"] = np.tile([0, 0, 0, 1, 0, 0, 0.], (2, 1))
    replay = dict(cameras=np.tile(optical, (2, 3, 1, 1)), names=np.array(["R_link6", "L_link6"]),
                  frames=np.tile(np.eye(4), (2, 2, 1, 1)))
    return h5, replay


class CameraCheck(unittest.TestCase):
    def test_optical_roll_does_not_change_forward_axis(self):
        h5, replay = pair()
        replay["cameras"][1, 1, :3, :3] @= np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        replay["cameras"][1, 1, 0, 3] += .005
        replay["cameras"][0, 2, :3, :3] @= np.diag([1., -1, -1])
        errors = compare(h5, replay)
        self.assertIsNone(errors["joint_source"])
        self.assertNotIn("arm_rad", errors["pooled"])
        self.assertAlmostEqual(errors["left"]["camera_mm"]["max"], 5.)
        self.assertEqual(errors["left"]["camera_deg"]["max"], 90.)
        self.assertEqual(errors["left"]["optical_axis_deg"]["max"], 0.)
        self.assertEqual(errors["right"]["optical_axis_deg"]["max"], 180.)
        self.assertEqual(errors["right"]["camera_mm"]["max"], 0.)

    def test_link_order_quaternion_and_joint_selection(self):
        h5, replay = pair()
        h5["state/left_ee_poses"][1] = [0, .02, 0, 0, 0, 0, -1]
        replay["frames"][1, 1] = np.diag([-1., -1, 1, 1])
        replay["frames"][1, 1, 1, 3] = .02
        replay["positions"] = np.zeros((2, 16))
        replay["positions"][:, [6, 7, 14, 15]] = .044
        replay["positions"][1, 13] = -.12
        report = compare(h5, replay)
        self.assertEqual(report["pooled"]["flange_deg"]["max"], 0.)
        self.assertEqual(report["pooled"]["flange_mm"]["max"], 0.)
        self.assertEqual(report["left"]["arm_rad"]["max"], 0.)
        self.assertAlmostEqual(report["pooled"]["arm_rad"]["mean"], .12/24)
        self.assertEqual(report["right"]["arm_rad"]["worst_frame"], 1)

    def test_x5_fk_matches_recorded_reset_with_an_explicit_prefix(self):
        h5, _ = pair()
        # Rounded fold_clothes 0000002 reset. Both wrists share the mount.
        for side, dx in (("left", 0.), ("right", .6)):
            h5[f"vision/cam_{side}_wrist/extrinsic_matrix"][0] = [
                [1, -.00014754, .00025523, -.2995545+dx], [.00029481, .50002953, -.86600829, -.26745784],
                [.00000015, .86600833, .50002955, .97243971], [0, 0, 0, 1]]
            h5[f"state/{side}_ee_poses"][0] = [-.29952908+dx, -.35229987, .9215, .707, 0, 0, .70721352]
        replay = dict(joints=np.zeros((1, 16)), fps=25)
        with self.assertRaisesRegex(ValueError, "prefix"):
            compare(h5, replay)
        report = compare(h5, replay, allow_prefix=True)
        self.assertFalse(report["complete"])
        self.assertEqual(report["camera_source"], "Rig.fk(joints)")
        self.assertLess(report["pooled"]["camera_mm"]["max"], .2)
        self.assertLess(report["pooled"]["camera_deg"]["max"], .02)
        self.assertLess(report["pooled"]["flange_mm"]["max"], .2)

    def test_malformed_and_misaligned_replays_are_rejected(self):
        h5, replay = pair()
        for bad in (dict(fps=24), dict(positions=np.zeros((1, 16))), dict(joints=np.full((2, 16), np.nan)),
                    dict(names=np.array(["L_link6", "L_link6"])), dict(cameras=np.zeros((2, 2, 4, 4)))):
            with self.assertRaises(ValueError):
                compare(h5, replay | bad)
        replay["cameras"][0, 2, 0, 0] = -1.
        with self.assertRaisesRegex(ValueError, "rigid"):
            compare(h5, replay)


if __name__ == "__main__":
    unittest.main()
