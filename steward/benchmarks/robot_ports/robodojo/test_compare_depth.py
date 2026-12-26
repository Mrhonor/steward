"""Guard matching, missing pixels and weighting in the recorded-depth comparison."""

from pathlib import Path

import numpy as np
import pytest

from compare_depth import DepthErrors, compare, garment_pixels, measure
from compare_demo_views import CAMERAS


def test_depth_counts_common_hits_and_weights_pixels_instead_of_camera_means():
    ref = np.zeros((480, 640), dtype=np.uint16)
    got = np.zeros_like(ref)
    ref[0, :5] = [10, 20, 65535, 150, 0]
    got[0, :5] = [12, 10, 50, 65535, 70]
    stats = DepthErrors()
    frame = stats.add(ref, got)
    assert (frame["hits"], frame["union"], frame["mae_mm"], frame["bias_mm"]) == (2, 5, 6., -4.)
    ref[1, :3] = 60
    got[1, :3] = 61
    stats.add(ref, got, ref == 60)
    pooled = stats.summary()
    assert pooled["pairs"] == 2 and pooled["hits"] == 5 and pooled["hit_iou"] == 5/8
    assert pooled["mae_mm"] == 3. and pooled["bias_mm"] == -1.
    assert pooled["within_1mm"] == .6 and pooled["within_5mm"] == .8 and pooled["p95_mm"] == 10


def test_rejects_missing_views_wrong_units_and_disjoint_depth_hits():
    stats = DepthErrors()
    a = np.zeros((480, 640), np.uint16)
    a[0, 0] = 20
    for bad in (None, a.T, a.astype(float)):
        with pytest.raises(ValueError, match="uint16"):
            stats.add(a, bad)
    with pytest.raises(ValueError, match="overlap"):
        stats.add(a, a[::-1])
    with pytest.raises(ValueError, match="No paired"):
        stats.summary()


def test_blue_mask_uses_recorded_pixels_and_excludes_room_and_small_components():
    cv2 = pytest.importorskip("cv2")
    image = np.zeros((480, 640, 3), np.uint8)
    image[180:210, 310:355] = [220, 175, 80]
    image[:95] = [220, 175, 80]
    image[320:326, 250:257] = [220, 175, 80]
    mask = garment_pixels(cv2.imencode(".jpg", image)[1].tobytes())
    assert mask[200, 320] and not mask[:100].any() and not mask[300:].any()


@pytest.mark.parametrize("garment", [True, False])
def test_every_depth_view_requires_the_original_jpeg_at_the_same_index(tmp_path, garment):
    cv2 = pytest.importorskip("cv2")
    depth = np.full((480, 640), 600, dtype=np.uint16)
    rgb = np.full((480, 640, 3), [231, 190, 128], dtype=np.uint8)
    folder = tmp_path/("candidate" if garment else "depth_mm")
    folder.mkdir()
    (tmp_path/"reference").mkdir()
    h5 = {}
    for i, cam in enumerate(CAMERAS):
        rgb[0:16, 0:16] = 50*i
        jpeg = cv2.imencode(".jpg", rgb)[1].tobytes()
        h5["vision/"+cam] = dict(colors=[jpeg], approximate_depths=[depth])
        (tmp_path/"reference"/f"{cam}_0.jpg").write_bytes(jpeg)
        path = folder/(f"{cam}_0_mm.png" if garment else f"{cam}_0.png")
        assert cv2.imwrite(str(path), depth)
    report, rows = measure(h5, tmp_path, [0], garment=garment)
    assert len(rows) == 3 + int(garment)
    assert report["overall"]["pairs"] == 3 and report["overall"]["mae_mm"] == 0
    assert ("head_shirt_estimate" in report) == garment
    with pytest.raises(ValueError, match="contiguous"):
        measure(h5, tmp_path, [1], garment=garment)
    (tmp_path/"reference"/"cam_left_wrist_0.jpg").write_bytes(jpeg)
    with pytest.raises(ValueError, match="cam_left_wrist_0"):
        measure(h5, tmp_path, [0], garment=garment)


def test_an_unrecognized_recording_cannot_produce_a_report(tmp_path):
    pytest.importorskip("h5py")
    path = tmp_path/"demo.hdf5"
    path.write_bytes(b"invalid")
    (tmp_path/"report.json").write_text("{}")
    with pytest.raises(ValueError, match="pinned"):
        compare(path, tmp_path, None, "npu")


def test_stack_scores_only_archived_transforms_even_when_extra_joints_are_present(tmp_path):
    from compare_depth import stack, stack_motion

    source = Path(stack.__file__).parent/"examples/episode_0000001-poses.npz"
    with np.load(source, allow_pickle=False) as data:
        augmented = tmp_path/"poses.npz"
        np.savez(augmented, **data, joints=np.ones((stack.STEPS, 16)))
    assert set(stack_motion(augmented)) == {"frames", "names", "cameras"}
