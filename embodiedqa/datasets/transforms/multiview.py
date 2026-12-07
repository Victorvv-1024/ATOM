import numpy as np
import torch
from mmcv.transforms import BaseTransform, Compose
from mmengine.fileio import load

from embodiedqa.registry import TRANSFORMS
from embodiedqa.structures.points import get_points_type


@TRANSFORMS.register_module()
class MultiViewPipeline(BaseTransform):
    """Multiview data processing pipeline.

    The transform steps are as follows:

        1. Select frames.
        2. Re-ororganize the selected data structure.
        3. Apply transforms for each selected frame.
        4. Concatenate data to form a batch.

    Args:
        transforms (list[dict | callable]):
            The transforms to be applied to each select frame.
        n_images (int): Number of frames selected per scene.
        ordered (bool): Whether to put these frames in order.
            Defaults to False.
    """

    def __init__(self, transforms, n_images, ordered=False, selection_cache=None):
        super().__init__()
        self.transforms = Compose(transforms)
        self.n_images = n_images
        self.ordered = ordered
        if selection_cache is None or isinstance(selection_cache, dict):
            self.selection_cache = selection_cache
        else:
            self.selection_cache = load(selection_cache)

    def _cache_keys(self, results: dict) -> list[str]:
        scan_id = results.get("scan_id", None)
        question_id = results.get("question_id", None)
        keys = []
        if scan_id is not None and question_id is not None:
            keys.extend(
                [
                    f"{scan_id}/{question_id}",
                    f"{scan_id}:{question_id}",
                    f"{scan_id}|{question_id}",
                ]
            )
        if question_id is not None:
            keys.append(str(question_id))
        if scan_id is not None:
            keys.append(str(scan_id))
        return keys

    def _cached_frame_ids(self, results: dict) -> np.ndarray | None:
        if self.selection_cache is None:
            return None
        selected = None
        for key in self._cache_keys(results):
            if key in self.selection_cache:
                selected = self.selection_cache[key]
                break
        if selected is None:
            return None
        if isinstance(selected, dict):
            selected = selected.get(
                "selected_frame_ids", selected.get("frame_ids", None)
            )
        if selected is None:
            return None
        ids = np.asarray(selected, dtype=np.int64)
        ids = ids[(ids >= 0) & (ids < len(results["img_path"]))]
        return ids if len(ids) > 0 else None

    def _select_frame_ids(self, results: dict) -> np.ndarray:
        ids = self._cached_frame_ids(results)
        if ids is not None:
            if len(ids) == self.n_images:
                return ids
            replace = self.n_images > len(ids)
            return np.random.choice(ids, self.n_images, replace=replace)

        ids = np.arange(len(results["img_path"]))
        replace = True if self.n_images > len(ids) else False
        if self.ordered:
            step = (len(ids) - 1) // (
                self.n_images - 1
            )  # TODO: BUG, fix from branch fbocc
            if step > 0:
                ids = ids[::step]
                # sometimes can not get the accurate n_images in this way
                # then take the first n_images one
                ids = ids[: self.n_images]
            else:  # the number of images < pre-set n_images
                # randomly select n_images ids to enable batch-wise inference
                # In practice, can directly use the original ids to avoid
                # redundant computation
                ids = np.random.choice(ids, self.n_images, replace=replace)
        else:
            ids = np.random.choice(ids, self.n_images, replace=replace)
        return ids

    def transform(self, results: dict) -> dict:
        """Transform function.

        Args:
            results (dict): Result dict from loading pipeline.

        Returns:
            dict: output dict after transformation.
        """
        imgs = []
        img_paths = []
        points = []
        intrinsics = []
        extrinsics = []
        ids = self._select_frame_ids(results)
        for i in ids.tolist():
            _results = dict()
            _results["img_path"] = results["img_path"][i]
            if "depth_img_path" in results:
                _results["depth_img_path"] = results["depth_img_path"][i]
                if isinstance(results["depth_cam2img"], list):
                    _results["depth_cam2img"] = results["depth_cam2img"][i]
                    _results["cam2img"] = results["depth2img"]["intrinsic"][i]
                else:
                    _results["depth_cam2img"] = results["depth_cam2img"]
                    _results["cam2img"] = results["cam2img"]
                _results["depth_shift"] = results["depth_shift"]
                _results["depth_offset"] = results.get("depth_offset", 0)
            _results = self.transforms(_results)
            if "depth_shift" in _results:
                _results.pop("depth_shift")
            if "depth_offset" in _results:
                _results.pop("depth_offset")
            if "img" in _results:
                imgs.append(_results["img"])
                img_paths.append(_results["img_path"])
            if "points" in _results:
                points.append(_results["points"])
            if isinstance(results["depth2img"]["intrinsic"], list):
                intrinsics.append(results["depth2img"]["intrinsic"][i])
            else:
                intrinsics.append(results["depth2img"]["intrinsic"])
            extrinsics.append(results["depth2img"]["extrinsic"][i])
        for key in _results.keys():
            if key not in ["img", "points", "img_path"]:
                results[key] = _results[key]
        if len(imgs):
            results["img"] = imgs
            results["img_path"] = img_paths
            results["selected_frame_ids"] = ids.tolist()
            if "img_caption" in results:
                results["img_caption"] = [results["img_caption"][i] for i in ids]
        if len(points):
            results["points"] = points
        if "visible_instance_masks" in results:
            results["visible_instance_masks"] = [
                results["visible_instance_masks"][i] for i in ids
            ]
        if "visible_occupancy_masks" in results:
            results["visible_occupancy_masks"] = [
                results["visible_occupancy_masks"][i] for i in ids
            ]
        results["depth2img"]["intrinsic"] = intrinsics
        results["depth2img"]["extrinsic"] = extrinsics

        return results


@TRANSFORMS.register_module()
class AggregateMultiViewPoints(BaseTransform):
    """Aggregate points from each frame together.

    The transform steps are as follows:

        1. Collect points from each frame.
        2. Transform points from ego coordinate to global coordinate.
        3. Concatenate transformed points together.

    Args:
        coord_type (str): The type of output point coordinates.
            Defaults to 'DEPTH', corresponding to the global coordinate system
            in Embodiedqa.
        save_slices (bool): Whether to save point index slices to convert all
            the points into the input for continuous 3D perception,
            corresponding to 1-N frames. Defaults to False.
    """

    def __init__(
        self,
        coord_type: str = "DEPTH",
        save_slices: bool = False,
        save_views_points: bool = False,
        use_clean_global_points: bool = False,
        use_color: bool = False,
        use_normal: bool = False,
    ) -> None:
        super().__init__()
        assert coord_type in ["CAMERA", "LIDAR", "DEPTH"]
        self.coord_type = coord_type
        self.save_slices = save_slices
        self.save_views_points = save_views_points
        self.use_clean_global_points = use_clean_global_points
        self.use_color = use_color
        self.use_normal = use_normal

    def transform(self, results: dict) -> dict:
        # TODO: transforms should use numpy instead of torch
        points = results["points"]
        global_points = []
        points_slice_indices = [0]
        for idx in range(len(points)):
            point = points[idx].tensor[..., :3]
            point = torch.cat([point, point.new_ones(point.shape[0], 1)], dim=1)
            global2ego = torch.from_numpy(results["depth2img"]["extrinsic"][idx]).to(
                point.device
            )
            global_point = (
                torch.linalg.solve(global2ego, point.transpose(0, 1))
            ).transpose(0, 1)
            points[idx].tensor[:, :3] = global_point[:, :3]
            global_points.append(points[idx].tensor)
            if self.save_slices:
                points_slice_indices.append(
                    points_slice_indices[-1] + len(points[idx].tensor)
                )
        if self.save_views_points:
            results["views_points"] = points  # views, N, 3/6

        points_dim = results["points"][0].points_dim
        attribute_dims = results["points"][0].attribute_dims
        if self.use_clean_global_points:
            points = np.load(
                results["clean_global_points_file_name"]
            )  # x,y,z,r,g,b,nx,ny,nz
            if self.use_normal and points.shape[1] < 9:
                raise ValueError(
                    "use_normal=True requires clean global points with "
                    "XYZ+RGB+normal columns."
                )
            if self.use_normal:
                if not self.use_color:
                    points = np.concatenate([points[:, :3], points[:, 6:9]], axis=1)
                else:
                    points = points[:, :9]
            elif self.use_color:
                points = points[:, :6]
            else:
                points = points[:, :3]
            points = torch.from_numpy(points)
            points_dim = points.shape[-1]
            attribute_dims = dict()
            if self.use_color:
                attribute_dims.update(
                    dict(
                        color=[
                            3,
                            4,
                            5,
                        ]
                    )
                )
            if self.use_normal:
                normal_start = 6 if self.use_color else 3
                attribute_dims.update(
                    dict(normal=[normal_start, normal_start + 1, normal_start + 2])
                )
            if not attribute_dims:
                attribute_dims = None
        else:
            points = torch.cat(global_points)  # views*N,3

        # a little hard code, to be improved
        points_class = get_points_type(self.coord_type)
        points = points_class(
            points, points_dim=points_dim, attribute_dims=attribute_dims
        )
        results["points"] = points

        if self.save_slices:
            results["points_slice_indices"] = points_slice_indices

        return results


