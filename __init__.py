from .kps_smoother_node import KPSSmootherAndRender

# Pickle save/load (your save_as.py or save_as.py file)
from .save_load_pose import TSSavePoseDataAsPickle, TSLoadPoseDataPickle
from .openpose_smoother import KPSSmoothPoseDataAndRender

NODE_CLASS_MAPPINGS = {
    "TSKPSSmootherAndRender": KPSSmootherAndRender,
    "TSSavePoseDataAsPickle": TSSavePoseDataAsPickle,
    "TSLoadPoseDataPickle": TSLoadPoseDataPickle,
    "TSPoseDataSmoother": KPSSmoothPoseDataAndRender,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TSKPSSmootherAndRender": "TS KPS Smoother",
    "TSSavePoseDataAsPickle": "TS Save Pose Data (PKL)",
    "TSLoadPoseDataPickle": "TS Load Pose Data (PKL)",
    "TSPoseDataSmoother": "TS Pose Data Smoother",
}
