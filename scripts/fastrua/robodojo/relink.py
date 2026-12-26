"""Point two RoboDojo USD files at materials downloaded to Assets/Material/omni instead of the internet.
    relink.py ASSETS_DIR      (needs usd-core; keeps the untouched files as *.orig)
"""
import os
import shutil
import sys

from pxr import Sdf, UsdUtils

A = os.path.abspath(sys.argv[1])
for f in ("Sensor/Camera/realsense.usd", "Object/RoboDojo/Geometry/camera_stand/00000/object.usd"):
    f = os.path.join(A, f)
    if not os.path.exists(f + ".orig"):
        shutil.copy2(f, f + ".orig")
    layer = Sdf.Layer.FindOrOpen(f)
    UsdUtils.ModifyAssetPaths(layer, lambda p: f"{A}/Material/omni/{p.split('/Base/')[1]}" if "://" in p else p)
    layer.Save()
