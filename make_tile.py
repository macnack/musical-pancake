from pathlib import Path
import numpy as np
from PIL import Image

from maploc.utils.geo import BoundaryBox, Projection
from maploc.osm.tiling import TileManager
from maploc.osm.viz import Colormap

# Your localization (lat, lon)
LAT = 52.42353004027622
LON = 16.79233014547282
LAT= 52.40178392115754
LON = 16.951569066377882
folder = "tile_output_historical"
def main():
    # 1) Choose how big of an area you want around the point (meters)
    half_extent_m = 300  # -> 600m x 600m area
    # create folder if exist then remove all files from it
    Path(folder).mkdir(parents=True, exist_ok=True)
    for f in Path(folder).iterdir():
        if f.is_file():
            f.unlink()
    
    # 2) Choose raster resolution
    ppm = 2  # pixels per meter (2 => 0.5 m/px)

    # 3) Build a local projection centered at your GPS point
    proj = Projection(LAT, LON, 0.0)

    # 4) Convert the GPS point to local XY (meters) and build bbox in XY
    center_xy = proj.project(np.array([[LAT, LON]])).squeeze(0)  # shape (2,)
    bbox_xy = BoundaryBox(center_xy - half_extent_m, center_xy + half_extent_m)

    # 5) Create tiles + rasterize (downloads OSM unless cache exists)
    cache_path = Path(f"{folder}/osm_cache_2018.json")  # optional
    tm = TileManager.from_bbox(
        projection=proj,
        bbox=bbox_xy,
        ppm=ppm,
        path=cache_path,     # if exists -> load; else -> download and save
        tile_size=128,       # meters per tile in this codebase
        data_iso="2018-06-01T00:00:00Z",
    )

    # 6) Query the same bbox back into one raster canvas
    canvas = tm.query(bbox_xy)          # canvas.raster is (3, H, W), uint8

    # 7) Convert to RGB visualization and save
    rgb = (Colormap.apply(canvas.raster) * 255).astype(np.uint8)
    Image.fromarray(rgb).save(f"{folder}/osm_tile.png")

    # (optional) save tile manager for fast reuse
    tm.save(Path(f"{folder}/tiles.pkl"))

    print(f"Saved: {folder}/osm_tile.png")
    print("Raster shape:", canvas.raster.shape)

if __name__ == "__main__":
    main()
