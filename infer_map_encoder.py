import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path

from maploc.osm.tiling import TileManager
from maploc.models.map_encoder import MapEncoder
from maploc.osm.viz import Colormap
from maploc.utils.viz_2d import features_to_RGB


def load_any_tile(pkl_path: Path):
    tm = TileManager.load(pkl_path)
    ij = next(iter(tm.tiles.keys()))
    canvas = tm.tiles[ij]
    raster = canvas.raster  # (3, H, W) uint8 / int
    return raster, ij


def ensure_output_dir(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def savefig(path: Path, dpi: int = 200):
    plt.tight_layout()
    plt.savefig(path, dpi=dpi)


def build_model_conf():
    return {
        "embedding_dim": 16,
        "output_dim": 8,
        "num_classes": {"areas": 7, "ways": 10, "nodes": 33},
        "backbone": {
            "encoder": "vgg19",
            "pretrained": False,
            "output_scales": [0],
            "num_downsample": 3,
            "decoder": [128, 64, 64],
            "padding": "replicate",
            "output_dim": 8,
        },
        "unary_prior": False,
    }


def run_map_encoder(raster: np.ndarray, conf: dict) -> np.ndarray:
    map_tensor = torch.from_numpy(raster).unsqueeze(0).long()  # (1,3,H,W)
    model = MapEncoder(conf).eval()

    with torch.no_grad():
        pred = model({"map": map_tensor})
        feat = pred["map_features"][0]  # (1, C=8, H, W)

    feat = feat[0].cpu().numpy()  # (C, H, W)
    return feat


def plot_feature_channels(feat: np.ndarray, out_path: Path, cmap: str, title_prefix: str = "ch "):
    C = feat.shape[0]
    cols = 4
    rows = (C + cols - 1) // cols

    plt.figure(figsize=(12, 3 * rows))
    for i in range(C):
        ax = plt.subplot(rows, cols, i + 1)
        ax.imshow(feat[i], cmap=cmap)
        ax.set_title(f"{title_prefix}{i}")
        ax.axis("off")

    savefig(out_path)


def plot_energy_map(energy: np.ndarray, out_path: Path, title: str, cmap: str = "gray"):
    plt.figure(figsize=(6, 6))
    plt.imshow(energy, cmap=cmap)
    plt.title(title)
    plt.axis("off")
    savefig(out_path)


def plot_energy_overlay(raster: np.ndarray, feat: np.ndarray, out_path: Path):
    map_rgb = Colormap.apply(raster)  # (H, W, 3) float in [0,1]
    energy = np.linalg.norm(feat, axis=0)
    energy = energy / (energy.max() + 1e-8)

    overlay = map_rgb * 0.6 + energy[..., None] * 0.4  # simple blend

    plt.figure(figsize=(6, 6))
    plt.imshow(overlay)
    plt.title("semantic map + feature energy")
    plt.axis("off")
    savefig(out_path)


def plot_features_pca_rgb(feat: np.ndarray, out_path: Path):
    rgb = features_to_RGB(feat)[0]  # (H, W, 3) in [0,1]
    plt.figure(figsize=(6, 6))
    plt.imshow(rgb)
    plt.title("PCA(features) -> RGB")
    plt.axis("off")
    savefig(out_path)


def main():
    # put all saved images in this folder
    out_dir = ensure_output_dir(Path("tile_output"))

    raster, ij = load_any_tile(Path("tile_output/tiles.pkl"))
    print("tile:", ij, "raster shape:", raster.shape, "dtype:", raster.dtype)

    conf = build_model_conf()
    feat = run_map_encoder(raster, conf)
    print("map_features:", feat.shape, feat.min(), feat.max())

    # visualize channels
    plot_feature_channels(
        feat=feat,
        out_path=out_dir / "map_features.png",
        cmap="gray",
        title_prefix="ch ",
    )

    plot_feature_channels(
        feat=np.abs(feat),
        out_path=out_dir / "map_energy_features.png",
        cmap="hot",
        title_prefix="ch ",
    )
    print("saved map_energy_features.png")

    energy = np.linalg.norm(feat, axis=0)  # (H, W)
    plot_energy_map(
        energy=energy,
        out_path=out_dir / "map_feature_energy.png",
        title="feature energy ||f||",
        cmap="gray",
    )
    print("saved map_feature_energy.png")

    plot_energy_overlay(
        raster=raster,
        feat=feat,
        out_path=out_dir / "map_energy_overlay.png",
    )
    print("saved map_energy_overlay.png")

    plot_features_pca_rgb(
        feat=feat,
        out_path=out_dir / "map_features_pca_rgb.png",
    )
    print("saved map_features_pca_rgb.png")


if __name__ == "__main__":
    main()
