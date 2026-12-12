# Prediksi cluster untuk model K-Means.

import numpy as np

from src.prediction.common import render_result_banner


def render_clustering(cfg: dict, data_model: dict, fitur: list):
    x_in = data_model["scaler"].transform([fitur])
    cid = int(data_model["model"].predict(x_in)[0])
    # jarak input ke pusat cluster
    jarak = float(np.linalg.norm(x_in[0] - data_model["model"].cluster_centers_[cid]))
    nama_cluster = data_model["cluster_names"][cid]

    render_result_banner(
        "Assigned Cluster",
        nama_cluster,
        f"Jarak ke Centroid: {jarak:.4f} | Inertia: {data_model['inertia']:.4f}",
    )
    return f"K={data_model['n_clusters']} | Euclidean", None
