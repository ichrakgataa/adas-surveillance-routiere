# --- Reuse the project's own functions: they are read from projet_cv401.ipynb, not rewritten -------------------
import ast, json, types
import numpy as np, cv2

# (cell number in projet_cv401.ipynb) -> names to take from it, exactly as written in the notebook
NOTEBOOK_FUNCTIONS = {
    3:  ["clahe_bgr", "ascii_txt"],                                                    # outils communs
    6:  ["NOISE_CFG", "estimate_noise", "impulse_ratio", "denoise_adaptive", "preprocess_frame"],   # M1
    12: ["ROI_SUJET", "ROI_NOUS", "ROI_FR", "HOUGH_SUJET", "HOUGH_NOUS", "roi_vertices", "apply_roi_mask",
         "lane_color_mask", "lane_edges", "ego_segments", "fit_lane", "lane_x", "draw_lanes", "detect_lanes", "lane_offset"],  # M2
    30: ["sign_candidates", "nms"],                                                    # M3 (localisation des panneaux)
    78: ["TL_STATES", "TL_COLORS"],                                                    # Extension 1 : feux
    80: ["classify_tl_v2"],
    84: ["BRAKE_STATES", "BRAKE_COLORS", "red_blobs", "brake_state"],                 # Extension 2 : feux stop
    90: ["box_to_z", "z_to_box", "iou_matrix", "KalmanCV", "Track", "SimpleSORT", "warp_kf",
         "corridor", "inside", "risk_level", "RISK_COLORS"],                          # Extension 3 : suivi, prédiction, risque
    108: ["SPEED_CLASSES", "END_CLASSES", "ISA"],                                      # Extension 4 : ISA
}


def load_notebook_functions(nb_path):
    """Return a namespace with the listed functions/classes/constants, taken verbatim from the notebook's cells."""
    nb = json.load(open(nb_path, encoding="utf-8"))
    ns = {"np": np, "cv2": cv2}
    exec("import unicodedata, time\nfrom collections import deque, Counter\nfrom scipy.optimize import linear_sum_assignment\nSEED = 42", ns)
    found, missing = [], []
    for cell, names in NOTEBOOK_FUNCTIONS.items():
        src = "".join(nb["cells"][cell]["source"])
        tree = ast.parse(src)
        by_name = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                by_name[node.name] = node
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        by_name[t.id] = node
        for name in names:
            if name in by_name:
                exec(compile(ast.Module(body=[by_name[name]], type_ignores=[]), f"projet_cv401.ipynb[cell {cell}]", "exec"), ns)
                found.append(name)
            else:
                missing.append(f"{name} (cellule {cell})")
    return types.SimpleNamespace(**{k: v for k, v in ns.items() if not k.startswith("__")}), found, missing
