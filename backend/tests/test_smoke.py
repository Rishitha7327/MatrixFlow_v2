import ast
import json
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"


class TestBackendConfigAndAssets(unittest.TestCase):
    def test_metrics_json_schema(self):
        metrics_path = BACKEND_DIR / "data" / "metrics.json"
        self.assertTrue(metrics_path.exists(), "backend/data/metrics.json is missing")

        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        for key in ("cf_only", "ctr_only", "hybrid", "dataset", "model_details"):
            self.assertIn(key, data)

        self.assertIn("ndcg_at_10", data["hybrid"])
        self.assertIn("auc_roc", data["ctr_only"])
        self.assertGreater(data["dataset"]["n_ratings"], 0)
        self.assertAlmostEqual(
            data["model_details"]["hybrid_alpha"] + data["model_details"]["hybrid_beta"],
            1.0,
            places=5,
        )

    def test_model_artifacts_exist_at_repo_root(self):
        for filename in ("svd_model.pkl", "ctr_model.pkl", "movie_map.pkl", "user_map.pkl"):
            self.assertTrue((ROOT_DIR / filename).exists(), f"Missing model artifact: {filename}")

    def test_no_hardcoded_windows_paths_or_http_tmdb_urls(self):
        python_files = [
            BACKEND_DIR / "main.py",
            BACKEND_DIR / "services" / "model_service.py",
            BACKEND_DIR / "routes" / "auth.py",
            BACKEND_DIR / "routes" / "metrics.py",
            BACKEND_DIR / "routes" / "recommend.py",
            BACKEND_DIR / "utils" / "auth_utils.py",
            BACKEND_DIR / "utils" / "db.py",
            BACKEND_DIR / "utils" / "seed_movies.py",
            BACKEND_DIR / "utils" / "seed_ratings_users.py",
        ]
        for py_file in python_files:
            content = py_file.read_text(encoding="utf-8")
            self.assertNotIn("http://api.themoviedb.org", content, f"Insecure HTTP TMDB URL in {py_file}")
            self.assertNotIn("c:\\Users\\gayat", content, f"Hardcoded Windows path in {py_file}")
            self.assertNotIn("C:\\Users\\gayat", content, f"Hardcoded Windows path in {py_file}")
            # Ensure valid Python syntax
            ast.parse(content, filename=str(py_file))

    def test_no_hardcoded_jwt_secret_fallback(self):
        auth_utils = (BACKEND_DIR / "utils" / "auth_utils.py").read_text(encoding="utf-8")
        self.assertNotIn("9a8b7c6d5e4f3g2h1i0j9k8l7m6n5o4p", auth_utils)


if __name__ == "__main__":
    unittest.main()
