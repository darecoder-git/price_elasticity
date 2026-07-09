import importlib.util
import pathlib
import sys
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class AppImportTest(unittest.TestCase):
    def test_app_module_imports(self):
        streamlit = types.ModuleType("streamlit")
        streamlit.cache_data = lambda func: func
        streamlit.cache_resource = lambda func: func
        sys.modules["streamlit"] = streamlit

        lightgbm = types.ModuleType("lightgbm")

        class LGBMRegressor:
            def __init__(self, *args, **kwargs):
                pass

            def fit(self, *args, **kwargs):
                return self

            def predict(self, *args, **kwargs):
                return [0.0]

        lightgbm.LGBMRegressor = LGBMRegressor
        sys.modules["lightgbm"] = lightgbm

        sklearn = types.ModuleType("sklearn")
        model_selection = types.ModuleType("sklearn.model_selection")

        def train_test_split(X, y, shuffle=False, test_size=0.2):
            return X, X, y, y

        model_selection.train_test_split = train_test_split
        sklearn.model_selection = model_selection
        sys.modules["sklearn"] = sklearn
        sys.modules["sklearn.model_selection"] = model_selection

        spec = importlib.util.spec_from_file_location("app_under_test", ROOT / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertTrue(hasattr(module, "main"))


if __name__ == "__main__":
    unittest.main()
