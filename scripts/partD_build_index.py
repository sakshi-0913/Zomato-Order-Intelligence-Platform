from pathlib import Path
import sys
import runpy

# Add project root to Python path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Run the existing index builder
runpy.run_module("app.build_index", run_name="__main__")
