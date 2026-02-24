import pickle

def find_shapes(obj, path="root"):
    """Recursively finds and prints shapes of objects with 'shape' attributes."""
    if hasattr(obj, 'shape'):
        print(f"{path}: {obj.shape}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            find_shapes(item, f"{path}[{i}]")
    elif isinstance(obj, dict):
        for key, value in obj.items():
            find_shapes(value, f"{path}['{key}']")

# Load data from the pickle file
try:
    with open('data/data.pkl', 'rb') as f:
        data = pickle.load(f)
    print("Shapes of values in data.pkl:")
    find_shapes(data)
except FileNotFoundError:
    print("Error: data.pkl not found in the current directory.")
except Exception as e:
    print(f"Error loading or processing pickle file: {e}")
