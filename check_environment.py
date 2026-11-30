import torch
import transformers
import sklearn

print("PyTorch Version:", torch.__version__)
print("Transformers Version:", transformers.__version__)
print("Scikit-learn Version:", sklearn.__version__)

print("\nCUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU Memory:", round(
        torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
    ), "GB")
else:
    print("Running on CPU")