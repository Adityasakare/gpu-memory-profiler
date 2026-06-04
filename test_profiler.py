import sys
sys.path.insert(0, '/workspace/build')
sys.path.insert(0, '/workspace')

import gpuprofiler_ext
import torch

print("GPU:", torch.cuda.get_device_name(0))
print()

gpuprofiler_ext.start("memcpy_test")

# explicit CPU->GPU copy
cpu_data = torch.ones(1024 * 1024)
gpu_data = cpu_data.to('cuda')
result   = gpu_data * 2.0
torch.cuda.synchronize()

records = gpuprofiler_ext.stop()

print(f"\n=== Results ===")
print(f"Total records: {len(records)}")
for r in records:
    print(" ", repr(r))
