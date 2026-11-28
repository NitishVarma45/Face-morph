import sys, torch
print("python :", sys.version.split()[0])
print("torch  :", torch.__version__, "| cuda build:", torch.version.cuda)
ok = torch.cuda.is_available()
print("gpu ok :", ok)
if ok:
    p = torch.cuda.get_device_properties(0)
    print("gpu    :", p.name, f"| {p.total_memory/1e9:.1f} GB VRAM")