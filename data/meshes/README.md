# Benchmark geometry

Run `./scripts/restore_meshes.sh` from the repository root with XZ Utils and GNU coreutils installed. Each archive contains one unchanged OBJ file compressed with `xz -3`. [SHA256SUMS](SHA256SUMS) records the **uncompressed** file hashes. Existing files are checked in place.

The inputs are Stanford Dragon, Crytek Sponza and Amazon Lumberyard Bistro Exterior. Only geometry is needed for these measurements. Material libraries and textures are absent. The original asset licenses apply to these files separately from the benchmark code.
