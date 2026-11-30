# imp-act-JaxMARL Docker Setup

This guide explains how to build and run the Docker container for the `imp-act-JaxMARL` project.
The `Dockerfile` uses the NVIDIA CUDA base image `nvidia/cuda:12.6.2-base-ubuntu22.04`
and installs the pinned dependencies of `uv.lock` (GPU version).

## 🚀 Build the Docker Image

The image is built from the files of a local clone (step 1 of the [README](README.md), with IMP-act
as the submodule in `./imp-act`), so it contains the code as it is in the local repositories,
including uncommitted changes. From the root of this repository, build the image for the
`linux/amd64` platform (on macOS with Apple silicon, docker buildx cross-compiles it) and tag it as
`imp-act-jaxmarl`:
```bash
docker buildx build --platform=linux/amd64 -t imp-act-jaxmarl --load .
```

Docker can also build the image of a branch, tag or commit directly from GitHub, without a local
clone, for example the `submission` branch with the code of the paper:
```bash
docker buildx build --platform=linux/amd64 -t imp-act-jaxmarl:submission --load \
  "https://github.com/AI-for-Infrastructure-Management/imp-act-JaxMARL.git#submission"
```

## Run the Container

The project directory in the container is `/workspace/imp-act-JaxMARL`, and the virtual
environment `/opt/venv` with the pinned dependencies is activated by default. A GPU in the
container requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
Without a GPU, replace `--gpus all` with `-e JAX_PLATFORMS=cpu`, since the CUDA build of JAX in
the image otherwise stops with "Unable to initialize backend 'cuda'".
```bash
docker run -it --rm --gpus all imp-act-jaxmarl bash
```

To work on the code without rebuilding the image, mount the local repository over the project
directory. JaxMARL and IMP-act are installed in editable mode, so the container then runs the
local code:
```bash
docker run -it --rm --gpus all -v "$PWD":/workspace/imp-act-JaxMARL imp-act-jaxmarl bash
```
After changing the dependencies (`pyproject.toml`, `uv.lock`), rebuild the image.
