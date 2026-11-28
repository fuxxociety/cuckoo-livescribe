"""First-install check: can Whisper's runtime (CTranslate2) use the GPU?

Run once by docker-entrypoint.sh right after the Python packages are
installed. It does what faster-whisper needs at load time: loads the GPU
libraries, finds a GPU, confirms the configured compute type is supported,
and copies a small tensor to the GPU and back.

CUCKOO_GPU=cuda (NVIDIA) or rocm (AMD). CTranslate2's ROCm build uses the
same "cuda" device API, so only the libraries and the advice differ.

Exit codes: 0 = OK, 3 = the GPU can't be used (the message says why).
"""

import ctypes
import os
import sys

CANT_USE = "GPU found, but Whisper can't use it"

GPU = os.environ.get("CUCKOO_GPU", "cuda")
DEPS_VOLUME = os.environ.get("DEPS_VOLUME", "cuckoo_cuckoo-deps")

if GPU == "rocm":
    RUNTIME = "ROCm"
    LIBS = ("libamdhip64.so.7", "libhipblas.so.3", "libhiprand.so.1")
    DRIVER_HINT = (
        "Update the host's kernel / amdgpu driver, or set device = cpu under [whisper] in cuckoo.ini "
        "to transcribe without a GPU (much slower)."
    )
else:
    RUNTIME = "CUDA"
    LIBS = ("libcublas.so.12", "libcudnn.so.9")
    DRIVER_HINT = (
        "Update the NVIDIA driver on the host, or set device = cpu under [whisper] in cuckoo.ini "
        "to transcribe without a GPU (much slower)."
    )


def fail(message: str, hint: str, headline: str = CANT_USE) -> None:
    print(f"[setup] FATAL: {headline}", file=sys.stderr)
    print(f"[setup]   {message}", file=sys.stderr)
    print(f"[setup]   {hint}", file=sys.stderr)
    sys.exit(3)


def main() -> None:
    compute_type = os.environ.get("WHISPER_COMPUTE_TYPE", "float16")

    for lib in LIBS:
        try:
            ctypes.CDLL(lib)
        except OSError as exc:
            fail(
                f"{lib} won't load ({exc}).",
                f"Delete the packages volume (docker volume rm {DEPS_VOLUME}) and start again.",
                headline="Packages incomplete",
            )

    try:
        import ctranslate2
        import numpy as np
    except ImportError as exc:
        fail(
            f"Whisper's runtime won't load ({exc}).",
            f"Delete the packages volume (docker volume rm {DEPS_VOLUME}) and start again.",
            headline="Packages incomplete",
        )

    try:
        count = ctranslate2.get_cuda_device_count()
    except Exception as exc:  # noqa: BLE001
        fail(f"{RUNTIME} didn't start ({exc}).", DRIVER_HINT)
    if count < 1:
        fail(f"{RUNTIME} found no usable GPU (the driver may be too old).", DRIVER_HINT)

    supported = ctranslate2.get_supported_compute_types("cuda")
    if compute_type not in supported:
        fail(
            f"This GPU doesn't support [whisper] compute_type = {compute_type}.",
            f"Set compute_type under [whisper] in cuckoo.ini to one of: {', '.join(sorted(supported))}.",
        )

    try:
        probe = np.arange(16, dtype=np.float32).reshape(4, 4)
        on_gpu = ctranslate2.StorageView.from_array(probe).to_device(ctranslate2.Device.cuda)
        back = np.asarray(on_gpu.to_device(ctranslate2.Device.cpu))
    except Exception as exc:  # noqa: BLE001
        fail(f"Copying data to the GPU failed ({exc}).", DRIVER_HINT)
    if not np.array_equal(back, probe):
        fail("Data copied to the GPU came back wrong.", DRIVER_HINT)

    print(f"[setup] GPU check ok: {RUNTIME} works for Whisper ({count} device(s), {compute_type}).")


if __name__ == "__main__":
    main()
