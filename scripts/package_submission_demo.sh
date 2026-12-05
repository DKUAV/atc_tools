#!/usr/bin/env bash
# Assemble the Linux x86-64 student package from native SDK releases.
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: $0 AIP_SDK.tar.gz ONNXRUNTIME_CPU_SDK.tar.gz YOLO26N.onnx OUTPUT.tar.gz" >&2
    exit 2
fi

repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
demo="$repo/examples/cpp_processing"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
release="$stage/atc-demo"
mkdir -p "$release/sdk/aip" "$release/sdk/onnxruntime" "$release/sdk/include"

# Copy the student project and then stage the prebuilt SDKs
cp -R "$demo/src" "$demo/data" "$release/"
cp "$demo/CMakeLists.txt" "$demo/Dockerfile" "$demo/README.md" "$demo/pack_data.sh" "$release/"
cp "$repo/include/atc_submission_v1.h" "$repo/include/atc_submission_v2.h" "$release/sdk/include/"
cp "$3" "$release/model.onnx"
tar -xzf "$1" -C "$release/sdk/aip"

# Accept an SDK archive with its files at the root or under one release prefix
tar -xzf "$2" -C "$stage"
if [[ -f "$stage/include/onnxruntime_cxx_api.h" ]]; then
    ort="$stage"
else
    ort=("$stage"/onnxruntime-linux-x64-*)
    if [[ ${#ort[@]} -ne 1 || ! -d "${ort[0]}" ]]; then
        echo "Expected a Linux x64 ONNX Runtime SDK archive." >&2
        exit 1
    fi
fi
cp -a "${ort[0]}/include" "${ort[0]}/lib" "$release/sdk/onnxruntime/"
for notice in LICENSE ThirdPartyNotices.txt VERSION_NUMBER; do
    if [[ -f "${ort[0]}/$notice" ]]; then
        cp "${ort[0]}/$notice" "$release/sdk/onnxruntime/"
    fi
done

# Fail early for a wrong or incomplete SDK
for sdk_file in \
    aip/include/ascend_inference_process/vision.h \
    aip/lib/libaip_vision.so aip/lib/libaip_logger.so \
    onnxruntime/include/onnxruntime_cxx_api.h onnxruntime/lib/libonnxruntime.so; do
    if [[ ! -f "$release/sdk/$sdk_file" ]]; then
        echo "The SDK archive is missing $sdk_file." >&2
        exit 1
    fi
done
if [[ -n $(find "$release/sdk" -name '*.a' -print -quit) ]]; then
    echo "The student SDKs must contain shared libraries only." >&2
    exit 1
fi
if [[ -n $(find "$release/sdk" -name 'libopencv*.so*' -print -quit) ]]; then
    echo "Install OpenCV through the demo Dockerfile. Use SDK archives without OpenCV libraries." >&2
    exit 1
fi
if [[ -n $(find "$release/sdk/onnxruntime" \( \
    -name 'libonnxruntime_providers_cuda.so*' -o \
    -name 'libonnxruntime_providers_tensorrt.so*' -o \
    -name 'libonnxruntime_providers_rocm.so*' -o \
    -name 'libonnxruntime_providers_migraphx.so*' \
    \) -print -quit) ]]; then
    echo "Use the Linux x64 ONNX Runtime CPU SDK for the student package." >&2
    exit 1
fi

# Record the SDK inputs independently from their distribution filenames
printf '%s\n' "$(sha256sum < "$1" | cut -d ' ' -f 1)" > "$release/sdk/aip/sdk.sha256"
printf '%s\n' "$(sha256sum < "$2" | cut -d ' ' -f 1)" > "$release/sdk/onnxruntime/sdk.sha256"
tar -C "$stage" -czf "$4" atc-demo
