// Zero-copy PyTorch CUDA tensor wrapper for reserved CUDA VMM addresses.
// `torch::from_blob` calls `cudaPointerGetAttributes`, which rejects unmapped
// `cuMemAddressReserve` ranges; constructing `c10::Storage` + `TensorImpl` directly
// exposes the reserved VA range to PyTorch and Triton kernels without copies.

#include <torch/extension.h>
#include <c10/core/Storage.h>
#include <c10/core/TensorImpl.h>
#include <vector>

static at::Tensor make_cuda_view(
    uint64_t ptr,
    const std::vector<int64_t>& shape,
    c10::ScalarType dtype,
    int device
) {
    size_t nbytes = c10::elementSize(dtype);
    for (auto d : shape) {
        nbytes *= static_cast<size_t>(d);
    }
    c10::Device dev(c10::DeviceType::CUDA, static_cast<c10::DeviceIndex>(device));
    c10::DataPtr data_ptr(reinterpret_cast<void*>(ptr), nullptr, [](void*) {}, dev);
    c10::Storage storage(c10::Storage::use_byte_size_t(), nbytes, std::move(data_ptr), nullptr, false);
    auto impl = c10::make_intrusive<c10::TensorImpl>(
        std::move(storage),
        c10::DispatchKeySet(c10::DispatchKey::CUDA),
        caffe2::TypeMeta::fromScalarType(dtype)
    );
    std::vector<int64_t> strides(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    impl->set_sizes_and_strides(shape, strides);
    return at::Tensor(std::move(impl));
}

at::Tensor from_ptr_bf16(uint64_t ptr, std::vector<int64_t> shape, int device) {
    return make_cuda_view(ptr, shape, at::kBFloat16, device);
}

at::Tensor from_ptr_u8(uint64_t ptr, std::vector<int64_t> shape, int device) {
    return make_cuda_view(ptr, shape, at::kByte, device);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("from_ptr_bf16", &from_ptr_bf16);
    m.def("from_ptr_u8", &from_ptr_u8);
}
