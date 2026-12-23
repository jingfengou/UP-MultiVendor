// This is a host operation. The COCO decoder already returned FP32 NumPy rows.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {
using Boxes = py::array_t<float, py::array::c_style>;

// Match json.dumps on a Python float obtained by converting a float32 value.
// Keep the subtraction in float32, then use the shortest *double* representation.
bool append_float(std::string& dst, float value) {
    if (!std::isfinite(value)) return false;
    double x = value;
    if (std::abs(x) >= 1.e16 || (x != 0. && std::abs(x) < 1.e-4)) {
        py::gil_scoped_acquire lock;
        dst += py::repr(py::float_(x)).cast<std::string>();
        return true;
    }
    char buf[48];
    auto result = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::fixed);
    if (result.ec != std::errc{}) return false;
    dst.append(buf, result.ptr);
    if (x == std::trunc(x)) dst += ".0";
    return true;
}

std::optional<std::string> encode_boxes(const Boxes& boxes, const std::vector<int>& labels) {
    if (boxes.ndim() != 2 || boxes.shape(1) != 6 || boxes.shape(0) > 300 ||
        !boxes.dtype().is(py::dtype::of<float>()) ||
        reinterpret_cast<uintptr_t>(boxes.data()) % alignof(float)) return std::nullopt;
    const float* p = boxes.data();
    const auto rows = boxes.shape(0);
    // The model thread owns a different batch. Only the rare Python repr branch
    // touches the interpreter while encoding these immutable CPU predictions.
    py::gil_scoped_release unlock;
    std::string dst;
    dst.reserve(2 + 144 * rows);
    dst += '[';
    for (py::ssize_t i = 0; i < rows; ++i, p += 6) {
        if (!(p[5] >= 0 && p[5] <= 90) || std::trunc(p[5]) != p[5]) return std::nullopt;
        auto label = static_cast<unsigned>(p[5]);
        if (!labels.empty() && label >= labels.size()) return std::nullopt;
        if (i) dst += ", ";
        dst += "{\"bbox\": [";
        const float xywh[] = {p[0], p[1], p[2] - p[0], p[3] - p[1]};
        for (int j = 0; j < 4; ++j) {
            if (j) dst += ", ";
            if (!append_float(dst, xywh[j])) return std::nullopt;
        }
        dst += "], \"score\": ";
        if (!append_float(dst, p[4])) return std::nullopt;
        dst += ", \"class_id\": ";
        dst += std::to_string(labels.empty() ? static_cast<int>(label) : labels[label]);
        dst += '}';
    }
    dst += ']';
    return dst;
}
}  // namespace

void register_coco_output(py::module_& m) {
    m.def("encode_boxes", &encode_boxes, py::arg("boxes").noconvert(), py::arg("labels"));
}
