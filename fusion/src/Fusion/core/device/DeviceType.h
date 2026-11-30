#ifndef DEVICE_TYPE_HPP
#define DEVICE_TYPE_HPP

#include <cstdint>

using DeviceIdx = std::int8_t;

enum class DeviceType : std::uint8_t {
   CPU = 0,
   CUDA = 1,
   METAL = 2,
};

constexpr DeviceType kCPU = DeviceType::CPU;
constexpr DeviceType kCUDA = DeviceType::CUDA;
constexpr DeviceType kMETAL = DeviceType::METAL;

#endif // DEVICE_TYPE_HPP
