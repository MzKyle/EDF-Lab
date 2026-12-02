#include "pipeline.hpp"

#include <windows.h>
#include <bcrypt.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <fstream>
#include <cstring>
#include <string>

namespace pollen {
namespace {
constexpr uint64_t max_file_bytes = 96ull << 20;

cv::Size read_dimensions(const std::vector<uint8_t> &data) {
    constexpr uint8_t png[] = {137, 80, 78, 71, 13, 10, 26, 10};
    if (data.size() >= 24 && std::memcmp(data.data(), png, sizeof(png)) == 0 &&
        std::memcmp(data.data() + 12, "IHDR", 4) == 0) {
        const auto u32 = [&](size_t at) {
            return (uint32_t(data[at]) << 24) | (uint32_t(data[at + 1]) << 16) |
                   (uint32_t(data[at + 2]) << 8) | uint32_t(data[at + 3]);
        };
        return {int(std::min(u32(16), 16385u)), int(std::min(u32(20), 16385u))};
    }
    if (data.size() >= 4 && data[0] == 0xff && data[1] == 0xd8) {
        const auto u16 = [&](size_t at) { return int(data[at]) * 256 + data[at + 1]; };
        size_t at = 2;
        while (at + 3 < data.size() && data[at++] == 0xff) {
            while (at < data.size() && data[at] == 0xff)
                ++at;
            if (at + 2 >= data.size())
                break;
            const uint8_t marker = data[at++];
            const int length = u16(at);
            if (marker == 0xda || marker == 0xd9 || length < 2 || size_t(length) > data.size() - at)
                break;
            if (marker >= 0xc0 && marker <= 0xcf && marker != 0xc4 && marker != 0xc8 && marker != 0xcc && length >= 8)
                return {u16(at + 5), u16(at + 3)};
            at += length;
        }
    }
    throw std::invalid_argument("Native v1 expects a JPEG or PNG with a valid size header");
}

struct Sha256 {
    BCRYPT_ALG_HANDLE handle = nullptr;
    Sha256() {
        if (BCryptOpenAlgorithmProvider(&handle, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0)
            throw std::runtime_error("Could not initialize SHA-256");
    }
    ~Sha256() { BCryptCloseAlgorithmProvider(handle, 0); }
};

void verify(const char *expected, std::vector<uint8_t> &data, const std::string &path) {
    if (!expected)
        return;
    static const Sha256 sha;
    std::array<uint8_t, 32> digest{};
    BCRYPT_HASH_HANDLE handle = nullptr;
    if (BCryptCreateHash(sha.handle, &handle, nullptr, 0, nullptr, 0, 0) < 0)
        throw std::runtime_error("Could not create SHA-256 state for " + path);
    const auto fed = BCryptHashData(handle, data.data(), ULONG(data.size()), 0);
    const auto finalized = BCryptFinishHash(handle, digest.data(), ULONG(digest.size()), 0);
    BCryptDestroyHash(handle);
    if (fed < 0 || finalized < 0)
        throw std::runtime_error("SHA-256 failed for " + path);
    constexpr char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < digest.size(); ++i) {
        const auto equal = [](char digit, char value) {
            return digit == value || (digit >= 'a' && digit <= 'f' && digit - 'a' + 'A' == value);
        };
        if (!equal(hex[digest[i] >> 4], expected[2 * i]) || !equal(hex[digest[i] & 15], expected[2 * i + 1]))
            throw std::runtime_error("Input SHA-256 mismatch for " + path);
    }
}
} // namespace

Plane decode_frame(const PollenEdfFrameV1 &input, uint64_t pixel_limit, TaskStats &stats) {
    const std::string path(input.path_utf8);
    std::vector<uint8_t> data;
    {
        Timer timer{stats.times[POLLEN_READ]};
        std::ifstream stream(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
        const auto length = stream.tellg();
        if (length <= 0 || uint64_t(length) > max_file_bytes)
            throw std::runtime_error("Missing, empty or oversized input " + path);
        data.resize(size_t(length));
        stream.seekg(0);
        if (!stream.read(reinterpret_cast<char *>(data.data()), std::streamsize(data.size())))
            throw std::runtime_error("Could not read " + path);
        stats.input_bytes += data.size();
    }
    {
        Timer timer{stats.times[POLLEN_HASH]};
        verify(input.sha256_hex, data, path);
    }
    Plane plane;
    {
        Timer timer{stats.times[POLLEN_DECODE]};
        const auto size = read_dimensions(data);
        if (size.empty() || size.width > 16384 || size.height > 16384 || area(size) > pixel_limit)
            throw std::invalid_argument("Frame dimensions exceed the Native v1 memory or image limits at " + path);
        plane.color = cv::imdecode(data, cv::IMREAD_ANYDEPTH | cv::IMREAD_ANYCOLOR);
        if (plane.color.empty() || (plane.color.depth() != CV_8U && plane.color.depth() != CV_16U))
            throw std::runtime_error("Expected an unsigned 8- or 16-bit image at " + path);
        if (area(plane.color.size()) != area(size))
            throw std::runtime_error("Decoded dimensions disagree with the image header at " + path);
    }
    {
        Timer timer{stats.times[POLLEN_GRAYSCALE]};
        if (plane.color.depth() == CV_16U)
            plane.color.convertTo(plane.color, CV_8U, 255.0 / 65535);
        if (plane.color.channels() == 1)
            cv::cvtColor(plane.color, plane.color, cv::COLOR_GRAY2BGR);
        if (plane.color.channels() == 4)
            cv::cvtColor(plane.color, plane.color, cv::COLOR_BGRA2BGR);
        if (plane.color.type() != CV_8UC3)
            throw std::runtime_error("Unsupported channels at " + path);
        cv::cvtColor(plane.color, plane.gray, cv::COLOR_BGR2GRAY);
    }
    return plane;
}

void save_png(const std::filesystem::path &path, const cv::Mat &image, Times &times) {
    std::vector<uint8_t> bytes;
    {
        Timer timer{times[POLLEN_ENCODE]};
        if (!cv::imencode(".png", image, bytes, {cv::IMWRITE_PNG_COMPRESSION, 1}))
            throw std::runtime_error("PNG encoding failed");
    }
    {
        Timer timer{times[POLLEN_WRITE]};
        const HANDLE file = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
            throw std::runtime_error("Could not open output " + path.u8string());
        DWORD written = 0;
        const bool saved = WriteFile(file, bytes.data(), DWORD(bytes.size()), &written, nullptr) &&
                           written == bytes.size() && FlushFileBuffers(file);
        const bool closed = CloseHandle(file);
        if (!saved || !closed)
            throw std::runtime_error("Could not write " + path.u8string());
    }
}
} // namespace pollen
