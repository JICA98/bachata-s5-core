#include "graphics/host_gpu/gpuMemoryBudget.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <utility>

using namespace Libs::Graphics;
namespace {
void Check(bool ok, const char *message) {
  if (!ok) {
    std::fprintf(stderr, "ImageReadbackChunkTests: %s\n", message);
    std::abort();
  }
}
uint64_t Address(const ImageInfo &info, uint32_t level, uint32_t layer,
                 uint32_t x, uint32_t y) {
  const auto &mip = info.mip_layout[level];
  const auto &block = info.tiling.block;
  const uint64_t stride =
      info.IsTiled() ? info.tiled_slice_stride : info.linear_slice_stride;
  const auto base = mip.offset + uint64_t{layer} * stride;
  if (!info.IsTiled())
    return base + (uint64_t{y} * mip.pitch + x) * info.bytes_per_block;
  const bool tail = level >= info.first_tail_level;
  const auto bx = tail ? 0u : x / block.block_width;
  const auto by = tail ? 0u : y / block.block_height;
  const auto sx = x + mip.tail_x, sy = y + mip.tail_y;
  uint32_t local = 0, phase = 0;
  Check(TileGetBlockOffset(block, sx % block.block_width,
                           sy % block.block_height, 0, local),
        "invalid in-block coordinates");
  Check(TileGetBlockXor(block, sx / block.block_width, sy / block.block_height,
                        mip.surface_z + layer, phase),
        "invalid XOR phase");
  const uint64_t columns =
      (uint64_t{mip.pitch} + block.block_width - 1) / block.block_width;
  return base + (uint64_t{by} * columns + bx) * block.block_size +
         (local ^ phase);
}
void Verify(ImageInfo info, uint64_t capacity) {
  info.data.address = 0x100000;
  uint32_t chunks = 0;
  for (uint32_t level = 0; level < info.resources.levels; ++level) {
    const auto extent = info.MipExtent(level);
    const auto width =
        (extent.width + info.tiling.texel_width - 1) / info.tiling.texel_width;
    const auto height = (extent.height + info.tiling.texel_height - 1) /
                        info.tiling.texel_height;
    for (uint32_t layer = 0; layer < info.resources.layers; ++layer) {
      for (uint32_t row = 0; row < height;) {
        ImageInfo window;
        vk::BufferImageCopy copy;
        uint32_t rows = 0;
        Check(
            info.ReadbackChunk(level, layer, row, capacity, window, copy, rows),
            "valid layout rejected");
        Check(rows && rows <= height - row && window.data.size <= capacity &&
                  window.LinearSize() <= capacity,
              "unbounded window");
        Check(copy.imageSubresource.mipLevel == level &&
                  copy.imageSubresource.baseArrayLayer == layer &&
                  copy.imageSubresource.layerCount == 1 &&
                  copy.imageOffset.y ==
                      static_cast<int32_t>(row * info.tiling.texel_height),
              "native copy lost original subresource");
        const auto offset = window.data.address - info.data.address;
        Check(offset <= info.data.size &&
                  window.data.size <= info.data.size - offset,
              "guest range escaped image");
        for (auto x : std::array{0u, width / 2, width - 1})
          for (auto y : std::array{0u, rows / 2, rows - 1}) {
            const auto source = Address(info, level, layer, x, row + y);
            const auto local = Address(window, 0, 0, x, y);
            Check(local + info.bytes_per_block <= window.data.size &&
                      source == offset + local,
                  "changed mip, layer, row or XOR address");
          }
        row += rows;
        ++chunks;
      }
    }
  }
  Check(chunks > 1, "fixture did not exercise progression");
  ImageInfo unused;
  vk::BufferImageCopy copy;
  uint32_t rows;
  Check(!info.ReadbackChunk(info.resources.levels, 0, 0, capacity, unused, copy,
                            rows),
        "out-of-range mip accepted");
  Check(!info.ReadbackChunk(0, info.resources.layers, 0, capacity, unused, copy,
                            rows),
        "out-of-range layer accepted");
  Check(!info.ReadbackChunk(0, 0, 0, 0, unused, copy, rows),
        "zero capacity accepted");
}
// Like the tiling shader: the tiled and the linear offset of an element.
std::pair<uint64_t, uint64_t> Offsets(const ImageInfo &info, uint32_t level,
                                      uint32_t x, uint32_t y, uint32_t z) {
  const auto &mip = info.mip_layout[level];
  const auto &block = info.tiling.block;
  const uint64_t columns =
      (uint64_t{mip.pitch} + block.block_width - 1) / block.block_width;
  const auto sx = x + mip.tail_x, sy = y + mip.tail_y, sz = z + mip.surface_z;
  uint32_t local = 0, phase = 0;
  Check(TileGetBlockOffset(block, sx % block.block_width,
                           sy % block.block_height, sz % block.block_depth,
                           local) &&
            TileGetBlockXor(block, sx / block.block_width,
                            sy / block.block_height, sz / block.block_depth,
                            phase),
        "invalid coordinates");
  const uint64_t slice = info.linear_slice_stride != 0
                             ? info.linear_slice_stride
                             : mip.linear_size;
  return {mip.offset + z / block.block_depth * info.tiled_slice_stride +
              (y / block.block_height * columns + x / block.block_width) *
                  block.block_size +
              (local ^ phase),
          mip.linear_offset + z * slice +
              (uint64_t{y} * mip.linear_pitch + x) * info.bytes_per_block};
}
void VerifyParts(const ImageInfo &info, uint64_t limit, size_t minimum) {
  const auto parts = info.TransferParts(info.resources.levels, limit);
  Check(parts.size() >= minimum, "image was not split");
  size_t part = 0;
  for (uint32_t level = 0; level < info.resources.levels; ++level) {
    const auto extent = info.MipExtent(level);
    const auto elements = [&](const vk::Extent3D &size) {
      return vk::Extent3D{
          (size.width + info.tiling.texel_width - 1) / info.tiling.texel_width,
          (size.height + info.tiling.texel_height - 1) /
              info.tiling.texel_height,
          size.depth};
    };
    const auto size = elements(extent);
    for (uint32_t z = 0; z < size.depth;) {
      uint32_t slices = 0;
      for (uint32_t y = 0; y < size.height; ++part) {
        Check(part < parts.size(), "a part is missing");
        const auto &[image, tiled_offset, tiled_size, linear_offset,
                     linear_size] = parts[part];
        const auto local = elements(image.MipExtent(0));
        Check(tiled_size <= limit && linear_size <= limit &&
                  tiled_offset + tiled_size <= info.data.size &&
                  linear_offset + linear_size <= info.LinearSize() &&
                  image.LinearSize() == linear_size &&
                  local.width == size.width && local.height <= size.height - y &&
                  local.depth <= size.depth - z,
              "a part is too large");
        for (auto px : std::array{0u, size.width / 2, size.width - 1})
          for (uint32_t py = 0; py < local.height; ++py)
            for (uint32_t pz = 0; pz < local.depth; ++pz) {
              const auto whole = Offsets(info, level, px, y + py, z + pz);
              const auto [tiled, linear] = Offsets(image, 0, px, py, pz);
              Check(whole.first == tiled_offset + tiled &&
                        whole.second == linear_offset + linear &&
                        tiled + info.bytes_per_block <= tiled_size &&
                        linear + info.bytes_per_block <= linear_size,
                    "a part has other addresses than the image");
            }
        y += local.height;
        slices = local.depth;
      }
      z += slices;
    }
  }
  Check(part == parts.size(), "too many parts");
}
void VerifyLayers(const ImageInfo &info, uint32_t first, uint32_t count) {
  const auto part = info.Layers(first, count);
  Check(part && part->resources.layers == count &&
            part->resources.levels == info.resources.levels &&
            part->data.size <= info.data.size / info.resources.layers * count &&
            part->LinearSize() <= info.LinearSize() &&
            (count == info.resources.layers ||
             part->LinearSize() < info.LinearSize() / info.resources.layers *
                                      (count + 1)),
        "layers were not separated");
  const auto base = part->data.address - info.data.address;
  for (uint32_t level = 0; level < info.resources.levels; ++level) {
    const auto extent = info.MipExtent(level);
    const auto width =
        (extent.width + info.tiling.texel_width - 1) / info.tiling.texel_width;
    const auto height = (extent.height + info.tiling.texel_height - 1) /
                        info.tiling.texel_height;
    for (uint32_t z = 0; z < count; ++z)
      for (auto x : std::array{0u, width / 2, width - 1})
        for (uint32_t y = 0; y < height; ++y) {
          const auto whole = Offsets(info, level, x, y, first + z);
          const auto [tiled, linear] = Offsets(*part, level, x, y, z);
          Check(whole.first == base + tiled &&
                    tiled + info.bytes_per_block <= part->data.size &&
                    linear + info.bytes_per_block <= part->LinearSize(),
                "separated layers have other addresses than the image");
        }
  }
}
ImageInfo Make(Prospero::BufferFormat format, Prospero::TileMode mode,
               uint32_t width, uint32_t height, uint32_t levels,
               uint32_t layers, uint32_t depth = 0) {
  ImageInfo info;
  if (depth != 0)
    info.type = Prospero::ImageType::kColor3D;
  info.guest_format = format;
  info.extent = vk::Extent3D{width, height, depth != 0 ? depth : 1};
  info.tile_mode = mode;
  info.resources = {levels, layers};
  info.UpdateSize();
  return info;
}
} // namespace
void VerifyLevels(const ImageInfo &info, uint32_t first) {
  const auto part = info.LevelsFrom(first);
  Check(part && part->resources.levels == info.resources.levels - first &&
            part->resources.layers == info.resources.layers &&
            part->data.address == info.data.address &&
            (first == 0 ? part->data.size <= info.data.size
                        : part->data.size < info.data.size) &&
            part->LinearSize() <= info.LinearSize(),
        "levels were not separated");
  const auto copies = part->BufferCopies();
  for (uint32_t level = first; level < info.resources.levels; ++level) {
    const auto extent = info.MipExtent(level);
    Check(part->MipExtent(level - first) == extent &&
              copies[level - first].imageSubresource.mipLevel == level - first &&
              copies[level - first].imageExtent.width == extent.width,
          "separated levels have another size");
    const auto width =
        (extent.width + info.tiling.texel_width - 1) / info.tiling.texel_width;
    const auto height = (extent.height + info.tiling.texel_height - 1) /
                        info.tiling.texel_height;
    for (uint32_t z = 0; z < info.resources.layers; ++z)
      for (auto x : std::array{0u, width / 2, width - 1})
        for (uint32_t y = 0; y < height; ++y) {
          const auto whole = Offsets(info, level, x, y, z);
          const auto [tiled, linear] = Offsets(*part, level - first, x, y, z);
          Check(whole.first == tiled &&
                    tiled + info.bytes_per_block <= part->data.size &&
                    linear + info.bytes_per_block <= part->LinearSize(),
                "separated levels have other addresses than the image");
        }
  }
}

int main() {
  using namespace GpuBudget;
  for (auto mode :
       {Prospero::TileMode::kStandard256B, Prospero::TileMode::kStandard4KB,
        Prospero::TileMode::kStandard64KB, Prospero::TileMode::kPrt,
        Prospero::TileMode::kRenderTarget}) {
    for (auto format :
         {Prospero::BufferFormat::k8UNorm, Prospero::BufferFormat::k16UNorm,
          Prospero::BufferFormat::k32Float, Prospero::BufferFormat::k32_32Float,
          Prospero::BufferFormat::k32_32_32_32Float,
          Prospero::BufferFormat::kBc1UNorm}) {
      TileTextureBlockLayout block;
      if (!TileGetTextureBlockLayout(format, mode, false, block))
        continue;
      auto info = Make(format, mode, 1031, 521, 10, 3);
      const uint64_t columns =
          (uint64_t{info.mip_layout[0].pitch} + block.block.block_width - 1) /
          block.block.block_width;
      Verify(info, columns * block.block.block_size * 2);
      VerifyParts(info, columns * block.block.block_size * 2, 11);
      VerifyParts(info, info.data.size, 10);
      VerifyLayers(info, 0, 1);
      VerifyLayers(info, 1, 2);
      VerifyLayers(info, 2, 1);
      Check(!info.Layers(2, 2) && !info.Layers(3, 1) && !info.Layers(0, 0),
            "layers outside of the image accepted");
      for (auto first : {0u, 1u, 4u, 9u})
        VerifyLevels(info, first);
      Check(!info.LevelsFrom(10), "levels outside of the image accepted");
    }
  }
  Verify(Make(Prospero::BufferFormat::k32Float,
              Prospero::TileMode::kStandard64KB, 8192, 8192, 1, 1),
         kWrittenChunkBytes);
  Verify(Make(Prospero::BufferFormat::k32Float, Prospero::TileMode::kLinear,
              8192, 8192, 1, 1),
         kWrittenChunkBytes);
  Verify(Make(Prospero::BufferFormat::k32Float, Prospero::TileMode::kLinear,
              1031, 521, 10, 3),
         64 * 1024);
  for (auto mode :
       {Prospero::TileMode::kStandard4KB, Prospero::TileMode::kStandard64KB,
        Prospero::TileMode::kPrt}) {
    for (auto format :
         {Prospero::BufferFormat::k8UNorm, Prospero::BufferFormat::k32Float,
          Prospero::BufferFormat::k32_32_32_32Float}) {
      TileTextureBlockLayout block;
      if (!TileGetTextureBlockLayout(format, mode, true, block))
        continue;
      const auto volume = Make(format, mode, 260, 516, 4, 1, 70);
      VerifyParts(volume, volume.data.size / 5, 5);
      Check(!volume.Layers(0, 1), "a volume has no layers");
      // Half of the rows of one layer of blocks, whose linear slices are apart.
      VerifyParts(volume,
                  volume.mip_layout[0].linear_size *
                      (volume.tiling.block.block_depth * 2 - 1) / 2,
                  8);
    }
  }
  auto shadows = ImageInfo{};
  shadows.guest_format = Prospero::BufferFormat::k32Float;
  shadows.pixel_format = vk::Format::eD32Sfloat;
  shadows.tile_mode = Prospero::TileMode::kDepth;
  shadows.extent = vk::Extent3D{4096, 4096, 1};
  shadows.resources = {1, 5};
  shadows.UpdateSize();
  VerifyParts(shadows, (128ull << 20) - 64, 5);
  VerifyParts(shadows, (256ull << 20) - 64, 2);
  Check(shadows.TransferParts(1, 1024).empty(), "impossible limit accepted");
  std::puts("ImageReadbackChunkTests: ok");
}
