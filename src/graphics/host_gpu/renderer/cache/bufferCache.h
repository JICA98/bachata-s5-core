#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_

#include "common/abi.h"
#include "common/guestFaultWitness.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/perfWaits.h"
#include "common/slotVector.h"
#include "kernel/addressFold.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "kernel/addressLayout.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/faultManager.h"
#include "graphics/host_gpu/renderer/cache/meshEmulationRing.h"
#include "graphics/host_gpu/renderer/cache/meshMergeTable.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/pipeline/walkReader.h"
#include "graphics/host_gpu/renderer/demonsIndirectWitnessPolicy.h"
#include "graphics/host_gpu/renderer/demonsReadbackLead.h"
#include "graphics/host_gpu/renderer/ExactWriterTickMap.h"
#include "graphics/host_gpu/renderer/cache/ColorMetadataFillProof.h"
#include "graphics/host_gpu/renderer/ExactSmallProducerRead.h"
#include "graphics/host_gpu/renderer/NativeProducerInputProof.h"
#include "graphics/host_gpu/renderer/demonsSamplerWitness.h"
#include "graphics/host_gpu/renderer/LocalDirtyProofEpoch.h"
#include "graphics/host_gpu/renderer/UntouchedSrtRegions.h"

#include <atomic>
#include <map>
#include <mutex>
#include <unordered_map>
#include <shared_mutex>

#include "common/fastSharedMutex.h"
#include <memory>
#include <span>
#include <utility>
#include <vector>
#include <nlohmann/json_fwd.hpp>

namespace Libs::Graphics {

struct GraphicContext;
struct NativeSrtSnapshot;
struct NativeSrtWord;
class CommandScheduler;
class TextureCache;
namespace DemonsNativeBufferClear { struct Bindings; }

using BufferId = Common::SlotId;
inline constexpr BufferId NULL_BUFFER_ID {0};

class BufferCache {
public:
	static constexpr uint32_t CACHING_PAGEBITS  = 14;
	static constexpr uint64_t CACHING_PAGESIZE  = uint64_t {1} << CACHING_PAGEBITS;
	static constexpr size_t   kStreamHistoryMax = 65536; // KYTY_STREAM_PROMOTE entries before a reset
	static constexpr uint64_t CACHING_NUMPAGES  = (LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemorySize) >> CACHING_PAGEBITS;
	// GPU-computed V# stores use a separate dirty bitmap, away from ordinary read faults.
	static constexpr uint64_t FAULT_BITMAP_WORDS = CACHING_NUMPAGES / 32u;
	static constexpr uint64_t BDA_WRITE_BITMAP_WORD = FAULT_BITMAP_WORDS;
	static constexpr uint64_t BDA_DROPPED_WRITES_WORD = 2u * FAULT_BITMAP_WORDS;
	static constexpr uint64_t BDA_WRITES_FAULT_BUFFER_SIZE =
	    (BDA_DROPPED_WRITES_WORD + 1u) * sizeof(uint32_t);
	static constexpr uint64_t BDA_PAGETABLE_SIZE =
	    CACHING_NUMPAGES * sizeof(vk::DeviceAddress);

	static constexpr uint64_t PageIndex(uint64_t address) {
		return (address < LOWER_ADDRESS_SIZE
		            ? address
		            : address - LibKernel::Memory::kExtendedMemoryBase + LOWER_ADDRESS_SIZE) >>
		       CACHING_PAGEBITS;
	}
	static constexpr uint64_t GuestAddress(uint64_t offset) {
		return offset < LOWER_ADDRESS_SIZE
		           ? offset
		           : offset - LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemoryBase;
	}

	BufferCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	            TextureCache& texture_cache);
	~BufferCache();
	KYTY_CLASS_NO_COPY(BufferCache);

	void                   InvalidateMemory(uint64_t vaddr, uint64_t size);
	// --fault-window: after a CPU write fault, also make the clean tracked pages of the
	// surrounding window writable (see MemoryTracker::MarkCleanPagesCpuModified).
	uint32_t               OpenWriteWindow(uint64_t vaddr, uint64_t size) {
		const uint64_t folded  = Kernel::AddressFold::Fold(vaddr);
		const uint32_t changed = m_memory_tracker.MarkCleanPagesCpuModified(folded, size);
		if (changed != 0u && m_stream_overlays.MayOverlap(folded, size)) {
			InvalidateCleanStreamOverlays(folded, size);
		}
		return changed;
	}
	void                   ReadMemory(uint64_t vaddr, uint64_t size, bool is_write = false);
	// Back-thread-safe preparation before writing an EOP label to guest memory: avoids
	// SendCommandSync deadlock if a page ever became GPU-modified before a queued R_RELEASE_MEM.
	void                   PrepareCpuWriteOnBack(uint64_t folded, uint64_t size);
	[[nodiscard]] bool     MayHaveStreamOverlay(uint64_t addr, uint64_t size) const noexcept {
		return m_stream_overlays.MayOverlap(addr, size);
	}
	// Serial SRT only. Reads completed native bytes while preserving backing
	// and page ownership. Opt-ins allow atom-aligned invalidation and an earlier
	// submitted writer wait when the rest of the page needs a newer tick.
	[[nodiscard]] bool TryReadShaderBytesBeforePagePublication(uint64_t vaddr, void* data, uint64_t size,
	                                                          bool allow_wait = true, bool mixed_trial = false);
	[[nodiscard]] std::shared_ptr<const NativeSrtSnapshot> CaptureNativeShaderTable(uint64_t vaddr,
	                                                                              uint64_t size);
	[[nodiscard]] bool CanCaptureNativeShaderWord(uint64_t address);
    DemonsSamplerWitness::Ticket BeginHotSamplerWitness(uint64_t target);
    void CaptureHotSamplerWitness(DemonsSamplerWitness::Ticket ticket,const ExactSmallProducer::Shape& shape,
        const std::array<vk::DescriptorBufferInfo,3>& bound,const std::array<uint32_t,3>& adjustments);
    void ReportHotSamplerArm(DemonsSamplerWitness::Ticket ticket,const char* reason);
    void NoteHotSamplerRead(uint64_t address,const char* refusal,const ProducerSamplerDomain::Samplers& raw);
    void NoteHotSamplerPublication(uint64_t address,const void* data,uint64_t bytes);
    void InvalidateHotSamplerWitness(uint64_t address,uint64_t bytes,const char* reason);
    void WatchExactProducerInputs(const ExactSmallProducer::Shape& shape);
    [[nodiscard]] bool CopyExactProducerInput(uint64_t address, uint64_t bytes,
        const vk::DescriptorBufferInfo& bound, uint32_t adjustment, std::span<uint32_t> output);
    [[nodiscard]] bool ArmExactProducer(const ExactSmallProducer::Shape& shape,
        std::span<const uint32_t> source,std::span<const uint32_t> params,
        ExactSmallProducer::MappingStamp mapping,const vk::DescriptorBufferInfo& bound,
        uint32_t adjustment,const ExactSmallProducer::SourceAvailability& availability = {},
        bool canonical_period796 = false);
    // Lazy mirror for large copies of ExactSmallProducer::Shader (e.g., 4 MiB 0x207b00000)
    // and inline-snapshotted mirror for small copies (<= 256 words, e.g., 0x20fa7f200),
    // serving CPU SRT reads without GPU timeline waits.
    [[nodiscard]] bool ArmLargeExactCopy(uint64_t src_addr, uint64_t dst_addr,
                                         uint32_t src_words, uint32_t dst_words,
                                         uint32_t count, uint32_t period, uint64_t writer_tick,
                                         std::span<const uint32_t> small_src_snapshot = {});
    [[nodiscard]] bool TryReadLargeExactCopy(uint64_t address, void* data, uint64_t bytes);
    // Render-pass-preserving host-coherent stream overlay bypass for ExactSmallProducer::Shader:
    // executes small word copies on the CPU into an immutable SmallReadStream slice without
    // ending the active Vulkan render pass, serving subsequent read-only ObtainBuffer calls
    // directly from the stream and flushing coalesced backing copies before submit / BDA / writes.
    [[nodiscard]] bool TryBypassExactSmallProducer(uint64_t src_addr, uint64_t dst_addr,
                                                   uint64_t par_addr, uint32_t src_words,
                                                   uint32_t dst_words, uint32_t thread_group_x);
    [[nodiscard]] bool TryBypassSmallFillProducer(uint64_t srt_addr,
                                                  std::span<const uint32_t> expected_vsharp,
                                                  uint32_t thread_group_x);
    [[nodiscard]] bool TryReadStreamOverlay(uint64_t address, void* data, uint64_t bytes);
    void               FlushStreamOverlays(uint64_t vaddr, uint64_t size, bool invalidate_cpu_copy);
    void               FlushAllStreamOverlaysForSubmit();
    [[nodiscard]] const char* ExplainLargeCopyMiss(uint64_t address, uint64_t bytes,
                                                   uint64_t expected_writer) const;
    [[nodiscard]] bool TryReadExactProducer(uint64_t address, void* data, uint64_t bytes,
                                            uint64_t shader,bool ordinary_matrix_run=false);
    // SRT-only immutable source bytes, never guest backing or a native
    // ownership transfer. Valid until the next serial renderer mutation.
    [[nodiscard]] const uint8_t* ExactProducerMirrorBytes(uint64_t address,uint64_t bytes,
        ExactSmallProducer::MappingStamp* stamp=nullptr);
    [[nodiscard]] bool CanCaptureCurrentMatrixLeaf(uint64_t address);
    [[nodiscard]] bool GetProducerSamplerMirror(uint64_t address, ProducerSamplerDomain::Samplers& output);
    [[nodiscard]] uint64_t GetProducerWritableCandidate(uint64_t address, std::array<uint32_t, 4>& expected);
    [[nodiscard]] const char* PrepareNativeDsBufferClear(uint64_t address, uint64_t root, uint64_t counts,
                                                         DemonsNativeBufferClear::Bindings& bindings);
	// Proof only: an additional conservative writable binding preserves every byte.
	[[nodiscard]] bool CanPreserveDeferredBuffer(uint64_t address,uint64_t size);
	[[nodiscard]] std::shared_ptr<const NativeSrtSnapshot> CaptureNativeShaderWords(
	    std::span<const uint32_t> flat, std::span<const NativeSrtWord> words);
	// Back-thread resolution of Front-staged deferred SRT leaf words: copies GPU-dirty words
	// directly via vkCmdUpdateBuffer + vkCmdCopyBuffer, and patches any CPU-readable words into
	// `patched_flat` (returning null if every word is CPU-readable so caller uses NativeUpload).
	[[nodiscard]] std::shared_ptr<const NativeSrtSnapshot> CaptureDeferredNativeShaderWords(
	    std::span<const uint32_t> flat, std::span<const NativeSrtWord> words,
	    std::vector<uint32_t>& patched_flat);
	// KYTY_GUEST_READ_WAIT (live knob guest_rb; default on for Android, =0 opts out): a guest
	// thread's read fault waits for the GPU writer of the page itself, so the GPU thread only
	// copies the bytes (see ReadMemory).
	static void SetGuestReadWait(bool enabled);
	[[nodiscard]] static bool GuestReadWaitStartValue();
	[[nodiscard]] Buffer&  GetBuffer(BufferId id) { return m_slot_buffers[id]; }
	// KytyPC 5570e3e5: DMA/BDA shader reads must not see unmapped cache
	// pages as zeros when the guest memory is actually committed.
	// Returns the number of newly materialized cache pages.
	[[nodiscard]] uint32_t MakeResident(uint64_t vaddr, uint64_t size);
	[[nodiscard]] BufferId FindBuffer(uint64_t vaddr, uint64_t size);
    [[nodiscard]] Buffer* PeekVertexProducerBuffer(uint64_t address,uint64_t size);
    // F-only diagnostics. Both state and reference use existing owners only;
    // no FindBuffer/ObtainBuffer/upload/publication is initiated by the query.
    [[nodiscard]] nlohmann::json IndirectWitnessState(uint64_t address,uint64_t bytes);
    [[nodiscard]] nlohmann::json IndirectWitnessReference(uint64_t address,uint64_t bytes);
    struct IndirectWitnessReadback {
        std::unique_ptr<Buffer> download;
        DemonsIndirectWitnessPolicy::CollectionBarrier barrier;
        std::array<bool,3> native{};
    };
    [[nodiscard]] nlohmann::json QueueIndirectWitnessReference(uint64_t address,uint64_t bytes,
        IndirectWitnessReadback& readback,uint32_t child);
    void CollectIndirectWitnessReferences(IndirectWitnessReadback& readback,nlohmann::json& records,
        const char* reference_key="reference");
    void IndirectWitnessTransfer(const char* path,const char* phase,uint64_t destination,
        uint64_t source,uint64_t bytes,uint64_t value=0);
	// For an opted-in shader storage write that aliases a GPU-authored image,
	// preserve its existing texels on the GPU before the writer takes ownership.
	// Returns false when no safe full-copy path exists, retaining legacy handling.
	[[nodiscard]] bool PreserveGpuImageForWrite(Buffer& target, uint64_t address,
	                                            uint64_t size);
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBuffer(uint64_t vaddr, uint64_t size,
	                                                        bool     is_written,
	                                                        bool     is_texel_buffer = false,
	                                                        BufferId id              = {});
	[[nodiscard]] StreamBuffer&                GetUtilityBuffer(MemoryUsage usage) noexcept {
		switch (usage) {
			case MemoryUsage::Upload: return m_staging_buffer;
			case MemoryUsage::Stream: return m_stream_buffer;
			case MemoryUsage::Download: return m_download_buffer;
			case MemoryUsage::DeviceLocal: return m_device_buffer;
		}
		EXIT("BufferCache: invalid utility-buffer usage\n");
	}
	// Mesh emulation output ring, created on the first emulated mesh draw.
	[[nodiscard]] MeshEmulationRing& GetMeshEmulationRing();
	// KYTY_MESH_MERGE: the per-dispatch tables of merged emulated mesh draws.
	[[nodiscard]] MeshMergeTable& GetMeshMergeTable();
	// Device-loss diagnostics: logs the buffers containing or near each address.
	void DescribeFaultAddresses(std::span<const uint64_t> addresses) const;
	// KYTY_MESH_BOUNDS: logs the emulated mesh stage's recorded violations (GPU fatal hook).
	void DumpMeshBoundsLog() const;
	// --gpu-indirect fixed-up draw records, created on the first GPU indirect draw.
	[[nodiscard]] MeshEmulationRing& GetIndirectDrawRing();
	[[nodiscard]] const Buffer* GetGdsBuffer() const noexcept { return &m_gds_buffer; }
	// The current BDA page table (KYTY_BDA_TABLE): it can be replaced by a larger one when it grows,
	// so callers take it when they record the binding (RenderExecutor::RecordBindings).
	[[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept { return m_bda_pagetable_buffer.get(); }
	// Guest GPU mapping high-water (RenderContext::MapMemory, any thread): the table grows to cover
	// it at the next PrepareBda, before any draw binds it.
	void NoteMappedEnd(uint64_t vaddr, uint64_t size) noexcept;
	// GPU thread, before a BDA draw or dispatch prepares its bindings.
	void GrowBdaTableToMapped();
	[[nodiscard]] Buffer* GetFaultBuffer() noexcept { return m_fault_manager.GetFaultBuffer(); }
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBufferForImage(uint64_t vaddr, uint64_t size);
	void FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds);
	void CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
	                bool src_gds);
	// Cache-index and exact dirty-range queries require GPU-thread serialization.
	[[nodiscard]] bool IsRegionRegistered(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	// While an asynchronous GPU readback is awaiting publication, the exact
	// GPU-dirty ledger may be empty even though guest backing is still stale.
	[[nodiscard]] bool HasPendingBackingPublication(uint64_t vaddr, uint64_t size) const;
	[[nodiscard]] bool HasAnyPendingBackingPublication() const noexcept {
		return m_has_pending_publications.load(std::memory_order_acquire);
	}
	// Bumped whenever bytes become GPU-written (GPU thread): a page seen without GPU-written
	// bytes stays so while this is unchanged.
	[[nodiscard]] uint64_t UnregisterEpoch() const noexcept { return m_unregister_epoch; }
	// Globally unique proof epoch, invalidated by every dirty-range expansion.
	[[nodiscard]] uint64_t DirtyTopologyEpoch() const { return m_dirty_gap_epoch.load(std::memory_order_acquire); }
	[[nodiscard]] static bool LocalDirtyProofEnabled();
	[[nodiscard]] static bool LocalDirtyGapEnabled();
    [[nodiscard]] bool NeverTouchedForSrt(uint64_t address,uint64_t bytes) const {
        return UntouchedSrtRegions::Enabled() && m_untouched_srt.NeverTouched(address,bytes);
    }
	[[nodiscard]] uint64_t DirtyProofEpoch(uint64_t page) const { return m_local_dirty_epoch.ForPage(page); }
	[[nodiscard]] uint64_t GpuDirtyGeneration() const {
		return m_gpu_dirty_generation.load(std::memory_order_acquire);
	}
	// Prepare-worker SRT walks (pipeline/walkReader.h): every range that becomes GPU-written is
	// also noted in `journal` (null: none). GPU thread.
	void SetWalkJournal(WalkReader::WriteJournal* journal) { m_walk_journal = journal; }
	// Publishes the current GPU-modified ranges as a worker view when the journal moved. GPU thread.
	void PublishWalkView(WalkReader::ViewPublisher& publisher) const;
	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	// Image data that the caller read from guest memory, in a buffer for the GPU.
	[[nodiscard]] std::pair<Buffer*, uint64_t> StageImageData(std::span<const uint8_t> data);
    [[nodiscard]] bool TryKnownColorMetadataByte(uint64_t address, uint64_t bytes, uint8_t& code,
                                                  bool legacy_buffer_only=false);
    void RecordComputeColorZero(uint64_t address,uint64_t bytes,vk::Buffer bound,uint64_t offset,
                               uint64_t recorded_tick,uint64_t shader,uint32_t value=0);
    [[nodiscard]] bool TryExpandCertifiedColorZero(uint64_t address,uint64_t bytes,bool expand=true);
    [[nodiscard]] bool TryOverwriteCompletedFlipLabel(uint64_t guest,uint32_t value);
    [[nodiscard]] bool TryReadCleanColorMetadataByte(uint64_t address, uint8_t& code);
    [[nodiscard]] bool TryReadCleanColorMetadataWord(uint64_t address,uint32_t& word);
    [[nodiscard]] bool TryReadCompletedColorMetadataWord(uint64_t address,uint32_t& word);
    [[nodiscard]] bool TryReadMeasuredIndirectSrt(uint64_t address,void* data,uint64_t bytes, bool ordinary_scalar, bool completed_run=false, bool indirect_record=false);
    [[nodiscard]] bool TryProveDifferentColorMetadataBytes(uint64_t address,uint64_t bytes,uint8_t first);
    [[nodiscard]] bool TryProveColorMetadataNoClear(uint64_t address,uint64_t bytes,uint32_t decode_mask);
    // Sampled diagnostics only; never submits or reads unresolved GPU data.
    [[nodiscard]] nlohmann::json ObserveColorMetadata(uint64_t address,uint64_t bytes);
    [[nodiscard]] vk::DeviceAddress AcquireGpuColorMetadata(uint64_t address,uint64_t bytes);
    [[nodiscard]] bool CanResolveGpuColorMetadata();
    [[nodiscard]] bool ColorMetadataNeedsReadback(uint64_t address,uint64_t bytes);
	void               ProcessFaultBuffer();
	void               PrepareBdaWrites();
	void               SettleBdaWrites(uint64_t shader_hash);
	struct ProbeRayWrite {
		const char* path = nullptr;
		uint64_t tick = 0;
		uint64_t source = 0;
		uint64_t shader = 0;
		uint64_t begin = 0;
		uint64_t end = 0;
	};
	void WatchProbeRays(uint64_t address, uint64_t size);
	void NoteProbeRayWrite(uint64_t address, uint64_t size, const char* path,
	                       uint64_t source = 0, uint64_t shader = 0);
	[[nodiscard]] ProbeRayWrite LastProbeRayWrite(uint64_t address, uint64_t size) const;
	void NoteProbeRayTransfer(uint64_t address, uint64_t size, const char* path, uint64_t source=0, uint64_t shader=0);
	[[nodiscard]] std::array<ProbeRayWrite,8> RecentProbeRayTransfers(uint64_t address, uint64_t size) const;
	[[nodiscard]] ProbeRayWrite LastGeometryCountWrite(uint64_t record) const;
	[[nodiscard]] ProbeRayWrite LastGeometryInputWrite(uint64_t address) const;
	void               SynchronizeBda(const RangeSet& mapped);
	void               QueueBdaSync(uint64_t vaddr, uint64_t size) {
		m_memory_tracker.QueueBdaSync(Kernel::AddressFold::Fold(vaddr), size);
	}
	void               RunGarbageCollector();
	// Image allocations can fail even when all evictable images are gone: GPU guest
	// buffer mirrors live in a separate cache. GPU-thread only. Never retires GPU-
	// dirty or recently referenced buffers, and waits for deferred Vulkan frees.
	[[nodiscard]] uint64_t ReclaimColdCleanBuffersForImageOom(uint64_t target_bytes);
	// KYTY_LOOP_GUARD (graphics/shader/loopGuard.h): logs new "[loop-guard]" trips (at most once
	// a second unless `force`).
	void               PollLoopGuardLog(bool force = false);
	// KYTY_RT_HALF_CHECK (graphics/shader/halfRateTiles.h): compares the captured light lists.
	void               PollRtHalfCheck();
	// rt_half=2 re-trace buffer (graphics/shader/halfRateTiles.h), null when not allocated.
	[[nodiscard]] Buffer* RetraceBuffer() const { return m_rt_half_retrace.get(); }
    [[nodiscard]] Buffer* V4LightTraceBuffer() const { return m_ds_v4_trace.get(); }
	// Bytes of guest-mirroring buffers the cache owns, and the mesh emulation ring (0 if unused).
	[[nodiscard]] uint64_t TotalUsedMemory() const noexcept { return m_total_used_memory; }
	[[nodiscard]] uint64_t MeshRingCapacity() const noexcept;
	// --targeted-readback: GPU writes acquired since the last call are recorded by now; give them
	// the open command buffer's tick. The command processor calls this between PM4 packets.
	[[nodiscard]] static bool ShaderWriteRetickEnabled();
	void RetagShaderWrite(uint64_t vaddr, uint64_t size, uint64_t preparation_tick);
	// At completed serial packet boundaries, after stamping all writes.
	[[nodiscard]] bool ShouldLeadReadbackSubmit() {
		return m_readback_lead_enabled && m_readback_lead.HasPending() && ConsumeReadbackLead();
	}
	void StampPendingWrites() {
		if (!m_pending_writes.empty()) {
			StampPendingWritesSlow();
		}
	}

private:
	void ApplyBudgetThresholds(uint64_t budget);
	friend struct BufferCacheTestAccess;

	bool IsBufferInvalid(BufferId id) const {
		const auto* buffer = m_slot_buffers.try_get(id);
		return buffer == nullptr || buffer->is_deleted;
	}

	using BufferMap = std::map<uint64_t, BufferId>;
	struct OverlapResult {
		BufferMap::iterator first;
		BufferMap::iterator last;
		uint64_t            begin;
		uint64_t            end;
		bool                has_stream_leap;
	};

	using PageTable = MultiLevelPageTable<BufferId, CACHING_PAGEBITS,
	                                      Common::AddressLayout::kTrackerAddressBits, 20>;
	static_assert(CACHING_PAGESIZE == (uint64_t {1} << PageTable::kPageBits));
	void WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source, uint64_t size);
	// Replaces the BDA page table with one covering `needed_pages` (no-op when it already does):
	// in-stream copy of the old entries, zero fill of the rest, old buffer freed once the open
	// command buffer completes (draws recorded before keep their binding valid). GPU thread.
	void EnsureBdaTablePages(uint64_t needed_pages);
	void TouchBuffer(const Buffer& buffer);
	[[nodiscard]] OverlapResult ResolveOverlaps(uint64_t vaddr, uint64_t size);
	void JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score);
	[[nodiscard]] BufferId CreateBuffer(uint64_t vaddr, uint64_t size);
	void                   Register(BufferId id);
	void Unregister(BufferId id);
	template <bool insert>
	void ChangeRegister(BufferId id);
	void DeleteBuffer(BufferId id);
	[[nodiscard]] bool SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                     bool is_written, bool is_texel_buffer);
	void SynchronizeBuffersInRange(uint64_t vaddr, uint64_t size);
	[[nodiscard]] vk::Buffer UploadCopies(Buffer& buffer, std::span<vk::BufferCopy> copies,
	                                      uint64_t total_size);
	[[nodiscard]] bool SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// Synchronous downloads publish before returning; asynchronous callers wait before reuse.
	struct GuestWriteFaultWitness {
		uint64_t sequence, pc, lr;
		Common::GuestFaultWitness::Evidence guest;
	};
	template <bool async>
	[[nodiscard]] bool DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                        GuestWriteFaultWitness witness={});
	// Writer tracking for --targeted-readback (and --perf-stats readback lag): every GPU write to
	// guest-backed buffer bytes is pending until the next packet boundary, then stamped with the
	// tick of the command buffer that recorded it. Ticks the GPU has completed may be pruned, so
	// "no entry" means "complete".
	void MarkWritten(uint64_t vaddr, uint64_t size);
	void NoteReadbackLeadWrite(uint64_t vaddr, uint64_t size);
	bool ConsumeReadbackLead();
	void StampPendingWritesSlow();
	void SetWriteTick(uint64_t begin, uint64_t end, uint64_t tick);
	// Newest tick that wrote any byte of [begin, end): 0 when complete or unknown-but-complete,
	// CurrentTick() when a pending write overlaps (it is in the open command buffer).
	[[nodiscard]] uint64_t WriterTick(uint64_t begin, uint64_t end) const;
	[[nodiscard]] bool HasExactProducerWriter(uint64_t address, uint64_t bytes, uint64_t writer) const;
	// GPU thread, for a guest read fault: the tick of the command buffer that must complete
	// before the fault's download can copy without waiting (submitting it if it is the open one),
	// or 0 when nothing needs waiting for.
	[[nodiscard]] uint64_t PrepareGuestRead(uint64_t vaddr, uint64_t size);
	// In-place readback of `ranges` (buffer offsets, sizes) from a host-visible buffer after
	// waiting only for their writer; returns how it waited.
	[[nodiscard]] Common::PerfStats::ReadbackMode
	ReadBackInPlace(Buffer& buffer, const std::vector<std::pair<uint64_t, uint64_t>>& ranges,
	                uint64_t writer);

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	FaultManager                                      m_fault_manager;
	Buffer                                            m_gds_buffer;
	std::unique_ptr<Buffer>                           m_bda_pagetable_buffer;
	std::unique_ptr<Buffer>                           m_loop_guard_log;
	uint32_t                                          m_loop_guard_logged    = 0;
	int64_t                                           m_loop_guard_polled_ms = 0;
	struct RtHalfCheckState {
		std::vector<uint32_t> native_latest;   // last native snapshot of a settled phase
		std::vector<uint32_t> native_previous; // the one before (native/native baseline)
		int64_t               knob             = -2;
		int64_t               knob_since_ms    = 0;
		int64_t               polled_ms        = 0;
		bool                  phase_logged     = false;
	};
	std::unique_ptr<Buffer>                           m_rt_half_check;
    std::unique_ptr<Buffer> m_ds_v4_trace;
	std::unique_ptr<Buffer>                           m_rt_half_retrace;
	RtHalfCheckState                                  m_rt_half_state;
	uint64_t                                          m_bda_table_pages = 0;
	bool                                              m_bda_table_sized = false;
	std::atomic<uint64_t>                             m_bda_mapped_pages {0};
	Common::SlotVector<Buffer>                        m_slot_buffers;
	Common::LeastRecentlyUsedCache<BufferId, uint64_t> m_lru_cache;
	uint64_t                                          m_unregister_epoch = 0;
	BufferMap                                         m_buffers;
	PageTable                                         m_page_table;
	// KYTY_GPU_PIPELINE: the front's SRT walk queries these while the record thread adds to them;
	// changes take the lock exclusively, the front's queries shared (record-thread reads need none).
	RangeSet                                          m_gpu_modified_ranges;
    UntouchedSrtRegions m_untouched_srt;
    ExactSmallProducer::ReadTable m_exact_producer_reads;
    struct LargeCopyRecord {
        uint64_t                         dst_addr         = 0;
        uint64_t                         dst_bytes        = 0;
        uint64_t                         src_addr         = 0;
        uint64_t                         src_bytes        = 0;
        uint32_t                         count            = 0;
        uint32_t                         period           = 0;
        uint64_t                         writer           = 0;
        ExactSmallProducer::MappingStamp mapping {};
        uint64_t                         src_dirty_mask   = 0;
        uint32_t                         src_bucket_shift = 12;
    };
    struct SmallCopyMeta {
        uint64_t dst_addr  = 0;
        uint64_t dst_bytes = 0;
        uint64_t writer    = 0;
    };
    struct SmallCopyRecord {
        static constexpr uint32_t MaxWords = 256u;
        uint64_t                         dst_addr           = 0;
        uint64_t                         dst_bytes          = 0;
        uint32_t                         count              = 0;
        uint32_t                         period             = 0;
        uint64_t                         writer             = 0;
        ExactSmallProducer::MappingStamp mapping {};
        uint32_t                         src_snapshot_words = 0;
        std::array<uint32_t, MaxWords>   src_snapshot {};
    };
    struct LargeCopyTable {
        // Dedicated 64-slot pool for large descriptor/buffer copies (> 256 words, e.g. 0x207b00000)
        // with per-bucket src dirty tracking, plus 256 inline-snapshotted slots for small copies
        // (<= 256 words, e.g. 0x20fa7f200). Compact small_meta (6 KiB vs 276 KiB) + MRU hints
        // keep TryReadLargeExactCopy O(1) on L1 cache instead of striding 1 KiB per slot.
        std::array<LargeCopyRecord, 64>  large_entries {};
        std::array<SmallCopyMeta, 256>   small_meta {};
        std::array<SmallCopyRecord, 256> small_entries {};
        size_t                           large_active = 0;
        size_t                           small_active = 0;
        size_t                           large_evict  = 0;
        size_t                           small_evict  = 0;
        mutable uint32_t                 last_large   = 0;
        mutable uint32_t                 last_small   = 0;
        uint64_t                         min_dst      = UINT64_MAX;
        uint64_t                         max_dst      = 0;
        // 1 MiB chunk bloom filter: rejects non-LargeCopy regions (like 0x208880010 / 0x20ed7fcb0)
        // in 2 instructions without acquiring m_gpu_modified_mutex or scanning tables.
        std::atomic<uint64_t>            mb_bloom {0};
        // Seqlock generation: odd while mutating, even when stable. Bumped on every
        // ArmLargeExactCopy, TaintSrc, and EvictCoveredDst so TryReadLargeExactCopy's
        // lock-free verified-page cache stays 100% coherent without taking shared_lock.
        std::atomic<uint64_t>            generation {2};
        static constexpr uint64_t MbBit(uint64_t addr) noexcept {
            const uint64_t chunk = addr >> 20u;
            return uint64_t {1u} << ((chunk ^ (chunk >> 6u)) & 63u);
        }
        static uint64_t RangeBloom(uint64_t addr, uint64_t bytes) noexcept {
            if (!bytes) return 0u;
            const uint64_t c0 = addr >> 20u;
            const uint64_t c1 = (addr + bytes - 1u) >> 20u;
            if (c1 - c0 >= 63u) return ~uint64_t {0};
            uint64_t mask = 0u;
            for (uint64_t c = c0; c <= c1; ++c) {
                mask |= uint64_t {1u} << ((c ^ (c >> 6u)) & 63u);
            }
            return mask;
        }
        void RebuildBloom() noexcept {
            uint64_t mask = 0u;
            if (large_active) {
                for (const auto& r: large_entries) {
                    if (r.writer) mask |= RangeBloom(r.dst_addr, r.dst_bytes);
                }
            }
            if (small_active) {
                for (const auto& m: small_meta) {
                    if (m.writer) mask |= RangeBloom(m.dst_addr, m.dst_bytes);
                }
            }
            mb_bloom.store(mask, std::memory_order_release);
        }
        void BeginMutate() noexcept { generation.fetch_add(1u, std::memory_order_acq_rel); }
        void EndMutate() noexcept { generation.fetch_add(1u, std::memory_order_release); }
        [[nodiscard]] bool Active() const noexcept { return (large_active | small_active) != 0; }
        void NoteDstRange(uint64_t addr, uint64_t bytes) noexcept {
            if (addr < min_dst) min_dst = addr;
            const uint64_t end = bytes <= UINT64_MAX - addr ? addr + bytes : UINT64_MAX;
            if (end > max_dst) max_dst = end;
            mb_bloom.fetch_or(RangeBloom(addr, bytes), std::memory_order_release);
        }
        void TaintSrc(uint64_t address, uint64_t bytes) noexcept {
            if (!large_active) return;
            const bool whole = !bytes || bytes > UINT64_MAX - address;
            const uint64_t end = whole ? UINT64_MAX : address + bytes;
            bool changed = false;
            for (auto& r: large_entries) {
                if (!r.writer) continue;
                const uint64_t src_end = r.src_addr + r.src_bytes;
                if (!whole && (end <= r.src_addr || address >= src_end)) continue;
                if (!changed) {
                    BeginMutate();
                    changed = true;
                }
                if (whole) {
                    r.writer = 0;
                    --large_active;
                    continue;
                }
                const uint64_t ov_begin = std::max(address, r.src_addr) - r.src_addr;
                const uint64_t ov_end   = std::min(end, src_end) - r.src_addr;
                const uint32_t b0 = static_cast<uint32_t>(std::min<uint64_t>(ov_begin >> r.src_bucket_shift, 63u));
                const uint32_t b1 = static_cast<uint32_t>(std::min<uint64_t>((ov_end - 1u) >> r.src_bucket_shift, 63u));
                const uint64_t mask = (~uint64_t {0} >> (63u - (b1 - b0))) << b0;
                r.src_dirty_mask |= mask;
                if (r.src_dirty_mask == ~uint64_t {0}) {
                    r.writer = 0;
                    --large_active;
                }
            }
            if (changed) {
                RebuildBloom();
                EndMutate();
            }
        }
        // Only evict older records completely covered by the new destination range;
        // partial sub-range patches coexist safely because TryReadLargeExactCopy matches
        // exact per-byte HasExactProducerWriter(address, bytes, r.writer).
        void EvictCoveredDst(uint64_t address, uint64_t bytes) noexcept {
            if (!Active()) return;
            const bool whole = !bytes || bytes > UINT64_MAX - address;
            const uint64_t end = whole ? UINT64_MAX : address + bytes;
            bool changed = false;
            if (large_active) {
                for (auto& r: large_entries) {
                    if (!r.writer) continue;
                    if (whole || (address <= r.dst_addr && end >= r.dst_addr + r.dst_bytes)) {
                        if (!changed) { BeginMutate(); changed = true; }
                        r.writer = 0;
                        --large_active;
                    }
                }
            }
            if (small_active) {
                for (size_t i = 0; i < small_meta.size(); ++i) {
                    auto& m = small_meta[i];
                    if (!m.writer) continue;
                    if (whole || (address <= m.dst_addr && end >= m.dst_addr + m.dst_bytes)) {
                        if (!changed) { BeginMutate(); changed = true; }
                        m.writer = 0;
                        small_entries[i].writer = 0;
                        --small_active;
                    }
                }
            }
            if (changed) {
                RebuildBloom();
                EndMutate();
            }
        }
    } m_large_copies;
    struct StreamOverlay {
        uint64_t                         dst_addr      = 0;
        uint64_t                         dst_bytes     = 0;
        Buffer*                          stream_buf    = nullptr;
        uint64_t                         stream_offset = 0;
        uint64_t                         writer_tick   = 0;
        uint64_t                         lru_seq       = 0;
        ExactSmallProducer::MappingStamp mapping {};
        bool                             dirty_backing = false;
        bool                             clean_page    = false;
        std::vector<uint32_t>            cpu_words;
    };
    struct StreamOverlayTable {
        static constexpr size_t   MaxSlots       = 512;
        static constexpr size_t   DirtyHashSize  = 256;  // power of 2
        static constexpr size_t   ActiveHashSize = 1024; // power of 2
        static constexpr uint32_t MaxWords       = 4352; // covers 4100w, 796w, 528w, 180w, 4w
        static constexpr size_t   BloomWords     = 64;   // 4096-bit page bloom (<1% FP at 512 entries)
        std::array<StreamOverlay, MaxSlots>  entries {};
        std::array<uint16_t, MaxSlots>       active_slots {};
        std::array<uint16_t, MaxSlots>       dirty_slots {};
        std::array<uint16_t, DirtyHashSize>  dirty_hash {};  // slot+1 for exact dst_addr lookup
        std::array<uint16_t, ActiveHashSize> active_hash {}; // slot+1 for exact dst_addr lookup
        uint32_t                             active           = 0;
        uint32_t                             dirty_count      = 0;
        uint64_t                             dirty_min_dst    = UINT64_MAX;
        uint64_t                             dirty_max_dst    = 0;
        uint64_t                             lru_clock        = 0;
        std::atomic<uint32_t>                active_atomic      {0};
        std::atomic<uint32_t>                dirty_count_atomic {0};
        std::atomic<uint64_t>                dirty_min_atomic   {UINT64_MAX};
        std::atomic<uint64_t>                dirty_max_atomic   {0};
        std::atomic<uint64_t>                min_dst            {UINT64_MAX};
        std::atomic<uint64_t>                max_dst            {0};
        std::array<std::atomic<uint64_t>, BloomWords> page_bloom {};
        std::array<std::atomic<uint64_t>, BloomWords> dirty_page_bloom {};
        static constexpr bool IsPinnedSrt(uint64_t addr, uint64_t bytes) noexcept {
            return addr == 0x208880010ull || addr == 0x20ed7fcb0ull ||
                   addr == 0x209058440ull || addr == ExactSmallProducer::HotBranchAddress ||
                   bytes == 796u * 4u || bytes == 180u * 4u;
        }
        static constexpr size_t PageBloomWord(uint64_t page) noexcept {
            return static_cast<size_t>((page ^ (page >> 12u)) & (BloomWords - 1u));
        }
        static constexpr uint64_t PageBloomBit(uint64_t page) noexcept {
            return uint64_t {1u} << (((page >> 6u) ^ (page >> 18u)) & 63u);
        }
        static constexpr size_t HashDirty(uint64_t addr) noexcept {
            return static_cast<size_t>(((addr >> 4u) ^ (addr >> 12u)) & (DirtyHashSize - 1u));
        }
        static constexpr size_t HashActive(uint64_t addr) noexcept {
            return static_cast<size_t>(((addr >> 4u) ^ (addr >> 13u)) & (ActiveHashSize - 1u));
        }
        [[nodiscard]] bool HasActive() const noexcept {
            return active_atomic.load(std::memory_order_acquire) != 0u;
        }
        [[nodiscard]] bool HasDirty() const noexcept {
            return dirty_count_atomic.load(std::memory_order_acquire) != 0u;
        }
        [[nodiscard]] bool MayHit(uint64_t addr) const noexcept {
            if (active_atomic.load(std::memory_order_acquire) == 0u) return false;
            if (addr < min_dst.load(std::memory_order_relaxed) ||
                addr >= max_dst.load(std::memory_order_relaxed)) return false;
            const uint64_t p = addr >> 12u;
            return (page_bloom[PageBloomWord(p)].load(std::memory_order_acquire) & PageBloomBit(p)) != 0u;
        }
        [[nodiscard]] bool MayOverlap(uint64_t addr, uint64_t bytes) const noexcept {
            if (active_atomic.load(std::memory_order_acquire) == 0u) return false;
            if (!bytes) return true;
            const uint64_t end = bytes <= UINT64_MAX - addr ? addr + bytes : UINT64_MAX;
            if (addr >= max_dst.load(std::memory_order_relaxed) ||
                end <= min_dst.load(std::memory_order_relaxed)) return false;
            const uint64_t p0 = addr >> 12u;
            const uint64_t p1 = (end - 1u) >> 12u;
            if (p1 - p0 <= 8u) {
                for (uint64_t p = p0; p <= p1; ++p) {
                    if ((page_bloom[PageBloomWord(p)].load(std::memory_order_acquire) & PageBloomBit(p)) != 0u) {
                        return true;
                    }
                }
                return false;
            }
            return true;
        }
        [[nodiscard]] bool MayOverlapDirty(uint64_t addr, uint64_t bytes) const noexcept {
            if (dirty_count_atomic.load(std::memory_order_acquire) == 0u) return false;
            if (!bytes) return true;
            const uint64_t end = bytes <= UINT64_MAX - addr ? addr + bytes : UINT64_MAX;
            if (addr >= dirty_max_atomic.load(std::memory_order_relaxed) ||
                end <= dirty_min_atomic.load(std::memory_order_relaxed)) return false;
            const uint64_t p0 = addr >> 12u;
            const uint64_t p1 = (end - 1u) >> 12u;
            if (p1 - p0 <= 8u) {
                for (uint64_t p = p0; p <= p1; ++p) {
                    if ((dirty_page_bloom[PageBloomWord(p)].load(std::memory_order_acquire) & PageBloomBit(p)) != 0u) {
                        return true;
                    }
                }
                return false;
            }
            return true;
        }
        void RebuildIndex() noexcept {
            uint32_t act = 0, dirty = 0;
            uint64_t lo = UINT64_MAX, hi = 0;
            uint64_t dlo = UINT64_MAX, dhi = 0;
            std::array<uint64_t, BloomWords> bloom {};
            std::array<uint64_t, BloomWords> dbloom {};
            dirty_hash.fill(0u);
            active_hash.fill(0u);
            for (uint32_t i = 0; i < static_cast<uint32_t>(entries.size()); ++i) {
                const auto& e = entries[i];
                if (!e.dst_bytes) continue;
                active_slots[act++]                 = static_cast<uint16_t>(i);
                active_hash[HashActive(e.dst_addr)] = static_cast<uint16_t>(i + 1u);
                if (e.dst_addr < lo) lo = e.dst_addr;
                const uint64_t end = e.dst_addr + e.dst_bytes;
                if (end > hi) hi = end;
                const uint64_t p0 = e.dst_addr >> 12u;
                const uint64_t p1 = (end - 1u) >> 12u;
                for (uint64_t p = p0; p <= p1; ++p) {
                    const size_t   w = PageBloomWord(p);
                    const uint64_t b = PageBloomBit(p);
                    bloom[w] |= b;
                    if (e.dirty_backing) dbloom[w] |= b;
                }
                if (e.dirty_backing) {
                    dirty_slots[dirty++]              = static_cast<uint16_t>(i);
                    dirty_hash[HashDirty(e.dst_addr)] = static_cast<uint16_t>(i + 1u);
                    if (e.dst_addr < dlo) dlo = e.dst_addr;
                    if (end > dhi) dhi = end;
                }
            }
            active           = act;
            dirty_count      = dirty;
            dirty_min_dst    = dlo;
            dirty_max_dst    = dhi;
            for (size_t w = 0; w < BloomWords; ++w) {
                page_bloom[w].store(bloom[w], std::memory_order_release);
                dirty_page_bloom[w].store(dbloom[w], std::memory_order_release);
            }
            dirty_min_atomic.store(dlo, std::memory_order_relaxed);
            dirty_max_atomic.store(dhi, std::memory_order_relaxed);
            dirty_count_atomic.store(dirty, std::memory_order_release);
            min_dst.store(lo, std::memory_order_relaxed);
            max_dst.store(hi, std::memory_order_relaxed);
            active_atomic.store(act, std::memory_order_release);
        }
    } m_stream_overlays;
    bool                  m_flushing_overlays = false;
    std::vector<uint32_t> m_overlay_src_scratch;
    std::vector<uint32_t> m_overlay_out_scratch;
    static void           PreSubmitFlushThunk(void* user);
    void                  InvalidateCleanStreamOverlays(uint64_t vaddr, uint64_t size);
    std::vector<vk::BufferCopy> m_sync_copies;
    bool m_exact_mirror_bda_open=false;
    ColorMetadataFillProof::Table m_color_metadata_fills;
    NativeProducerInputProof::Table m_native_input_proofs;
    DemonsSamplerWitness::Tracker m_sampler_witness;
    ExactSmallProducer::MappingStamp m_sampler_witness_mapping{};
    unsigned m_sampler_witness_missing=0;
	// Unique across BufferCache lifetimes and topology expansions. Guarded by
	// m_gpu_modified_mutex; distinct from the existing write generation.
	inline static std::atomic<uint64_t>                s_dirty_gap_epoch {1};
	std::atomic<uint64_t> m_dirty_gap_epoch {s_dirty_gap_epoch.fetch_add(1, std::memory_order_relaxed)};
	std::atomic<uint64_t> m_dirty_subtract_epoch {1};
	LocalDirtyProofEpoch m_local_dirty_epoch {m_dirty_gap_epoch.load(std::memory_order_relaxed)};
	std::atomic<uint64_t>                             m_gpu_dirty_generation {0};
	mutable ::Common::FastSharedMutex                   m_gpu_modified_mutex;
	struct BackingPublication {
		uint64_t token = 0;
		std::vector<GuestRange> ranges;
	};
	mutable std::mutex                                m_pending_publication_mutex;
	// Exact empty-queue proof. Insertions and ownership queries are GPU-serial;
	// a deferred publisher clears the flag only after all backing writes and
	// under the publication mutex. This does not serialize external insertions.
	std::atomic<bool> m_has_pending_publications {false};
	std::vector<BackingPublication>                    m_pending_publications;
	uint64_t                                           m_next_publication_token = 0;
	WalkReader::WriteJournal*                         m_walk_journal         = nullptr;
	MemoryTracker                                     m_memory_tracker;
	StreamBuffer                                      m_staging_buffer;
	StreamBuffer                                      m_stream_buffer;
	// KYTY_STREAM_CACHED=1: a host-cached stream buffer for ObtainBuffer's small CPU-modified reads
	// (live stream_cached=0 switches back to m_stream_buffer for an in-run A/B).
	std::unique_ptr<StreamBuffer>                     m_stream_buffer_cached;
	StreamBuffer&                                     SmallReadStream();
	// KYTY_STREAM_PROMOTE (bufferCache.cpp ObtainBuffer): per small range streamed, the content hash
	// of its last copy and how many copies in a row were unchanged (GPU thread / record thread).
	struct StreamHistory {
		uint64_t hash       = 0;
		uint32_t unchanged  = 0;
		uint32_t promotions = 0; // times this range was promoted (live stream_backoff=1 raises the bar)
	};
	std::unordered_map<uint64_t, StreamHistory>       m_stream_history;
	// Ranges promoted so far, so switching the live key back to 0 can make them CPU-modified
	// again (a clean in-run A/B: the "off" arm streams them as before).
	std::vector<std::pair<uint64_t, uint64_t>>        m_stream_promoted;
	int64_t                                           m_stream_promote_prev = 0;
	StreamBuffer                                      m_download_buffer;
	StreamBuffer                                      m_device_buffer;
	std::unique_ptr<MeshEmulationRing>                m_mesh_emulation_ring;
	std::unique_ptr<MeshMergeTable>                   m_mesh_merge_table;
	std::unique_ptr<MeshEmulationRing>                m_indirect_draw_ring;
	Buffer* NativeSrtWordSource(uint64_t guest,uint64_t& address);
    ExactSmallProducer::ReadRecord* CertifiedProducerDescriptor(uint64_t address,
                                                                const char** failure = nullptr);
	std::shared_ptr<Buffer> m_native_srt_mixed_buffer;
	std::vector<std::weak_ptr<const NativeSrtSnapshot>> m_native_srt_mixed_slots;
	size_t m_next_native_srt_mixed_slot=0;
	std::shared_ptr<Buffer>                            m_native_srt_buffer;
	std::vector<std::weak_ptr<const NativeSrtSnapshot>> m_native_srt_slots;
	size_t                                             m_next_native_srt_slot = 0;
	TextureCache&                                     m_texture_cache;
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t m_trigger_gc_memory  = 1ull * 1024 * 1024 * 1024;
	uint64_t m_critical_gc_memory = 2ull * 1024 * 1024 * 1024;
	uint64_t m_gc_tick            = 0;
	bool     m_budget_mode        = false;
	struct WriteTick {
		uint64_t end  = 0;
		uint64_t tick = 0;
	};
	bool                                       m_targeted_readback = false;
	bool                                       m_track_writers     = false;
	std::map<uint64_t, WriteTick>              m_write_ticks;
	CompletedWriterPrune                        m_writer_prune;
	std::vector<std::pair<uint64_t, uint64_t>> m_probe_ray_ranges;
	std::unordered_map<uint64_t, ProbeRayWrite> m_probe_ray_writes;
	std::array<ProbeRayWrite,4096> m_probe_ray_transfers {};
	size_t m_next_probe_ray_transfer=0;
	std::array<ProbeRayWrite,5> m_geometry_count_writes {};
	std::array<ProbeRayWrite,2816> m_geometry_input_writes {};
	std::vector<std::pair<uint64_t, uint64_t>> m_pending_writes;
	uint32_t                                   m_readback_reader = 0;
	bool m_readback_lead_enabled = false;
	DemonsReadbackLead m_readback_lead;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
