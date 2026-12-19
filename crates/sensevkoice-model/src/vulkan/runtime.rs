//! Private single-queue executor. Each Runtime belongs to one Encoder mutex.
//! Buffers in the prefix survive plan replacement. Tail buffers are shared
//! across recordings. Uploads may have one outstanding fence.
use super::*;
use ash::vk::{
    self, AccessFlags as Access, BufferUsageFlags as Usage, MemoryPropertyFlags as Mem,
    PipelineStageFlags as Stage,
};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub(super) struct Buf {
    handle: vk::Buffer,
    pub size: u64,
    index: usize,
}
struct Allocation {
    buf: Buf,
    // For a shared block only the first buffer owns the allocation.
    owned_memory: vk::DeviceMemory,
    host: bool,
    reserved: u64,
}

// Keep the original per-tensor VkBuffers and zero descriptor offsets. Only
// their backing allocations are shared during the resident weight upload.
const WEIGHT_BLOCK: u64 = 16 << 20;
struct WeightBlock {
    memory: vk::DeviceMemory,
    ty: u32,
    used: u64,
}
impl WeightBlock {
    fn claim(&mut self, ty: u32, req: vk::MemoryRequirements) -> Option<(vk::DeviceMemory, u64)> {
        if ty != self.ty {
            return None;
        }
        let offset = self.used.checked_next_multiple_of(req.alignment)?;
        let end = offset.checked_add(req.size)?;
        if end > WEIGHT_BLOCK {
            return None;
        }
        self.used = end;
        Some((self.memory, offset))
    }
}

type Key = (&'static str, [u32; 3]);
pub(super) type Shader = (&'static str, &'static [u8]);
pub(super) type Job = (Shader, [u32; 3]);
struct Pipeline {
    gpu: Arc<Gpu>,
    handle: vk::Pipeline,
}
impl Drop for Pipeline {
    fn drop(&mut self) {
        // SAFETY: each pipeline has one owner. A worker's unclaimed
        // pipeline has never been submitted. Runtime waits for every fence.
        unsafe { self.gpu.device.destroy_pipeline(self.handle, None) }
    }
}
pub(super) struct Runtime {
    pub gpu: Arc<Gpu>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    commands: Vec<vk::CommandBuffer>,
    reuse: Option<usize>,
    fence: vk::Fence,
    cache: vk::PipelineCache,
    store: Option<pipeline_cache::Store>,
    descriptors: vk::DescriptorPool,
    sets: [Vec<vk::DescriptorSet>; PLAN_COUNT],
    recent: [usize; PLAN_COUNT],
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    query: vk::QueryPool,
    buffers: Vec<Allocation>,
    pipelines: HashMap<Key, Pipeline>,
    pub labels: Vec<&'static str>,
    pub profile: bool,
    stage: Option<Buf>,
    // Only model loading may leave one batch executing on this fence.
    pending: bool,
    idle: Option<(vk::CommandBuffer, Buf)>,
    weight_blocks: Vec<WeightBlock>,
    used: u64,
}
const BINDINGS: u32 = 6;
const SETS: u32 = 1024;
pub(super) const PLAN_COUNT: usize = 16;
/// A discrete card can expose a small host-visible BAR as its *last*
/// device-local type. Prefer the larger compatible heap for resident
/// tensors. Keep the existing last-type preference for equal heaps (UMA
/// and full-size BAR) and prefer cached coherent mappings for readback.
fn memory_type(
    mem: &vk::PhysicalDeviceMemoryProperties,
    req: vk::MemoryRequirements,
    host: bool,
) -> Option<u32> {
    let flags = if host {
        Mem::HOST_VISIBLE | Mem::HOST_COHERENT
    } else {
        Mem::DEVICE_LOCAL
    };
    (0..mem.memory_type_count)
        .filter_map(|i| {
            let ty = mem.memory_types[i as usize];
            let heap = mem.memory_heaps[ty.heap_index as usize].size;
            (req.memory_type_bits & (1 << i) != 0
                && ty.property_flags.contains(flags)
                && heap >= req.size)
                .then_some((
                    i,
                    host && ty.property_flags.contains(Mem::HOST_CACHED),
                    heap,
                ))
        })
        .max_by_key(|&(_, cached, size)| (cached, size))
        .map(|(i, _, _)| i)
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // Validation or pipeline creation can fail while the preceding
        // upload still uses the command pool, buffers and descriptor sets.
        let _ = self.wait_pending();
        if !self.pipelines.is_empty()
            && let Some(store) = &self.store
        {
            store.save(&self.gpu, self.cache);
        }
        let d = &self.gpu.device;
        // SAFETY: all submitted work has finished. On partial initialization
        // null destruction handles are permitted. Arc keeps the device alive.
        unsafe {
            d.destroy_command_pool(self.pool, None);
            d.destroy_query_pool(self.query, None);
            d.destroy_fence(self.fence, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            self.pipelines.clear();
            d.destroy_pipeline_cache(self.cache, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
        self.truncate(0);
    }
}

// Leave CPU time for checkpoint reads, upload and the driver itself.
const MAX_COMPILERS: usize = 6;
fn compiler_count(logical_cpus: usize) -> usize {
    (logical_cpus / 2).clamp(2, MAX_COMPILERS)
}

impl Runtime {
    pub fn new(gpu: Arc<Gpu>) -> Result<Self> {
        Self::with_cache(gpu, None)
    }
    pub fn with_cache(gpu: Arc<Gpu>, store: Option<pipeline_cache::Store>) -> Result<Self> {
        let l = gpu.properties.limits;
        ensure!(
            l.max_per_stage_descriptor_storage_buffers >= BINDINGS
                && l.max_descriptor_set_storage_buffers >= BINDINGS,
            "six storage bindings required"
        );
        let mut r = Self {
            gpu,
            pool: Default::default(),
            cmd: Default::default(),
            commands: Vec::new(),
            reuse: None,
            fence: Default::default(),
            cache: Default::default(),
            store,
            descriptors: Default::default(),
            sets: std::array::from_fn(|_| Vec::new()),
            recent: std::array::from_fn(|i| i),
            layout: Default::default(),
            set_layout: Default::default(),
            query: Default::default(),
            buffers: vec![],
            pipelines: HashMap::new(),
            labels: vec![],
            profile: false,
            stage: None,
            pending: false,
            idle: None,
            weight_blocks: Vec::new(),
            used: 0,
        };
        let d = &r.gpu.device;
        let compute = vk::ShaderStageFlags::COMPUTE;
        let storage = vk::DescriptorType::STORAGE_BUFFER;
        let bindings: Vec<_> = (0..BINDINGS)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(storage)
                    .descriptor_count(1)
                    .stage_flags(compute)
            })
            .collect();
        // SAFETY: the selected family supports compute. Borrowed layout slices
        // survive the immediate calls and every returned handle is owned by r.
        unsafe {
            r.pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(r.gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            r.commands = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(r.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(PLAN_COUNT as u32),
            )?;
            r.cmd = r.commands[0];
            r.fence = d.create_fence(&Default::default(), None)?;
            r.cache = match r.store.as_mut().and_then(|s| s.restore(&r.gpu)) {
                Some(cache) => cache,
                None => d.create_pipeline_cache(&Default::default(), None)?,
            };
            r.set_layout = d.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            r.layout = d.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[r.set_layout])
                    .push_constant_ranges(&[vk::PushConstantRange::default()
                        .stage_flags(compute)
                        .size(12)]),
                None,
            )?;
            r.descriptors = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(SETS * PLAN_COUNT as u32)
                    .pool_sizes(&[vk::DescriptorPoolSize {
                        ty: storage,
                        descriptor_count: SETS * BINDINGS * PLAN_COUNT as u32,
                    }]),
                None,
            )?;
        }
        Ok(r)
    }
    pub fn count(&self) -> usize {
        self.buffers.len()
    }
    pub fn bytes(&self) -> u64 {
        self.buffers.iter().map(|a| a.buf.size).sum()
    }
    pub fn reserved(&self) -> u64 {
        self.buffers.iter().map(|a| a.reserved).sum()
    }
    pub fn truncate(&mut self, n: usize) {
        let d = &self.gpu.device;
        self.weight_blocks.clear();
        // A block owner always precedes all its borrowers in the vector.
        for a in self.buffers.drain(n..).rev() {
            // SAFETY: called only after the last fence or before submission.
            unsafe {
                d.destroy_buffer(a.buf.handle, None);
                d.free_memory(a.owned_memory, None);
            }
        }
    }
    pub fn alloc(&mut self, size: u64, host: bool) -> Result<Buf> {
        ensure!(
            size > 0 && size.is_multiple_of(4),
            "invalid buffer length {size}"
        );
        let d = &self.gpu.device;
        if let Some(index) = self.reuse.as_mut() {
            let allocation = self
                .buffers
                .get(*index)
                .context("incomplete scratch plan")?;
            ensure!(
                allocation.buf.size >= size && allocation.host == host,
                "incompatible scratch plan"
            );
            *index += 1;
            return Ok(Buf {
                size,
                ..allocation.buf
            });
        }
        let mem = &self.gpu.memory;
        let usage = Usage::TRANSFER_SRC | Usage::TRANSFER_DST | Usage::STORAGE_BUFFER;
        // SAFETY: exclusive access. Every binding uses a compatible type and
        // an aligned, non-overlapping range. Drop covers partial allocation.
        unsafe {
            let handle = d.create_buffer(
                &vk::BufferCreateInfo::default().size(size).usage(usage),
                None,
            )?;
            let buf = Buf {
                handle,
                size,
                index: self.count(),
            };
            self.buffers.push(Allocation {
                buf,
                host,
                reserved: 0,
                owned_memory: Default::default(),
            });
            let mut dedicated = vk::MemoryDedicatedRequirements::default();
            let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
            d.get_buffer_memory_requirements2(
                &vk::BufferMemoryRequirementsInfo2::default().buffer(handle),
                &mut requirements,
            );
            let req = requirements.memory_requirements;
            let ty = memory_type(mem, req, host)
                .context("no compatible Vulkan memory heap large enough for buffer")?;
            let heap = mem.memory_types[ty as usize].heap_index as usize;
            let pool = !host
                && self.stage.is_some()
                && dedicated.requires_dedicated_allocation == 0
                && req.size <= WEIGHT_BLOCK / 2
                && mem.memory_heaps[heap].size >= WEIGHT_BLOCK;
            // First fit lets small bias and norm tensors fill the gaps left
            // by multi-MiB projections. The large CTC matrix stays separate.
            if pool
                && let Some((memory, offset)) = self
                    .weight_blocks
                    .iter_mut()
                    .find_map(|block| block.claim(ty, req))
            {
                d.bind_buffer_memory(handle, memory, offset)?;
                return Ok(buf);
            }
            let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(handle);
            let mut info = vk::MemoryAllocateInfo::default()
                .allocation_size(if pool { WEIGHT_BLOCK } else { req.size })
                .memory_type_index(ty);
            if dedicated.requires_dedicated_allocation != 0 {
                info = info.push_next(&mut dedicated_info);
            }
            let memory = match d.allocate_memory(&info, None) {
                Err(
                    vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY,
                ) if pool => {
                    // A smaller dedicated allocation can still fit under pressure.
                    info.allocation_size = req.size;
                    d.allocate_memory(&info, None)?
                }
                result => result?,
            };
            self.buffers[buf.index].reserved = info.allocation_size;
            self.buffers[buf.index].owned_memory = memory;
            d.bind_buffer_memory(handle, memory, 0)?;
            if pool && info.allocation_size == WEIGHT_BLOCK {
                self.weight_blocks.push(WeightBlock {
                    memory,
                    ty,
                    used: req.size,
                });
            }
            Ok(buf)
        }
    }
    pub fn write(&self, b: Buf, offset: u64, data: &[u8]) -> Result<()> {
        ensure!(offset + data.len() as u64 <= b.size, "upload overflow");
        let d = &self.gpu.device;
        ensure!(self.buffers[b.index].host, "not an upload buffer");
        let m = self.buffers[b.index].owned_memory;
        // SAFETY: private coherent memory. Only the requested range must
        // be idle. During upload, the GPU can read the disjoint other half.
        // Bounds above cover the entire copy and the source is separate.
        unsafe {
            let ptr = d.map_memory(m, offset, data.len() as u64, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast(), data.len());
            d.unmap_memory(m);
        }
        Ok(())
    }
    pub fn read(&self, b: Buf, size: usize) -> Result<Vec<u8>> {
        ensure!(size as u64 <= b.size, "read overflow");
        let d = &self.gpu.device;
        ensure!(self.buffers[b.index].host, "not a readback buffer");
        let m = self.buffers[b.index].owned_memory;
        let mut data = vec![0; size];
        // SAFETY: the completed fence makes the copied coherent staging
        // range visible. Mapping is private until the matching unmap.
        unsafe {
            let ptr = d.map_memory(m, 0, size as u64, vk::MemoryMapFlags::empty())?;
            std::ptr::copy_nonoverlapping(ptr.cast(), data.as_mut_ptr(), size);
            d.unmap_memory(m);
        }
        Ok(data)
    }
    pub fn stage(&mut self, data: &[u8]) -> Result<(Buf, u64)> {
        let size = data.len() as u64;
        let stage = self.stage.context("staging not initialized")?;
        // Keep one 64 MiB allocation. On NVIDIA, slots 0 and 1 each own
        // one half, a command buffer and separate descriptor sets. Both
        // vkCmdCopyBuffer and nv_pack use absolute offsets into this arena.
        let overlap = self.gpu.nvidia_tiles();
        let span = if overlap { stage.size / 2 } else { stage.size };
        let slot = self.recent[0];
        let limit = (slot as u64 + 1) * span;
        // The first CTC bias may already be recorded in slot zero.
        // Without a pending transfer its large weight can follow directly.
        let fits_both = slot == 0 && !self.pending && size > span && self.used + size <= stage.size;
        if self.used + size > limit && !fits_both {
            self.finish()?;
            self.wait_pending()?;
            if overlap && size <= span && self.used <= limit {
                // The other slot has completed. Submit this slot and let
                // the CPU read and validate more weights during transfer.
                self.enqueue(self.cmd)?;
                self.pending = true;
                let next = slot ^ 1;
                self.begin_slot(false, next, 0)?;
                self.used = span * next as u64;
            } else {
                // The full-precision CTC projection spans both halves.
                // No asynchronous batch may overlap such a copy.
                self.submit()?;
                self.begin(false)?;
                self.used = 0;
            }
        }
        self.write(stage, self.used, data)?;
        let offset = self.used;
        self.used += size;
        Ok((stage, offset))
    }
    pub fn upload(&mut self, data: &[u8]) -> Result<Buf> {
        let size = data.len() as u64;
        let (stage, offset) = self.stage(data)?;
        let dst = self.alloc(size, false)?;
        // SAFETY: both buffers are live; the write checked source bounds.
        unsafe {
            self.gpu.device.cmd_copy_buffer(
                self.cmd,
                stage.handle,
                dst.handle,
                &[vk::BufferCopy::default().src_offset(offset).size(size)],
            );
        }

        Ok(dst)
    }
    pub fn start_upload(&mut self) -> Result<()> {
        self.stage = Some(self.alloc(64 << 20, true)?);
        self.used = 0;
        self.begin(false)
    }
    pub fn end_upload(&mut self) -> Result<()> {
        self.finish()?;
        self.wait_pending()?;
        self.submit()?;
        self.weight_blocks.clear();
        // Preserve indices of resident allocations; release the staging block.
        let stage = self.stage.take().context("missing stage")?;
        let a = &mut self.buffers[stage.index];
        // SAFETY: upload fence is signaled, no later commands use staging.
        unsafe {
            self.gpu.device.destroy_buffer(a.buf.handle, None);
            self.gpu.device.free_memory(a.owned_memory, None);
        }
        a.buf.handle = Default::default();
        a.owned_memory = Default::default();
        a.buf.size = 0;
        a.reserved = 0;
        Ok(())
    }
    pub fn select(&mut self, slot: usize) {
        self.cmd = self.commands[slot];
        let index = self.recent.iter().position(|&s| s == slot).unwrap();
        self.recent[..=index].rotate_right(1);
    }
    pub fn least_recent(&self) -> usize {
        self.recent[PLAN_COUNT - 1]
    }
    pub fn begin(&mut self, profile: bool) -> Result<()> {
        self.begin_slot(profile, 0, 0)
    }
    // Additional recordings share scratch allocations by ordinal. Descriptors
    // keep the exact logical range, including for smaller attention matrices.
    pub fn begin_slot(&mut self, profile: bool, slot: usize, resident: usize) -> Result<()> {
        self.select(slot);
        // Slot zero can also be evicted. The owner of the scratch buffers
        // is the arena, which is truncated only on full invalidation.
        self.reuse = (resident != 0 && self.count() > resident).then_some(resident);
        let d = &self.gpu.device;
        self.labels.clear();
        self.profile = profile;
        // SAFETY: this slot has completed. RESET_COMMAND_BUFFER permits
        // beginning it again. A pending upload uses the other slot, so
        // neither the command pool nor its descriptor pool can be reset.
        unsafe {
            if self.reuse.is_none() && !self.pending {
                d.reset_command_pool(self.pool, Default::default())?;
                self.sets.iter_mut().for_each(Vec::clear);
                d.reset_descriptor_pool(self.descriptors, Default::default())?;
            }
            d.begin_command_buffer(self.cmd, &Default::default())?;
            if profile {
                ensure!(
                    self.gpu.timestamp_bits > 0,
                    "device lacks timestamp support"
                );
                if self.query == vk::QueryPool::null() {
                    self.query = d.create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(vk::QueryType::TIMESTAMP)
                            .query_count(2 * SETS),
                        None,
                    )?;
                }
                d.cmd_reset_query_pool(self.cmd, self.query, 0, 2 * SETS);
            }
        }
        self.barrier();
        Ok(())
    }
    fn barrier(&self) {
        let stage = Stage::TRANSFER | Stage::COMPUTE_SHADER;
        let write = Access::SHADER_WRITE | Access::TRANSFER_WRITE;
        let read = Access::SHADER_READ | Access::TRANSFER_READ;
        // SAFETY: recording on a compute queue; covers RAW, WAR and WAW
        // dependencies for all intermediate and readback transfers.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(
                self.cmd,
                stage,
                stage,
                Default::default(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(write)
                    .dst_access_mask(read | write)],
                &[],
                &[],
            );
        }
    }
    pub fn clear(&self, b: Buf) {
        // SAFETY: buffers are 4-byte aligned and support transfer destination.
        unsafe {
            self.gpu
                .device
                .cmd_fill_buffer(self.cmd, b.handle, 0, b.size, 0);
        }
        self.barrier();
    }
    pub fn copy(&self, src: Buf, dst: Buf, offset: u64, size: u64) {
        assert!(size <= src.size && offset + size <= dst.size);
        self.barrier();
        // SAFETY: distinct buffers with valid transfer usage and bounds.
        unsafe {
            self.gpu.device.cmd_copy_buffer(
                self.cmd,
                src.handle,
                dst.handle,
                &[vk::BufferCopy::default().dst_offset(offset).size(size)],
            );
        }
        self.barrier();
    }
    pub fn finish(&self) -> Result<()> {
        // SAFETY: called once per recording begun by begin().
        unsafe {
            self.gpu.device.end_command_buffer(self.cmd)?;
        }
        Ok(())
    }
    pub fn submit(&self) -> Result<()> {
        self.enqueue(self.cmd)?;
        self.wait()
    }
    // Only allocated for opt-in Intel sessions. Neither the command nor
    // its private destination aliases any tensor or recorded model plan.
    pub fn enable_keep_alive(&mut self) -> Result<()> {
        let buf = self.alloc(2 << 20, false)?;
        // SAFETY: the runtime owns the pool and frees the command with it.
        let cmd = unsafe {
            self.gpu.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0]
        };
        self.idle = Some((cmd, buf));
        Ok(())
    }
    pub fn keep_alive(&self) -> Result<()> {
        let (cmd, buf) = self.idle.context("keep-alive not initialized")?;
        let d = &self.gpu.device;
        // SAFETY: the encoder lock and completed fence exclude concurrent
        // use of the pool, fence and private buffer. A shape change can
        // reset the entire pool, so record this one transfer afresh.
        unsafe {
            d.begin_command_buffer(cmd, &Default::default())?;
            d.cmd_fill_buffer(cmd, buf.handle, 0, buf.size, 0);
            d.end_command_buffer(cmd)?;
        }
        self.enqueue(cmd)?;
        self.wait()
    }
    fn wait_pending(&mut self) -> Result<()> {
        if self.pending {
            self.pending = false;
            self.wait()?;
        }
        Ok(())
    }
    fn enqueue(&self, cmd: vk::CommandBuffer) -> Result<()> {
        ensure!(!self.pending, "previous upload still pending");
        let d = &self.gpu.device;
        let guard = self
            .gpu
            .submit_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("queue lock poisoned"))?;
        // SAFETY: externally synchronized queue; the private fence is reset
        // only after previous completion. The recording outlives execution.
        unsafe {
            d.reset_fences(&[self.fence])?;
            d.queue_submit(
                self.gpu.queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                self.fence,
            )?;
            drop(guard);
        }
        Ok(())
    }
    fn wait(&self) -> Result<()> {
        let d = &self.gpu.device;
        // SAFETY: the queue submission owns the private fence until now.
        unsafe {
            if let Err(e) = d.wait_for_fences(&[self.fence], true, u64::MAX) {
                let _guard = self
                    .gpu
                    .submit_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let _ = d.queue_wait_idle(self.gpu.queue);
                return Err(e.into());
            }
        }
        Ok(())
    }
    pub fn timings(&self) -> Result<BTreeMap<&'static str, f64>> {
        let mut values = vec![0u64; self.labels.len() * 2];
        // SAFETY: only recorded and completed timestamp slots are requested.
        unsafe {
            self.gpu.device.get_query_pool_results(
                self.query,
                0,
                &mut values,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
        }
        let mut times = BTreeMap::new();
        let mask = u64::MAX >> (64 - self.gpu.timestamp_bits);
        for (name, p) in self.labels.iter().zip(values.as_chunks::<2>().0) {
            *times.entry(*name).or_default() += (p[1].wrapping_sub(p[0]) & mask) as f64
                * self.gpu.properties.limits.timestamp_period as f64
                / 1e6;
        }
        Ok(times)
    }
    /// # Safety
    /// The upload callback must keep this runtime, its cache, layout and
    /// device alive and unchanged until it returns.
    pub(super) unsafe fn with_precompile<T>(
        &mut self,
        jobs: &[Job],
        variants: &[Job],
        upload: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if jobs.is_empty() || self.store.as_ref().is_some_and(|s| s.restored()) {
            return upload(self);
        }
        let gpu = self.gpu.clone();
        let (cache, layout) = (self.cache, self.layout);
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
        let workers = if variants.is_empty() {
            jobs.len().min(2)
        } else {
            compiler_count(std::thread::available_parallelism().map_or(1, usize::from))
        };
        let next = AtomicUsize::new(0);
        let uploading = AtomicBool::new(workers >= 4);
        // Compilation times differ substantially. Hand the next job to
        // whichever worker is free rather than partitioning by index.
        let claim = || {
            let i = next.fetch_add(1, Relaxed);
            if i < jobs.len() {
                jobs.get(i)
            } else if uploading.load(Relaxed) {
                variants.get(i - jobs.len())
            } else {
                None
            }
        };
        let mut batches: [Vec<_>; MAX_COMPILERS] = Default::default();
        let result = std::thread::scope(|scope| {
            for batch in &mut batches[..workers] {
                let gpu = &gpu;
                let claim = &claim;
                // Thread creation and compilation are best effort. Any
                // missing key is retried by the normal dispatch path.
                let _ = std::thread::Builder::new().spawn_scoped(scope, move || {
                    while let Some(&((name, code), spec)) = claim() {
                        let key = (name, spec);
                        // SAFETY: all workers join before returning, even
                        // on error. The cache uses Vulkan's default internal
                        // synchronization, also during FP16 weight packing.
                        if let Ok(p) = unsafe { Self::compile(gpu, cache, layout, key, code) } {
                            batch.push((key, p));
                        }
                    }
                });
            }
            let result = upload(self);
            uploading.store(false, Relaxed);
            result
        });
        self.pipelines.extend(batches.into_iter().flatten());
        result
    }
    /// Compile the two wide projections on workers while this thread
    /// creates attention. No worker is needed on a repeated shape.
    pub(super) fn prepare_shape(&mut self, projections: [Job; 2], attention: Job) -> Result<()> {
        if self.store.as_ref().is_some_and(|s| s.restored()) {
            return Ok(());
        }
        // Upload may have finished between claims for this pair. Preserve
        // handles already referenced by recorded command buffers.
        let missing: Vec<_> = projections
            .into_iter()
            .filter(|&((name, _), spec)| !self.pipelines.contains_key(&(name, spec)))
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        let ((name, code), spec) = attention;
        // SAFETY: pipeline() adds a handle to the map and leaves the
        // device, cache and layout intact until all workers have joined.
        unsafe {
            self.with_precompile(&missing, &[], |rt| rt.pipeline((name, spec), code))?;
        }
        Ok(())
    }
    fn pipeline(&mut self, key: Key, code: &[u8]) -> Result<vk::Pipeline> {
        if let Some(p) = self.pipelines.get(&key) {
            return Ok(p.handle);
        }
        // SAFETY: the device, cache and layout all belong to this runtime.
        let p = unsafe { Self::compile(&self.gpu, self.cache, self.layout, key, code) }?;
        let handle = p.handle;
        self.pipelines.insert(key, p);
        Ok(handle)
    }
    unsafe fn compile(
        gpu: &Arc<Gpu>,
        cache: vk::PipelineCache,
        layout: vk::PipelineLayout,
        key: Key,
        code: &[u8],
    ) -> Result<Pipeline> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code))?;
        let d = &gpu.device;
        let maps = [0, 1, 2].map(|i| vk::SpecializationMapEntry {
            constant_id: i,
            offset: i * 4,
            size: 4,
        });
        let spec = vk::SpecializationInfo::default()
            .map_entries(&maps)
            .data(bytemuck::cast_slice(&key.1));
        // SAFETY: embedded SPIR-V is validated offline; specialization data,
        // entry point and module remain live through pipeline creation.
        unsafe {
            let module =
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if key.1[0] != 0 {
                stage = stage.specialization_info(&spec);
            }
            let result = d.create_compute_pipelines(
                cache,
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout)],
                None,
            );
            d.destroy_shader_module(module, None);
            let p = result
                .map_err(|(partial, e)| {
                    for p in partial {
                        d.destroy_pipeline(p, None);
                    }
                    e
                })
                .with_context(|| format!("pipeline {}", key.0))?[0];
            Ok(Pipeline {
                gpu: gpu.clone(),
                handle: p,
            })
        }
    }
    pub fn dispatch(
        &mut self,
        label: &'static str,
        shader: (&'static str, &[u8]),
        specialize: [u32; 3],
        params: [u32; 3],
        grid: [u32; 3],
        buffers: &[Buf],
    ) -> Result<()> {
        let pipeline = self.pipeline((shader.0, specialize), shader.1)?;
        let d = &self.gpu.device;
        ensure!(
            self.labels.len() < SETS as usize && buffers.len() <= BINDINGS as usize,
            "dispatch plan overflow"
        );
        let limits = self.gpu.properties.limits;
        ensure!(
            buffers
                .iter()
                .all(|b| b.size <= limits.max_storage_buffer_range as u64),
            "storage range too large"
        );
        let mut infos = [vk::DescriptorBufferInfo::default(); BINDINGS as usize];
        let mut writes = [vk::WriteDescriptorSet::default(); BINDINGS as usize];
        // SAFETY: only rewrite sets of the slot being recorded. Its previous
        // commands have completed and been reset. Batches divide SETS exactly.
        unsafe {
            const BATCH: usize = 64;
            const { assert!((SETS as usize).is_multiple_of(BATCH)) };
            let sets = &mut self.sets[self.recent[0]];
            if sets.len() == self.labels.len() {
                sets.extend(
                    d.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(self.descriptors)
                            .set_layouts(&[self.set_layout; BATCH]),
                    )?,
                );
            }
            let set = sets[self.labels.len()];
            for (i, (info, b)) in infos.iter_mut().zip(buffers).enumerate() {
                *info = vk::DescriptorBufferInfo::default()
                    .buffer(b.handle)
                    .range(b.size);
                writes[i] = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info));
            }
            d.update_descriptor_sets(&writes[..buffers.len()], &[]);
            let bind = vk::PipelineBindPoint::COMPUTE;
            d.cmd_bind_pipeline(self.cmd, bind, pipeline);
            d.cmd_bind_descriptor_sets(self.cmd, bind, self.layout, 0, &[set], &[]);
            d.cmd_push_constants(
                self.cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::cast_slice(&params),
            );
            let q = self.labels.len() as u32 * 2;
            if self.profile {
                d.cmd_write_timestamp(self.cmd, Stage::TOP_OF_PIPE, self.query, q);
            }
            d.cmd_dispatch(self.cmd, grid[0], grid[1], grid[2]);
            if self.profile {
                d.cmd_write_timestamp(self.cmd, Stage::BOTTOM_OF_PIPE, self.query, q + 1);
            }
        }
        self.labels.push(label);
        // SAFETY: only shader accesses occur between normal dispatches.
        // Copies, fills and command buffer boundaries use the broader barrier.
        unsafe {
            d.cmd_pipeline_barrier(
                self.cmd,
                Stage::COMPUTE_SHADER,
                Stage::COMPUTE_SHADER,
                Default::default(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(Access::SHADER_WRITE)
                    .dst_access_mask(Access::SHADER_READ | Access::SHADER_WRITE)],
                &[],
                &[],
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Intel Vulkan compute"]
    fn keep_alive_preserves_recordings_across_pool_resets() -> Result<()> {
        let gpu = sensevkoice_backend::open(
            &sensevkoice_core::Device::Named("Intel".into()),
            Precision::Fp16,
        )?;
        let mut rt = Runtime::new(gpu)?;
        rt.enable_keep_alive()?;
        let src = rt.alloc(4, true)?;
        let dst = rt.alloc(4, true)?;
        for tag in [7, 19] {
            rt.begin(false)?;
            rt.copy(src, dst, 0, 4);
            rt.finish()?;
            for value in [tag, tag + 1] {
                rt.write(src, 0, &[value; 4])?;
                rt.keep_alive()?;
                rt.submit()?;
                rt.keep_alive()?;
                assert_eq!(rt.read(dst, 4)?, [value; 4]);
            }
        }
        Ok(())
    }

    #[test]
    fn compiler_pool_is_bounded() {
        assert_eq!(compiler_count(1), 2);
        assert_eq!(compiler_count(4), 2);
        assert_eq!(compiler_count(8), 4);
        assert_eq!(compiler_count(32), MAX_COMPILERS);
    }

    #[test]
    #[ignore = "requires NVIDIA Vulkan compute"]
    fn precompile_upload_failure_and_retry() -> Result<()> {
        let gpu = sensevkoice_backend::open(
            &sensevkoice_core::Device::Named("NVIDIA".into()),
            Precision::Fp32,
        )?;
        let mut rt = Runtime::new(gpu)?;
        let top = &include_bytes!("spv/top32.spv")[..];
        let key = ("retry", [0; 3]);
        let jobs: [Job; 3] = [
            (("top", top), [0; 3]),
            // Invalid byte length fails before reaching the driver.
            ((key.0, &[0]), key.1),
            (("top", top), [0; 3]),
        ];
        // SAFETY: the failing callback leaves all Vulkan resources intact.
        let result: Result<()> =
            unsafe { rt.with_precompile(&jobs, &[], |_| anyhow::bail!("upload failed")) };
        assert_eq!(result.unwrap_err().to_string(), "upload failed");
        assert!(!rt.pipelines.contains_key(&key));
        let p = rt.pipeline(key, top)?;
        assert_eq!(p, rt.pipeline(key, top)?);
        // Simulate an upload that completed after only one projection.
        let first = ((key.0, top), key.1);
        let second = (("missing", top), key.1);
        rt.prepare_shape([first, second], jobs[0])?;
        assert_eq!(p, rt.pipeline(key, top)?);
        assert!(rt.pipelines.contains_key(&("missing", key.1)));
        Ok(())
    }
    #[test]
    #[ignore = "requires NVIDIA Vulkan compute"]
    fn alternating_uploads_and_early_drop() -> Result<()> {
        let gpu = sensevkoice_backend::open(
            &sensevkoice_core::Device::Named("NVIDIA".into()),
            Precision::Fp32,
        )?;
        let mut rt = Runtime::new(gpu.clone())?;
        rt.start_upload()?;
        let half = rt.stage.unwrap().size as usize / 2;
        let mut uploads = Vec::new();
        for (n, tag) in [(half, 1), (4, 2), (half, 3), (half + 4, 4), (64, 5)] {
            let buf = rt.upload(&vec![tag; n])?;
            uploads.push((buf, tag));
        }
        rt.end_upload()?;
        assert!(!rt.pending);
        let out = rt.alloc((half + 4) as u64, true)?;
        for (buf, tag) in uploads {
            rt.begin(false)?;
            rt.copy(buf, out, 0, buf.size);
            rt.finish()?;
            rt.submit()?;
            assert!(rt.read(out, buf.size as usize)?.iter().all(|&x| x == tag));
        }
        drop(rt);

        // Simulate a rejected tensor after the first batch was submitted.
        let mut rt = Runtime::new(gpu)?;
        rt.start_upload()?;
        rt.upload(&vec![42; half])?;
        rt.upload(&[1, 2, 3, 4])?;
        assert!(rt.pending);
        drop(rt);
        Ok(())
    }

    #[test]
    fn weight_block_checks_type_alignment_and_capacity() {
        let mut block = WeightBlock {
            memory: vk::DeviceMemory::null(),
            ty: 1,
            used: 12,
        };
        let mut req = vk::MemoryRequirements {
            size: WEIGHT_BLOCK - 256,
            alignment: 256,
            memory_type_bits: 0b11,
        };
        assert!(block.claim(0, req).is_none());
        req.size += 4;
        assert!(block.claim(1, req).is_none());
        assert_eq!(block.used, 12);
        req.size -= 4;
        assert_eq!(block.claim(1, req).unwrap().1, 256);
        assert_eq!(block.used, WEIGHT_BLOCK);
        req.size = 4;
        assert!(block.claim(1, req).is_none());
        assert_eq!(block.used, WEIGHT_BLOCK);
    }

    #[test]
    fn memory_type_respects_bar_capacity_and_mapping_flags() {
        let mut mem = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 3,
            memory_type_count: 4,
            ..Default::default()
        };
        mem.memory_heaps[0].size = 8 << 30;
        mem.memory_heaps[1].size = 16 << 30;
        mem.memory_heaps[2].size = 256 << 20;
        let coherent = Mem::HOST_VISIBLE | Mem::HOST_COHERENT;
        mem.memory_types[0] = vk::MemoryType {
            heap_index: 0,
            property_flags: Mem::DEVICE_LOCAL,
        };
        mem.memory_types[1] = vk::MemoryType {
            heap_index: 1,
            property_flags: coherent | Mem::HOST_CACHED,
        };
        mem.memory_types[2] = vk::MemoryType {
            heap_index: 1,
            property_flags: Mem::HOST_VISIBLE,
        };
        mem.memory_types[3] = vk::MemoryType {
            heap_index: 2,
            property_flags: Mem::DEVICE_LOCAL | coherent,
        };
        let mut req = vk::MemoryRequirements {
            size: 64 << 20,
            memory_type_bits: 0xf,
            alignment: 256,
        };
        assert_eq!(memory_type(&mem, req, false), Some(0));
        assert_eq!(memory_type(&mem, req, true), Some(1));
        req.memory_type_bits = 0b1100;
        assert_eq!(memory_type(&mem, req, true), Some(3));
        assert_eq!(memory_type(&mem, req, false), Some(3));
        req.size = 512 << 20;
        assert_eq!(memory_type(&mem, req, false), None);
        assert_eq!(memory_type(&mem, req, true), None);
        // Full-size BAR shares VRAM with the first type. Retain the
        // previously used type when both point at the same heap.
        mem.memory_types[3].heap_index = 0;
        req.memory_type_bits = 0xf;
        assert_eq!(memory_type(&mem, req, false), Some(3));
        assert_eq!(memory_type(&mem, req, true), Some(1));
        // Unified memory: every type addresses heap zero.
        for ty in &mut mem.memory_types[..4] {
            ty.heap_index = 0;
            ty.property_flags |= Mem::DEVICE_LOCAL;
        }
        assert_eq!(memory_type(&mem, req, false), Some(3));
        assert_eq!(memory_type(&mem, req, true), Some(1));
    }
}
